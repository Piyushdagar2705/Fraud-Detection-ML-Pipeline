"""Leakage-safe model selection, calibration, and final evaluation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from tabular_ml.data.splitting import make_chronological_splits, make_grouped_splits
from tabular_ml.features.engineering import build_feature_pipeline
from tabular_ml.inference.predictor import (
    BundlePredictor,
    _positive_class_probabilities,
)
from tabular_ml.models.ensemble import BlendingEnsemble, StackingEnsemble
from tabular_ml.models.evaluation import (
    ThresholdSelection,
    compute_metrics,
    select_cost_threshold,
)
from tabular_ml.models.tuning import build_model, tune_model


DESIGN_ORDER = ("XGBoost", "LightGBM", "CatBoost", "Blending", "Stacking")


@dataclass(frozen=True)
class TrainingWorkflowResult:
    """A frozen candidate and evaluation evidence from one split policy."""

    selected_design: str
    tune_scores: dict[str, float]
    candidate: Any
    calibrator: CalibratedClassifierCV
    threshold_selection: ThresholdSelection
    test_probabilities: np.ndarray
    test_predictions: np.ndarray
    test_metrics: dict[str, float | int]
    blending_weights: np.ndarray
    stacking_weights: dict[str, float]
    provenance: dict[str, Any]
    protocol_kind: str

    def __post_init__(self) -> None:
        if self.protocol_kind not in {"primary", "chronological"}:
            raise ValueError(f"unknown protocol kind: {self.protocol_kind}")

    @property
    def promotable(self) -> bool:
        return self.protocol_kind == "primary"

    @property
    def registerable(self) -> bool:
        return self.protocol_kind == "primary"

    @property
    def servable(self) -> bool:
        return self.protocol_kind == "primary"

    def require_promotable(self) -> None:
        if self.protocol_kind != "primary":
            raise RuntimeError(
                "secondary chronological analysis is non-registerable and non-servable"
            )


@dataclass
class TrainingRun:
    """Primary candidate plus the explicitly secondary chronological evidence."""

    primary: TrainingWorkflowResult
    chronological: TrainingWorkflowResult
    tuning: dict[str, dict[str, Any]]


def _feature_pipeline_from_config(config: dict[str, Any]):
    feature_config = config.get("features", {})
    return build_feature_pipeline(
        time_period_seconds=feature_config.get("time_period_seconds", 86400),
        amount_log=feature_config.get("amount_log_transform", True),
        amount_standardize=feature_config.get("amount_standardize", True),
        interaction_pairs=feature_config.get("interaction_pairs"),
        drop_time="Time" in feature_config.get("drop_original", ["Time"]),
    )


def choose_candidate(
    tune_scores: dict[str, float], *, tolerance: float = 0.001
) -> str:
    """Choose by tune AP, preferring the declared simpler design within tolerance."""
    missing = set(DESIGN_ORDER).difference(tune_scores)
    if missing:
        raise ValueError(f"missing tune scores for: {sorted(missing)}")
    values = np.asarray([tune_scores[name] for name in DESIGN_ORDER], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("tune scores must be finite")
    best_score = float(values.max())
    return next(
        name for name in DESIGN_ORDER if best_score - tune_scores[name] <= tolerance
    )


def _fit_oof_designs(split_bundle, estimator_specs, seed):
    X_train, y_train = split_bundle.train
    stack = StackingEnsemble(
        estimator_specs, n_folds=5, random_state=seed
    ).fit(X_train, y_train, groups=split_bundle.group_ids["train"])
    blend = BlendingEnsemble(stack.fitted_base_models_).fit(
        stack.oof_predictions_, y_train
    )
    candidates = {name: model for name, model in stack.fitted_base_models_}
    candidates["Blending"] = blend
    candidates["Stacking"] = stack
    return stack, blend, candidates


def _tune_scores(candidates, X_tune, y_tune):
    return {
        name: float(
            average_precision_score(
                y_tune, _positive_class_probabilities(model, X_tune)
            )
        )
        for name, model in candidates.items()
    }


def _refit_selected_design(
    selected_design: str,
    estimator_specs: list[tuple[str, Any]],
    X_train_tune: pd.DataFrame,
    y_train_tune: pd.Series,
    stack: StackingEnsemble | None,
    blend: BlendingEnsemble | None,
):
    specifications = dict(estimator_specs)
    if selected_design in specifications:
        return clone(specifications[selected_design]).fit(X_train_tune, y_train_tune)
    fitted_bases = [
        (name, clone(specification).fit(X_train_tune, y_train_tune))
        for name, specification in estimator_specs
    ]
    if selected_design == "Blending":
        if blend is None:
            raise ValueError("blending refit requires frozen OOF weights")
        refitted = BlendingEnsemble(fitted_bases)
        refitted.weights_ = blend.weights_.copy()
        refitted.oof_score_ = blend.oof_score_
        refitted.classes_ = np.array([0, 1])
        refitted.feature_names_in_ = np.asarray(X_train_tune.columns, dtype=object)
        refitted.n_features_in_ = len(X_train_tune.columns)
        refitted._is_fitted = True
        return refitted
    if selected_design == "Stacking":
        if stack is None:
            raise ValueError("stacking refit requires a frozen OOF meta learner")
        refitted = StackingEnsemble(
            estimator_specs,
            n_folds=stack.n_folds,
            random_state=stack.random_state,
        )
        refitted.fitted_base_models_ = fitted_bases
        refitted.meta_learner = deepcopy(stack.meta_learner)
        refitted.base_weights_ = dict(stack.base_weights_)
        refitted.classes_ = np.array([0, 1])
        refitted.feature_names_in_ = np.asarray(X_train_tune.columns, dtype=object)
        refitted.n_features_in_ = len(X_train_tune.columns)
        refitted._is_fitted = True
        return refitted
    raise ValueError(f"unknown selected design: {selected_design}")


def _frozen_evaluation(
    split_bundle,
    estimator_specs: list[tuple[str, Any]],
    selected_design: str,
    stack: StackingEnsemble | None,
    blend: BlendingEnsemble | None,
    tune_scores: dict[str, float],
    *,
    protocol_kind: str,
) -> TrainingWorkflowResult:
    X_train, y_train = split_bundle.train
    X_tune, y_tune = split_bundle.tune
    X_calibration, y_calibration = split_bundle.calibration
    X_train_tune = pd.concat([X_train, X_tune], axis=0)
    y_train_tune = pd.concat([y_train, y_tune], axis=0)

    candidate = _refit_selected_design(
        selected_design,
        estimator_specs,
        X_train_tune,
        y_train_tune,
        stack,
        blend,
    )
    calibrator = CalibratedClassifierCV(
        FrozenEstimator(candidate), method="sigmoid"
    ).fit(X_calibration, y_calibration)
    calibration_predictor = BundlePredictor.for_evaluation(
        calibrator, X_calibration.columns
    )
    calibration_probabilities = calibration_predictor.predict_probabilities(
        X_calibration
    )
    threshold_selection = select_cost_threshold(
        y_calibration.to_numpy(),
        calibration_probabilities,
        X_calibration["Amount"].to_numpy(),
    )

    # Candidate, calibrator, and threshold are frozen before any test access.
    X_test, y_test = split_bundle.test
    threshold = threshold_selection.threshold
    test_scored = BundlePredictor.for_evaluation(
        calibrator, X_test.columns, threshold=threshold
    ).predict_frame(X_test)
    test_probabilities = test_scored["fraud_probability"].to_numpy()
    test_predictions = test_scored["is_fraud"].to_numpy(dtype=int)
    test_metrics = compute_metrics(
        y_test.to_numpy(), test_probabilities, threshold=threshold
    )
    provenance = {
        "policy": split_bundle.policy,
        "seed": split_bundle.seed,
        "data_sha256": split_bundle.data_fingerprint,
        "schema_sha256": split_bundle.schema_fingerprint,
        "split_sha256": dict(split_bundle.split_fingerprints),
    }
    return TrainingWorkflowResult(
        selected_design=selected_design,
        tune_scores=tune_scores,
        candidate=candidate,
        calibrator=calibrator,
        threshold_selection=threshold_selection,
        test_probabilities=test_probabilities,
        test_predictions=test_predictions,
        test_metrics=test_metrics,
        blending_weights=(
            blend.weights_.copy() if blend is not None else np.asarray([])
        ),
        stacking_weights=(
            dict(stack.base_weights_)
            if stack is not None and hasattr(stack, "base_weights_")
            else {}
        ),
        provenance=provenance,
        protocol_kind=protocol_kind,
    )


def run_training_workflow(
    split_bundle,
    estimator_specs: list[tuple[str, Any]],
    *,
    seed: int = 42,
) -> TrainingWorkflowResult:
    """Select on tune, calibrate/threshold on calibration, then evaluate test."""
    stack, blend, candidates = _fit_oof_designs(
        split_bundle, estimator_specs, seed
    )
    X_tune, y_tune = split_bundle.tune
    scores = _tune_scores(candidates, X_tune, y_tune)
    selected_design = choose_candidate(scores)
    return _frozen_evaluation(
        split_bundle,
        estimator_specs,
        selected_design,
        stack,
        blend,
        scores,
        protocol_kind="primary",
    )


def run_chronological_analysis(
    split_bundle,
    *,
    selected_design: str,
    estimator_specs: list[tuple[str, Any]],
    seed: int = 42,
) -> TrainingWorkflowResult:
    """Retrain a frozen primary design for non-promotable chronological analysis."""
    if selected_design not in DESIGN_ORDER:
        raise ValueError(f"unknown selected design: {selected_design}")
    specifications = dict(estimator_specs)
    stack: StackingEnsemble | None = None
    blend: BlendingEnsemble | None = None
    if selected_design == "Stacking":
        X_train, y_train = split_bundle.train
        stack = StackingEnsemble(
            estimator_specs, n_folds=5, random_state=seed
        ).fit(
            X_train,
            y_train,
            groups=split_bundle.group_ids["train"],
            fit_final_estimators=False,
        )
    elif selected_design == "Blending":
        X_train, y_train = split_bundle.train
        stack = StackingEnsemble(
            estimator_specs, n_folds=5, random_state=seed
        ).fit(
            X_train,
            y_train,
            groups=split_bundle.group_ids["train"],
            fit_meta_learner=False,
            fit_final_estimators=False,
        )
        blend = BlendingEnsemble(estimator_specs).fit(
            stack.oof_predictions_, y_train
        )
    elif selected_design not in specifications:
        raise ValueError(f"unknown selected design: {selected_design}")
    return _frozen_evaluation(
        split_bundle,
        estimator_specs,
        selected_design,
        stack,
        blend,
        {},
        protocol_kind="chronological",
    )


def orchestrate_training(
    df: pd.DataFrame,
    config: dict[str, Any],
    *,
    seed: int = 42,
) -> TrainingRun:
    """Tune on grouped train/tune and run primary plus chronological analyses."""
    target_column = config.get("data", {}).get("target_column", "Class")
    grouped = make_grouped_splits(df, target_column=target_column, seed=seed)
    X_train, y_train = grouped.train
    X_tune, y_tune = grouped.tune

    feature_pipeline = _feature_pipeline_from_config(config)
    feature_pipeline.fit(X_train, y_train)
    transformed_train = feature_pipeline.transform(X_train)
    transformed_tune = feature_pipeline.transform(X_tune)
    tuning_results: dict[str, dict[str, Any]] = {}
    estimator_specs: list[tuple[str, Any]] = []
    display_names = {
        "xgboost": "XGBoost",
        "lightgbm": "LightGBM",
        "catboost": "CatBoost",
    }
    tuning_provenance = {
        "data_sha256": grouped.data_fingerprint,
        "schema_sha256": grouped.schema_fingerprint,
        "split_sha256": dict(grouped.split_fingerprints),
    }
    for model_type, display_name in display_names.items():
        tuned = tune_model(
            model_type,
            transformed_train,
            y_train,
            transformed_tune,
            y_tune,
            config,
            provenance=tuning_provenance,
        )
        tuning_results[model_type] = tuned
        estimator = build_model(
            model_type,
            tuned["best_params"],
            config=config,
            backend=tuned["backend"],
        )
        estimator_specs.append(
            (
                display_name,
                Pipeline(
                    [
                        ("features", _feature_pipeline_from_config(config)),
                        ("estimator", estimator),
                    ]
                ),
            )
        )

    primary = run_training_workflow(grouped, estimator_specs, seed=seed)
    chronological_splits = make_chronological_splits(
        df, target_column=target_column, seed=seed
    )
    chronological = run_chronological_analysis(
        chronological_splits,
        selected_design=primary.selected_design,
        estimator_specs=estimator_specs,
        seed=seed,
    )
    return TrainingRun(
        primary=primary,
        chronological=chronological,
        tuning=tuning_results,
    )


def save_training_metadata(run: TrainingRun, path: str | Path) -> Path:
    """Persist reproducibility, trials, frozen selection, and both evaluations."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tuning_metadata = {
        model_type: {
            key: result.get(key)
            for key in (
                "best_params",
                "best_value",
                "best_iteration",
                "backend",
                "seed",
                "trial_history",
                "dependency_versions",
                "reproducibility",
            )
        }
        for model_type, result in run.tuning.items()
    }
    payload = {
        "tuning": tuning_metadata,
        "primary": {
            "selected_design": run.primary.selected_design,
            "tune_scores": run.primary.tune_scores,
            "blending_weights": run.primary.blending_weights.tolist(),
            "stacking_weights": run.primary.stacking_weights,
            "threshold_selection": {
                "threshold": run.primary.threshold_selection.threshold,
                "total_cost": run.primary.threshold_selection.total_cost,
                "comparisons": run.primary.threshold_selection.comparisons,
            },
            "test_metrics": run.primary.test_metrics,
            "provenance": run.primary.provenance,
            "promotable": run.primary.promotable,
        },
        "chronological": {
            "selected_design": run.chronological.selected_design,
            "threshold_selection": {
                "threshold": run.chronological.threshold_selection.threshold,
                "total_cost": run.chronological.threshold_selection.total_cost,
                "comparisons": run.chronological.threshold_selection.comparisons,
            },
            "test_metrics": run.chronological.test_metrics,
            "provenance": run.chronological.provenance,
            "promotable": False,
            "registerable": False,
            "servable": False,
        },
    }
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return destination

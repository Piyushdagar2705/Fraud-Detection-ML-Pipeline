"""End-to-end contracts for leakage-safe model selection and calibration."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline

from tabular_ml.models import evaluation
from tabular_ml.models.ensemble import BlendingEnsemble, StackingEnsemble


class RawSignalClassifier(ClassifierMixin, BaseEstimator):
    fit_events = []

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def fit(self, X, y):
        type(self).fit_events.append((self.scale, len(X)))
        self.classes_ = np.array([0, 1])
        self.prevalence_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        probability = np.clip(
            0.05 + self.prevalence_ + self.scale * X["signal"].to_numpy() / 4,
            0,
            1,
        )
        return np.column_stack([1 - probability, probability])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _partition(start: int, groups: int = 10):
    group_ids = np.repeat(np.arange(start, start + groups), 2)
    labels = np.tile([0, 1], groups)
    X = pd.DataFrame(
        {
            "signal": labels + np.linspace(0, 0.1, len(labels)),
            "Amount": np.where(labels == 1, 40.0, 2.0),
        },
        index=np.arange(start * 10, start * 10 + len(labels)),
    )
    return (X, pd.Series(labels, index=X.index, name="Class")), pd.Series(
        group_ids, index=X.index
    )


def _split_bundle(
    test_amount_multiplier: float = 1.0, test_signal_shift: float = 0.0
):
    train, train_groups = _partition(0, groups=15)
    tune, tune_groups = _partition(100)
    calibration, calibration_groups = _partition(200)
    test, test_groups = _partition(300)
    test[0].loc[:, "Amount"] *= test_amount_multiplier
    test[0].loc[:, "signal"] += test_signal_shift
    return SimpleNamespace(
        train=train,
        tune=tune,
        calibration=calibration,
        test=test,
        group_ids={
            "train": train_groups,
            "tune": tune_groups,
            "calibration": calibration_groups,
            "test": test_groups,
        },
        policy="test-policy",
        seed=42,
        data_fingerprint="data-hash",
        schema_fingerprint="schema-hash",
        split_fingerprints={role: f"{role}-hash" for role in ("train", "tune", "calibration", "test")},
    )


def _specifications():
    return [
        ("XGBoost", RawSignalClassifier(scale=0.8)),
        ("LightGBM", RawSignalClassifier(scale=0.9)),
        ("CatBoost", RawSignalClassifier(scale=1.0)),
    ]


class TestCostThreshold:
    def test_uses_review_and_false_negative_amount_costs_with_baselines(self):
        labels = np.array([0, 1, 1, 0])
        probabilities = np.array([0.2, 0.7, 0.4, 0.8])
        amounts = np.array([1.0, 100.0, 20.0, 1.0])

        selection = evaluation.select_cost_threshold(labels, probabilities, amounts)

        predictions = probabilities >= selection.threshold
        assert selection.review_cost == 5 * int(predictions.sum())
        assert selection.missed_cost == pytest.approx(
            amounts[(labels == 1) & ~predictions].sum()
        )
        assert selection.total_cost == pytest.approx(
            selection.review_cost + selection.missed_cost
        )
        assert set(selection.comparisons) == {
            "selected",
            "alert_none",
            "alert_all",
            "threshold_0_5",
            "f1",
        }

    def test_ties_choose_fewer_alerts_then_higher_threshold(self):
        selection = evaluation.select_cost_threshold(
            np.array([0, 1]),
            np.array([0.2, 0.7]),
            np.array([1.0, 5.0]),
        )
        assert selection.threshold > 0.7
        assert selection.predicted_alerts == 0

    def test_threshold_boundary_is_inclusive(self):
        selection = evaluation.select_cost_threshold(
            np.array([0, 1]),
            np.array([0.5, 0.5]),
            np.array([1.0, 100.0]),
        )
        assert selection.threshold == pytest.approx(0.5)
        assert selection.predicted_alerts == 2

    def test_probability_one_keeps_selected_threshold_in_closed_unit_interval(self):
        labels = np.array([0, 1])
        probabilities = np.array([0.2, 1.0])
        amounts = np.array([1.0, 1.0])
        selection = evaluation.select_cost_threshold(labels, probabilities, amounts)

        assert 0 <= selection.threshold <= 1
        assert selection.comparisons["alert_none"]["predicted_alerts"] == 0
        assert selection.comparisons["alert_none"]["total_cost"] == pytest.approx(1)
        assert selection.comparisons["alert_none"]["threshold"] is None
        for comparison in selection.comparisons.values():
            threshold = comparison["threshold"]
            if threshold is None:
                continue
            predictions = probabilities >= threshold
            review_cost = 5 * int(predictions.sum())
            missed_cost = amounts[(labels == 1) & ~predictions].sum()
            assert comparison["predicted_alerts"] == int(predictions.sum())
            assert comparison["review_cost"] == pytest.approx(review_cost)
            assert comparison["missed_cost"] == pytest.approx(missed_cost)
            assert comparison["total_cost"] == pytest.approx(
                review_cost + missed_cost
            )
        serialized = json.loads(json.dumps(selection.comparisons))
        assert serialized["alert_none"]["threshold"] is None


def test_candidate_selection_uses_tune_scores_and_declared_simplicity_order():
    from tabular_ml.models.orchestration import choose_candidate

    assert (
        choose_candidate(
            {
                "XGBoost": 0.8991,
                "LightGBM": 0.9,
                "CatBoost": 0.2,
                "Blending": 0.1,
                "Stacking": 0.1,
            }
        )
        == "XGBoost"
    )


def test_test_perturbation_cannot_change_frozen_selection_or_threshold():
    from tabular_ml.models.orchestration import run_training_workflow

    first = run_training_workflow(_split_bundle(), _specifications(), seed=42)
    second = run_training_workflow(
        _split_bundle(test_amount_multiplier=10_000), _specifications(), seed=42
    )

    assert first.selected_design == second.selected_design
    assert first.tune_scores == second.tune_scores
    assert first.blending_weights.tolist() == pytest.approx(
        second.blending_weights.tolist()
    )
    assert first.threshold_selection.threshold == pytest.approx(
        second.threshold_selection.threshold
    )
    assert first.candidate.get_params() == second.candidate.get_params()
    first_calibrated = first.calibrator.calibrated_classifiers_[0].calibrators[0]
    second_calibrated = second.calibrator.calibrated_classifiers_[0].calibrators[0]
    assert first_calibrated.a_ == pytest.approx(second_calibrated.a_)
    assert np.isfinite(first.test_probabilities).all()
    assert ((first.test_probabilities >= 0) & (first.test_probabilities <= 1)).all()


def test_calibration_and_test_evaluation_use_shared_predictor(monkeypatch):
    from tabular_ml.inference.predictor import BundlePredictor
    from tabular_ml.models.orchestration import run_training_workflow

    scored_roles = []
    original = BundlePredictor.predict_probabilities

    def tracked(self, frame):
        scored_roles.append(tuple(frame.index))
        return original(self, frame)

    monkeypatch.setattr(BundlePredictor, "predict_probabilities", tracked)
    split = _split_bundle()

    result = run_training_workflow(split, _specifications(), seed=42)

    assert tuple(split.calibration[0].index) in scored_roles
    assert tuple(split.test[0].index) in scored_roles
    np.testing.assert_array_equal(
        result.test_predictions,
        result.test_probabilities >= result.threshold_selection.threshold,
    )


def test_only_the_selected_base_design_is_refit_on_train_plus_tune():
    from tabular_ml.models.orchestration import run_training_workflow

    RawSignalClassifier.fit_events.clear()
    run_training_workflow(_split_bundle(), _specifications(), seed=42)

    full_refits = [scale for scale, rows in RawSignalClassifier.fit_events if rows == 50]
    assert full_refits == [0.8]


def test_test_role_is_not_accessed_until_threshold_is_frozen(monkeypatch):
    from tabular_ml.models import orchestration

    source = _split_bundle()
    threshold_frozen = {"value": False}
    original_selector = orchestration.select_cost_threshold

    def guarded_selector(*args, **kwargs):
        result = original_selector(*args, **kwargs)
        threshold_frozen["value"] = True
        return result

    class GuardedSplit:
        train = source.train
        tune = source.tune
        calibration = source.calibration
        group_ids = source.group_ids
        policy = source.policy
        seed = source.seed
        data_fingerprint = source.data_fingerprint
        schema_fingerprint = source.schema_fingerprint
        split_fingerprints = source.split_fingerprints

        @property
        def test(self):
            assert threshold_frozen["value"], "test accessed before threshold freeze"
            return source.test

    monkeypatch.setattr(orchestration, "select_cost_threshold", guarded_selector)

    orchestration.run_training_workflow(GuardedSplit(), _specifications(), seed=42)


def test_chronological_analysis_reuses_design_and_cannot_be_promoted():
    from tabular_ml.models.orchestration import (
        run_chronological_analysis,
        run_training_workflow,
    )

    primary = run_training_workflow(_split_bundle(), _specifications(), seed=42)
    chronological = run_chronological_analysis(
        _split_bundle(),
        selected_design=primary.selected_design,
        estimator_specs=_specifications(),
        seed=42,
    )

    assert chronological.selected_design == primary.selected_design
    assert chronological.promotable is False
    assert chronological.registerable is False
    assert chronological.servable is False
    with pytest.raises(RuntimeError, match="secondary chronological"):
        chronological.require_promotable()
    for attribute, value in (
        ("promotable", True),
        ("registerable", True),
        ("servable", True),
        ("protocol_kind", "primary"),
    ):
        with pytest.raises((FrozenInstanceError, AttributeError)):
            setattr(chronological, attribute, value)
    with pytest.raises(RuntimeError, match="secondary chronological"):
        chronological.require_promotable()


def test_chronological_base_analysis_trains_only_the_selected_design():
    from tabular_ml.models.orchestration import run_chronological_analysis

    RawSignalClassifier.fit_events.clear()
    run_chronological_analysis(
        _split_bundle(),
        selected_design="XGBoost",
        estimator_specs=_specifications(),
        seed=42,
    )

    assert RawSignalClassifier.fit_events == [(0.8, 50)]


@pytest.mark.parametrize("selected_design", ["Blending", "Stacking"])
def test_chronological_ensemble_does_not_tune_score_alternatives(
    monkeypatch, selected_design
):
    from tabular_ml.models import orchestration

    RawSignalClassifier.fit_events.clear()
    meta_fit_flags = []
    original_stacking_fit = orchestration.StackingEnsemble.fit

    def tracked_stacking_fit(self, *args, **kwargs):
        meta_fit_flags.append(kwargs.get("fit_meta_learner", True))
        return original_stacking_fit(self, *args, **kwargs)

    monkeypatch.setattr(orchestration.StackingEnsemble, "fit", tracked_stacking_fit)
    monkeypatch.setattr(
        orchestration,
        "_tune_scores",
        lambda *args, **kwargs: pytest.fail("chronology must not score alternatives"),
    )
    if selected_design == "Stacking":
        monkeypatch.setattr(
            orchestration.BlendingEnsemble,
            "fit",
            lambda *args, **kwargs: pytest.fail(
                "stacking chronology must not fit blending"
            ),
        )

    result = orchestration.run_chronological_analysis(
        _split_bundle(),
        selected_design=selected_design,
        estimator_specs=_specifications(),
        seed=42,
    )

    assert result.selected_design == selected_design
    assert meta_fit_flags == [selected_design == "Stacking"]
    assert all(rows != 30 for _, rows in RawSignalClassifier.fit_events)


@pytest.mark.parametrize(
    ("selected_design", "candidate_type"),
    [("Blending", BlendingEnsemble), ("Stacking", StackingEnsemble)],
)
def test_selected_ensemble_refit_calibration_serialization_and_test_freeze(
    monkeypatch, tmp_path, selected_design, candidate_type
):
    from tabular_ml.models import orchestration

    def forced_scores(candidates, X_tune, y_tune):
        scores = {name: 0.1 for name in orchestration.DESIGN_ORDER}
        scores[selected_design] = 0.9
        return scores

    monkeypatch.setattr(orchestration, "_tune_scores", forced_scores)
    first_split = _split_bundle()
    first = orchestration.run_training_workflow(
        first_split, _specifications(), seed=42
    )
    second = orchestration.run_training_workflow(
        _split_bundle(test_signal_shift=1.0), _specifications(), seed=42
    )

    assert first.selected_design == selected_design
    assert isinstance(first.candidate, candidate_type)
    assert isinstance(first.calibrator.estimator, FrozenEstimator)
    fitted_bases = (
        first.candidate.base_models
        if isinstance(first.candidate, BlendingEnsemble)
        else first.candidate.fitted_base_models_
    )
    assert all(model.prevalence_ == pytest.approx(0.5) for _, model in fitted_bases)
    assert np.isfinite(first.test_probabilities).all()
    assert first.threshold_selection.threshold == pytest.approx(
        second.threshold_selection.threshold
    )
    if isinstance(first.candidate, BlendingEnsemble):
        np.testing.assert_allclose(first.candidate.weights_, second.candidate.weights_)
    else:
        np.testing.assert_allclose(
            first.candidate.meta_learner.coef_, second.candidate.meta_learner.coef_
        )

    path = tmp_path / f"{selected_design.lower()}-workflow.joblib"
    joblib.dump(first, path)
    loaded = joblib.load(path)
    np.testing.assert_allclose(
        loaded.calibrator.predict_proba(first_split.test[0]),
        first.calibrator.predict_proba(first_split.test[0]),
    )
    assert first.protocol_kind == "primary"


def test_real_orchestration_tunes_only_train_and_tune_then_runs_both_policies(
    monkeypatch,
):
    from tabular_ml.models import orchestration

    grouped = _split_bundle()
    chronological = deepcopy(grouped)
    chronological.policy = "chronological_time_grouped"
    split_calls = []
    monkeypatch.setattr(
        orchestration,
        "make_grouped_splits",
        lambda df, target_column, seed: split_calls.append("grouped") or grouped,
    )
    monkeypatch.setattr(
        orchestration,
        "make_chronological_splits",
        lambda df, target_column, seed: split_calls.append("chronological")
        or chronological,
    )
    monkeypatch.setattr(
        orchestration,
        "_feature_pipeline_from_config",
        lambda config: Pipeline([("identity", "passthrough")]),
    )
    seen_tuning_indices = []

    def fake_tune(model_type, X_train, y_train, X_tune, y_tune, config, provenance):
        seen_tuning_indices.append((set(X_train.index), set(X_tune.index)))
        return {
            "best_params": {"scale": 0.8},
            "backend": {"params": {}},
            "trial_history": [{"number": 0, "params": {}}],
            "seed": 42,
            "best_iteration": 3,
            "dependency_versions": {"scikit-learn": "test"},
            "reproducibility": provenance,
        }

    monkeypatch.setattr(orchestration, "tune_model", fake_tune)
    monkeypatch.setattr(
        orchestration,
        "build_model",
        lambda model_type, params, config, backend: RawSignalClassifier(
            scale=params["scale"]
        ),
    )
    config = {"data": {"target_column": "Class"}, "features": {}}

    result = orchestration.orchestrate_training(pd.DataFrame(), config, seed=42)

    forbidden = set(grouped.calibration[0].index) | set(grouped.test[0].index)
    assert split_calls == ["grouped", "chronological"]
    assert len(seen_tuning_indices) == 3
    assert all(not (train | tune) & forbidden for train, tune in seen_tuning_indices)
    assert result.primary.promotable is True
    assert result.chronological.promotable is False
    assert result.chronological.selected_design == result.primary.selected_design


def test_training_metadata_persists_reproducibility_and_secondary_status(tmp_path):
    from tabular_ml.models import orchestration

    primary = orchestration.run_training_workflow(
        _split_bundle(), _specifications(), seed=42
    )
    chronological = orchestration.run_chronological_analysis(
        _split_bundle(),
        selected_design=primary.selected_design,
        estimator_specs=_specifications(),
        seed=42,
    )
    run = orchestration.TrainingRun(
        primary=primary,
        chronological=chronological,
        tuning={
            "xgboost": {
                "best_params": {"depth": 3},
                "best_value": 0.9,
                "best_iteration": 12,
                "backend": {"resolved_device": "cpu"},
                "seed": 42,
                "trial_history": [{"number": 0, "params": {"depth": 3}}],
                "dependency_versions": {"scikit-learn": "test"},
                "reproducibility": {"config_sha256": "config-hash"},
            }
        },
    )

    path = orchestration.save_training_metadata(run, tmp_path / "metadata.json")
    payload = json.loads(path.read_text())

    assert payload["tuning"]["xgboost"]["trial_history"]
    assert payload["tuning"]["xgboost"]["best_iteration"] == 12
    assert payload["primary"]["provenance"]["data_sha256"] == "data-hash"
    assert payload["chronological"]["registerable"] is False
    assert payload["chronological"]["servable"] is False

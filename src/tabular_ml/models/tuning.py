"""Hyperparameter tuning with Optuna for XGBoost, LightGBM, and CatBoost."""

import hashlib
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import json
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score

from tabular_ml.config import load_config, resolve_training_backend
from tabular_ml.inference.predictor import _positive_class_probabilities
from tabular_ml.models.trainer import compute_class_weight

# Suppress Optuna info logging (only show warnings+)
optuna.logging.set_verbosity(optuna.logging.WARNING)


class OptionalModelDependencyError(ImportError):
    """Raised when an optional native ML dependency cannot be imported."""


_MODEL_IMPORTS = {
    "xgboost": ("xgboost", "XGBClassifier"),
    "lightgbm": ("lightgbm", "LGBMClassifier"),
    "catboost": ("catboost", "CatBoostClassifier"),
}


def _import_model_class(model_type: str):
    """Import a model class only when it is actually required."""
    if model_type not in _MODEL_IMPORTS:
        raise ValueError(
            f"Unknown model type: {model_type}. Choose from {list(_MODEL_IMPORTS)}"
        )

    module_name, class_name = _MODEL_IMPORTS[model_type]
    try:
        module = import_module(module_name)
    except Exception as exc:  # pragma: no cover - exercised in integration envs
        hint = ""
        if module_name in {"xgboost", "lightgbm"}:
            hint = (
                " On macOS this often means OpenMP is missing; install `libomp` "
                "and retry."
            )
        raise OptionalModelDependencyError(
            f"Could not import optional dependency {module_name!r}.{hint}"
        ) from exc

    return getattr(module, class_name)


def _xgboost_objective(
    trial: optuna.Trial,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_tune: pd.DataFrame,
    y_tune: pd.Series,
    fixed_params: dict,
    class_weight: float,
) -> float:
    """Optuna objective for XGBoost hyperparameter search."""
    XGBClassifier = _import_model_class("xgboost")
    params = {
        **fixed_params,
        "scale_pos_weight": class_weight,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-8, 5.0, log=True),
    }

    model = XGBClassifier(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_tune, y_tune)],
        verbose=False,
    )
    _record_best_iteration(trial, model, model_type="xgboost")
    y_pred_proba = _positive_class_probabilities(model, X_tune)
    return average_precision_score(y_tune, y_pred_proba)


def _lightgbm_objective(
    trial: optuna.Trial,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_tune: pd.DataFrame,
    y_tune: pd.Series,
    fixed_params: dict,
    class_weight: float,
) -> float:
    """Optuna objective for LightGBM hyperparameter search."""
    LGBMClassifier = _import_model_class("lightgbm")
    params = {
        **fixed_params,
        "scale_pos_weight": class_weight,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "num_leaves": trial.suggest_int("num_leaves", 20, 300),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 1e-8, 1.0, log=True),
    }

    model = LGBMClassifier(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_tune, y_tune)],
    )
    _record_best_iteration(trial, model, model_type="lightgbm")
    y_pred_proba = _positive_class_probabilities(model, X_tune)
    return average_precision_score(y_tune, y_pred_proba)


def _catboost_objective(
    trial: optuna.Trial,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_tune: pd.DataFrame,
    y_tune: pd.Series,
    fixed_params: dict,
    class_weight: float,
) -> float:
    """Optuna objective for CatBoost hyperparameter search."""
    CatBoostClassifier = _import_model_class("catboost")
    params = {
        **fixed_params,
        "auto_class_weights": "Balanced",
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "depth": trial.suggest_int("depth", 3, 10),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-8, 10.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 10.0),
        "random_strength": trial.suggest_float("random_strength", 1e-8, 10.0, log=True),
        "border_count": trial.suggest_int("border_count", 32, 255),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 50),
    }

    model = CatBoostClassifier(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=(X_tune, y_tune),
    )
    _record_best_iteration(trial, model, model_type="catboost")
    y_pred_proba = _positive_class_probabilities(model, X_tune)
    return average_precision_score(y_tune, y_pred_proba)


_OBJECTIVES = {
    "xgboost": _xgboost_objective,
    "lightgbm": _lightgbm_objective,
    "catboost": _catboost_objective,
}


def _record_best_iteration(
    trial: optuna.Trial, model: Any, *, model_type: str
) -> None:
    """Record the fitted iteration count needed for a frozen final refit."""
    best_iteration: int | None = None
    if model_type == "xgboost":
        try:
            value = model.best_iteration
        except (AttributeError, TypeError):
            value = None
        if value is not None and value >= 0:
            best_iteration = int(value) + 1
    elif model_type == "lightgbm":
        try:
            value = model.best_iteration_
        except (AttributeError, TypeError):
            value = None
        if value is not None and value > 0:
            best_iteration = int(value)
    elif model_type == "catboost" and hasattr(model, "get_best_iteration"):
        value = model.get_best_iteration()
        if value is not None and value >= 0:
            best_iteration = int(value) + 1
    if best_iteration is not None:
        trial.set_user_attr("best_iteration", best_iteration)


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _frame_digest(X: pd.DataFrame, y: pd.Series) -> str:
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(X, index=True).values.tobytes())
    digest.update(pd.util.hash_pandas_object(y, index=True).values.tobytes())
    return digest.hexdigest()


def _dependency_versions() -> dict[str, str]:
    dependencies = ("numpy", "pandas", "scikit-learn", "optuna", "xgboost", "lightgbm", "catboost")
    resolved = {}
    for package in dependencies:
        try:
            resolved[package] = version(package)
        except PackageNotFoundError:
            resolved[package] = "not-installed"
    return resolved


def _trial_history(study: optuna.Study) -> list[dict[str, Any]]:
    return [
        {
            "number": trial.number,
            "state": trial.state.name,
            "value": trial.value,
            "params": dict(trial.params),
            "distributions": {
                name: str(distribution)
                for name, distribution in trial.distributions.items()
            },
            "user_attrs": dict(trial.user_attrs),
            "system_attrs": dict(trial.system_attrs),
            "intermediate_values": dict(trial.intermediate_values),
            "datetime_start": (
                trial.datetime_start.isoformat() if trial.datetime_start else None
            ),
            "datetime_complete": (
                trial.datetime_complete.isoformat() if trial.datetime_complete else None
            ),
            "duration_seconds": (
                trial.duration.total_seconds() if trial.duration else None
            ),
        }
        for trial in study.trials
    ]


def tune_model(
    model_type: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_tune: pd.DataFrame,
    y_tune: pd.Series,
    config: dict,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Optuna hyperparameter search for a given model type.

    Args:
        model_type: One of "xgboost", "lightgbm", "catboost".
        X_train: Training features.
        y_train: Training labels.
        X_tune: Tuning features.
        y_tune: Tuning labels.
        config: Full configuration dict.

    Returns:
        Dict with best_params (merged fixed + tuned), best average precision, and study.
    """
    training_cfg = config["training"]
    optuna_cfg = training_cfg["optuna"]
    model_cfg = training_cfg["models"][model_type]
    fixed_params = dict(model_cfg["fixed_params"])
    backend = resolve_training_backend(model_type, config)
    fixed_params.update(backend.params)

    class_weight = compute_class_weight(y_train)

    objective_fn = _OBJECTIVES[model_type]
    seed = int(optuna_cfg.get("seed", 42))

    study = optuna.create_study(
        direction=optuna_cfg["direction"],
        study_name=f"{model_type}-tuning",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )

    study.optimize(
        lambda trial: objective_fn(
            trial,
            X_train,
            y_train,
            X_tune,
            y_tune,
            fixed_params,
            class_weight,
        ),
        n_trials=optuna_cfg["n_trials"],
        timeout=optuna_cfg["timeout"],
        show_progress_bar=False,
    )

    # Merge fixed params with best tuned params
    best_params = {**fixed_params, **study.best_params}
    best_iteration = study.best_trial.user_attrs.get("best_iteration")
    if best_iteration is not None:
        iteration_parameter = (
            "iterations" if model_type == "catboost" else "n_estimators"
        )
        best_params[iteration_parameter] = int(best_iteration)
        best_params.pop("early_stopping_rounds", None)

    # Add class weight back
    if model_type in ("xgboost", "lightgbm"):
        best_params["scale_pos_weight"] = class_weight
    elif model_type == "catboost":
        best_params["auto_class_weights"] = "Balanced"

    print(f"\n  {model_type.upper()} — Best average precision: {study.best_value:.4f}")
    print(f"  Best params: {study.best_params}")
    print(
        "  Hardware backend: "
        f"requested={backend.requested_preference}, "
        f"resolved={backend.resolved_device} ({backend.reason})"
    )

    train_digest = _frame_digest(X_train, y_train)
    tune_digest = _frame_digest(X_tune, y_tune)
    reproducibility = {
        "config_sha256": _sha256_json(config),
        "data_sha256": _sha256_json(
            {"train": train_digest, "tune": tune_digest}
        ),
        "split_sha256": _sha256_json(
            {
                "train_index": list(map(str, X_train.index)),
                "tune_index": list(map(str, X_tune.index)),
            }
        ),
        **(provenance or {}),
    }
    return {
        "best_params": best_params,
        "best_value": study.best_value,
        "best_iteration": best_iteration,
        "backend": backend.as_dict(),
        "seed": seed,
        "trial_history": _trial_history(study),
        "dependency_versions": _dependency_versions(),
        "reproducibility": reproducibility,
        "study": study,
    }


def build_model(
    model_type: str,
    params: dict,
    config: dict | None = None,
    backend: dict[str, Any] | None = None,
) -> Any:
    """Instantiate a model with the given parameters.

    Args:
        model_type: One of "xgboost", "lightgbm", "catboost".
        params: Full parameter dict (fixed + tuned).
        config: Optional project config for hardware resolution.
        backend: Optional pre-resolved backend info from ``tune_model``.

    Returns:
        Instantiated model (not yet fitted).
    """
    cfg = config or load_config()
    resolution = backend or resolve_training_backend(model_type, cfg).as_dict()
    init_params = {**resolution["params"], **params}

    model_class = _import_model_class(model_type)
    return model_class(**init_params)

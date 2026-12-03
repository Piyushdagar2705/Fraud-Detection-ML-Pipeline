"""Tests for model evaluation, backend resolution, and optional model builders."""

from __future__ import annotations

import inspect
import numpy as np
import pandas as pd
from pathlib import Path
import pytest
import tomllib

from tabular_ml.config import resolve_training_backend
from tabular_ml.models.evaluation import (
    compute_group_bootstrap_confidence_intervals,
    compute_metrics,
    compute_reliability_data,
    find_optimal_threshold,
    format_results_table,
)
from tabular_ml.models.trainer import compute_class_weight, train_and_evaluate
from tabular_ml.models.tuning import build_model, tune_model
from tests.conftest import optional_dependency_available


XGBOOST_AVAILABLE = optional_dependency_available("xgboost")
LIGHTGBM_AVAILABLE = optional_dependency_available("lightgbm")
CATBOOST_AVAILABLE = optional_dependency_available("catboost")


def test_all_production_probability_calls_route_through_shared_helper():
    source_root = Path(__file__).parents[1] / "src" / "tabular_ml"
    violations = []
    for path in source_root.rglob("*.py"):
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if ".predict_proba(" not in line:
                continue
            if path.name == "predictor.py" and "model.predict_proba" in line:
                continue
            violations.append(f"{path.relative_to(source_root)}:{line_number}")

    assert violations == []


@pytest.fixture
def binary_predictions():
    """Create synthetic binary classification predictions."""
    rng = np.random.RandomState(42)
    n = 500
    y_true = np.concatenate([np.zeros(490), np.ones(10)])
    y_proba = rng.uniform(0, 0.3, n)
    y_proba[y_true == 1] = rng.uniform(0.5, 1.0, 10)
    return y_true, y_proba


@pytest.fixture
def sample_train_data():
    """Small synthetic dataset for optional model-instantiation tests."""
    rng = np.random.RandomState(42)
    n = 100
    X = pd.DataFrame({f"f{i}": rng.randn(n) for i in range(5)})
    y = pd.Series(np.concatenate([np.zeros(95), np.ones(5)]), name="Class")
    return X, y


class TestComputeMetrics:
    def test_models_package_exports_trustworthy_metric_helpers(self):
        import tabular_ml.models as models_package

        assert models_package.compute_reliability_data is compute_reliability_data
        assert (
            models_package.compute_group_bootstrap_confidence_intervals
            is compute_group_bootstrap_confidence_intervals
        )

    def test_returns_all_expected_keys(self, binary_predictions):
        y_true, y_proba = binary_predictions
        metrics = compute_metrics(y_true, y_proba)
        expected_keys = {
            "average_precision",
            "roc_auc",
            "brier",
            "log_loss",
            "f1",
            "precision",
            "recall",
            "specificity",
            "alert_rate",
            "threshold",
            "prevalence",
            "support",
            "tp",
            "fp",
            "fn",
            "tn",
        }
        assert set(metrics.keys()) == expected_keys

    def test_metrics_in_valid_range(self, binary_predictions):
        y_true, y_proba = binary_predictions
        metrics = compute_metrics(y_true, y_proba)
        for key in ["average_precision", "roc_auc", "brier", "f1", "precision", "recall"]:
            assert 0 <= metrics[key] <= 1, f"{key} out of range: {metrics[key]}"

    def test_perfect_predictions(self):
        y_true = np.array([0, 0, 0, 1, 1])
        y_proba = np.array([0.0, 0.1, 0.2, 0.9, 1.0])
        metrics = compute_metrics(y_true, y_proba, threshold=0.5)
        assert metrics["average_precision"] > 0.95
        assert metrics["roc_auc"] > 0.95
        assert metrics["f1"] == 1.0

    def test_custom_threshold(self, binary_predictions):
        y_true, y_proba = binary_predictions
        metrics_high = compute_metrics(y_true, y_proba, threshold=0.9)
        metrics_low = compute_metrics(y_true, y_proba, threshold=0.1)
        assert metrics_high["recall"] <= metrics_low["recall"]

    def test_confusion_counts_and_derived_metrics(self):
        metrics = compute_metrics(
            np.array([0, 0, 0, 1, 1, 1]),
            np.array([0.1, 0.7, 0.2, 0.8, 0.4, 0.9]),
            threshold=0.5,
        )
        assert (metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]) == (2, 1, 1, 2)
        assert metrics["specificity"] == pytest.approx(2 / 3)
        assert metrics["alert_rate"] == pytest.approx(0.5)
        assert metrics["prevalence"] == pytest.approx(0.5)
        assert metrics["support"] == 6

    @pytest.mark.parametrize(
        ("y_true", "y_proba", "message"),
        [
            ([0, 2], [0.1, 0.9], "labels must contain only 0 and 1"),
            ([0, 1], [0.1], "same length"),
            ([0, 1], [0.1, np.nan], "finite"),
            ([0, 1], [0.1, 1.1], "between 0 and 1"),
            ([0, 0], [0.1, 0.2], "both classes"),
        ],
    )
    def test_rejects_invalid_metric_inputs(self, y_true, y_proba, message):
        with pytest.raises(ValueError, match=message):
            compute_metrics(np.asarray(y_true), np.asarray(y_proba))

    def test_equal_frequency_reliability_and_ece(self):
        result = compute_reliability_data(
            np.array([0, 0, 1, 1]),
            np.array([0.1, 0.2, 0.8, 0.9]),
            n_bins=2,
        )
        assert [bin_["count"] for bin_ in result["bins"]] == [2, 2]
        assert result["bins"][0]["mean_probability"] == pytest.approx(0.15)
        assert result["bins"][1]["observed_rate"] == pytest.approx(1.0)
        assert result["ece"] == pytest.approx(0.15)

    def test_group_bootstrap_confidence_intervals_are_reproducible(self):
        y_true = np.tile([0, 1], 20)
        y_proba = np.tile([0.1, 0.9], 20)
        groups = np.repeat(np.arange(20), 2)
        first = compute_group_bootstrap_confidence_intervals(
            y_true, y_proba, groups, n_bootstrap=100
        )
        second = compute_group_bootstrap_confidence_intervals(
            y_true, y_proba, groups, n_bootstrap=100
        )
        assert first == second
        assert first["average_precision"]["estimate"] == pytest.approx(1.0)
        assert first["average_precision"]["lower"] <= first["average_precision"]["upper"]


class TestFindOptimalThreshold:
    def test_returns_float(self, binary_predictions):
        y_true, y_proba = binary_predictions
        threshold = find_optimal_threshold(y_true, y_proba)
        assert isinstance(threshold, float)

    def test_threshold_in_valid_range(self, binary_predictions):
        y_true, y_proba = binary_predictions
        threshold = find_optimal_threshold(y_true, y_proba)
        assert 0 < threshold < 1

    def test_optimal_threshold_gives_good_f1(self, binary_predictions):
        y_true, y_proba = binary_predictions
        threshold = find_optimal_threshold(y_true, y_proba)
        metrics = compute_metrics(y_true, y_proba, threshold=threshold)
        metrics_default = compute_metrics(y_true, y_proba, threshold=0.5)
        assert metrics["f1"] >= metrics_default["f1"]


class TestComputeClassWeight:
    def test_basic_weight(self):
        y = pd.Series([0, 0, 0, 0, 1])
        weight = compute_class_weight(y)
        assert weight == 4.0

    def test_balanced_weight(self):
        y = pd.Series([0, 0, 1, 1])
        weight = compute_class_weight(y)
        assert weight == 1.0

    def test_imbalanced_weight(self):
        y = pd.Series([0] * 577 + [1])
        weight = compute_class_weight(y)
        assert weight == 577.0

    def test_numpy_input(self):
        y = np.array([0, 0, 0, 1])
        weight = compute_class_weight(y)
        assert weight == 3.0


class TestTrainingBackendResolution:
    @pytest.fixture
    def base_config(self):
        return {
            "training": {
                "hardware": {
                    "preference": "auto",
                    "auto_default_device": "cpu",
                    "model_parameters": {
                        "xgboost": {
                            "cpu": {},
                            "gpu": {"device": "cuda"},
                        },
                        "lightgbm": {
                            "cpu": {"device_type": "cpu"},
                            "gpu": {"device_type": "gpu"},
                        },
                        "catboost": {
                            "cpu": {"task_type": "CPU"},
                            "gpu": {"task_type": "GPU"},
                        },
                    },
                }
            }
        }

    def test_auto_uses_cpu_on_apple_silicon(self, base_config):
        resolution = resolve_training_backend(
            "xgboost",
            base_config,
            system_name="Darwin",
            machine_name="arm64",
        )
        assert resolution.resolved_device == "cpu"
        assert resolution.reason == "auto_cpu_on_apple_silicon"

    def test_explicit_gpu_falls_back_on_apple_silicon(self, base_config):
        base_config["training"]["hardware"]["preference"] = "gpu"
        resolution = resolve_training_backend(
            "lightgbm",
            base_config,
            system_name="Darwin",
            machine_name="arm64",
        )
        assert resolution.resolved_device == "cpu"
        assert resolution.params == {"device_type": "cpu"}

    def test_explicit_gpu_uses_gpu_mapping_when_supported(self, base_config):
        base_config["training"]["hardware"]["preference"] = "gpu"
        resolution = resolve_training_backend(
            "catboost",
            base_config,
            system_name="Linux",
            machine_name="x86_64",
        )
        assert resolution.resolved_device == "gpu"
        assert resolution.params == {"task_type": "GPU"}


class TestBuildModel:
    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model type"):
            build_model("unknown_model", {})

    @pytest.mark.integration
    @pytest.mark.skipif(
        not XGBOOST_AVAILABLE,
        reason="xgboost unavailable in this environment (likely missing libomp)",
    )
    def test_xgboost_instantiation(self):
        model = build_model("xgboost", {"n_estimators": 10, "random_state": 42})
        assert hasattr(model, "fit")
        assert hasattr(model, "predict_proba")

    @pytest.mark.integration
    @pytest.mark.skipif(
        not LIGHTGBM_AVAILABLE,
        reason="lightgbm unavailable in this environment (likely missing libomp)",
    )
    def test_lightgbm_instantiation(self):
        model = build_model(
            "lightgbm",
            {"n_estimators": 10, "random_state": 42, "verbosity": -1},
        )
        assert hasattr(model, "fit")
        assert hasattr(model, "predict_proba")

    @pytest.mark.integration
    @pytest.mark.skipif(
        not CATBOOST_AVAILABLE,
        reason="catboost unavailable in this environment",
    )
    def test_catboost_instantiation(self):
        model = build_model(
            "catboost",
            {"iterations": 10, "verbose": 0, "random_seed": 42},
        )
        assert hasattr(model, "fit")
        assert hasattr(model, "predict_proba")

    @pytest.mark.integration
    @pytest.mark.skipif(
        not XGBOOST_AVAILABLE,
        reason="xgboost unavailable in this environment (likely missing libomp)",
    )
    def test_xgboost_can_fit(self, sample_train_data):
        X, y = sample_train_data
        model = build_model(
            "xgboost",
            {
                "n_estimators": 10,
                "random_state": 42,
                "eval_metric": "aucpr",
                "scale_pos_weight": 19.0,
            },
        )
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 2)
        assert (proba >= 0).all() and (proba <= 1).all()


class TestTuningReproducibility:
    def test_frozen_estimator_dependency_floor_is_honest(self):
        with (Path(__file__).parents[1] / "pyproject.toml").open("rb") as handle:
            dependencies = tomllib.load(handle)["project"]["dependencies"]
        requirement_lines = (
            Path(__file__).parents[1] / "requirements.txt"
        ).read_text().splitlines()

        assert "scikit-learn>=1.6.0" in dependencies
        assert "scikit-learn>=1.6.0" in requirement_lines

    @pytest.mark.parametrize(
        ("model_type", "model", "expected_count"),
        [
            ("xgboost", type("XGBoostLike", (), {"best_iteration": 4})(), 5),
            ("lightgbm", type("LightGBMLike", (), {"best_iteration_": 5})(), 5),
            (
                "catboost",
                type("CatBoostLike", (), {"get_best_iteration": lambda self: 4})(),
                5,
            ),
        ],
    )
    def test_model_specific_best_iteration_is_frozen_as_count(
        self, model_type, model, expected_count
    ):
        from tabular_ml.models.tuning import _record_best_iteration

        class Trial:
            def __init__(self):
                self.user_attrs = {}

            def set_user_attr(self, name, value):
                self.user_attrs[name] = value

        trial = Trial()
        _record_best_iteration(trial, model, model_type=model_type)

        assert trial.user_attrs["best_iteration"] == expected_count

    def test_training_and_tuning_apis_name_only_train_and_tune_roles(self):
        for function in (train_and_evaluate, tune_model):
            parameters = set(inspect.signature(function).parameters)
            assert {"X_train", "y_train", "X_tune", "y_tune"} <= parameters
            assert not parameters & {
                "X_val",
                "y_val",
                "X_test",
                "y_test",
                "X_calibration",
                "y_calibration",
            }

    def test_seeded_trials_and_serializable_provenance(self, monkeypatch):
        from tabular_ml.models import tuning

        def objective(trial, X_train, y_train, X_tune, y_tune, fixed, weight):
            value = trial.suggest_float("value", 0.0, 1.0)
            trial.set_user_attr("best_iteration", trial.number + 3)
            return value

        monkeypatch.setitem(tuning._OBJECTIVES, "xgboost", objective)
        config = {
            "training": {
                "optuna": {"n_trials": 4, "timeout": None, "direction": "maximize"},
                "hardware": {
                    "preference": "cpu",
                    "model_parameters": {"xgboost": {"cpu": {}}},
                },
                "models": {"xgboost": {"fixed_params": {"random_state": 42}}},
            }
        }
        X = pd.DataFrame({"x": np.arange(20)})
        y = pd.Series(np.tile([0, 1], 10))

        first = tune_model("xgboost", X, y, X.copy(), y.copy(), config)
        second = tune_model("xgboost", X, y, X.copy(), y.copy(), config)

        assert [trial["params"] for trial in first["trial_history"]] == [
            trial["params"] for trial in second["trial_history"]
        ]
        assert first["seed"] == 42
        assert first["best_iteration"] >= 3
        assert first["reproducibility"]["config_sha256"]
        assert first["reproducibility"]["data_sha256"]
        assert first["reproducibility"]["split_sha256"]
        assert "scikit-learn" in first["dependency_versions"]


class TestFormatResultsTable:
    def test_table_format(self):
        results = [
            {
                "model_name": "A",
                "average_precision": 0.9,
                "roc_auc": 0.95,
                "f1": 0.85,
                "precision": 0.8,
                "recall": 0.9,
            },
            {
                "model_name": "B",
                "average_precision": 0.8,
                "roc_auc": 0.9,
                "f1": 0.75,
                "precision": 0.7,
                "recall": 0.8,
            },
        ]
        table = format_results_table(results)
        assert "| Model |" in table
        assert "| A |" in table
        assert "| B |" in table
        lines = table.strip().split("\n")
        assert "A" in lines[2]
        assert "B" in lines[3]

"""Contracts for immutable model bundles and the shared raw-input predictor."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
DEFAULT_PLOTS = {"precision-recall.png": b"plot"}
RESERVED_PLOT_NAMES = [
    "model.joblib",
    "manifest.json",
    "evaluation.json",
    "split-summary.json",
    "tuning-history.json",
    "calibration.csv",
    "threshold-costs.csv",
    "current.json",
]
_DEFAULT = object()


def _frame(rows: int = 6) -> pd.DataFrame:
    values = np.linspace(-1.0, 1.0, rows * len(FEATURE_COLUMNS)).reshape(
        rows, len(FEATURE_COLUMNS)
    )
    frame = pd.DataFrame(values, columns=FEATURE_COLUMNS)
    frame["Time"] = np.arange(rows, dtype=float)
    frame["Amount"] = np.arange(1, rows + 1, dtype=float)
    return frame


def _fit_calibrated(
    frame: pd.DataFrame, labels: np.ndarray | None = None
) -> CalibratedClassifierCV:
    if labels is None:
        labels = np.tile([0, 1], 7)
    candidate = Pipeline(
        [("scale", StandardScaler()), ("classifier", LogisticRegression())]
    ).fit(frame.iloc[:4], labels[:4])
    return CalibratedClassifierCV(
        FrozenEstimator(candidate), method="sigmoid"
    ).fit(frame.iloc[4:], labels[4:])


def _model() -> CalibratedClassifierCV:
    return _fit_calibrated(_frame(14))


def _manifest() -> dict:
    return {
        "schema_version": 1,
        "release": "0.2.0",
        "created_at_utc": "2026-07-15T12:00:00Z",
        "git": {"sha": "a" * 40, "dirty": False},
        "mlflow": {"run_id": "run-123", "registry_version": "7"},
        "feature_schema": [
            {"name": column, "dtype": "float64"} for column in FEATURE_COLUMNS
        ],
        "fingerprints": {
            "raw_data_sha256": "1" * 64,
            "schema_sha256": "2" * 64,
            "config_sha256": "3" * 64,
            "split_sha256": {
                role: str(index) * 64
                for index, role in enumerate(
                    ("train", "tune", "calibration", "test"), start=4
                )
            },
        },
        "duplicate_policy": "content groups stay within one split",
        "candidate": {"family": "LogisticRegression", "params": {"C": 1.0}},
        "calibration": {"method": "sigmoid", "metrics": {"brier": 0.1}},
        "cost_policy": {
            "name": "review-plus-missed-amount",
            "review_cost": 5.0,
            "missed_fraud_cost": "transaction_amount",
            "threshold": 0.5,
        },
        "metrics": {
            "tune": {"average_precision": 0.8},
            "calibration": {"recall": 0.75},
            "test": {"average_precision": 0.79},
        },
        "runtime": {
            "python": "3.13.5",
            "libraries": {
                "joblib": "1.5.1",
                "numpy": "2.3.1",
                "pandas": "2.3.1",
                "scikit-learn": "1.7.0",
            },
        },
    }


def _write(
    root: Path,
    *,
    manifest: dict | None = None,
    model=_DEFAULT,
    plots=_DEFAULT,
):
    from tabular_ml.artifacts.bundle import write_bundle

    return write_bundle(
        root,
        model=_model() if model is _DEFAULT else model,
        manifest=manifest or _manifest(),
        evaluation={"test": {"average_precision": 0.79}},
        split_summary={"test": {"rows": 2, "positives": 1}},
        tuning_history={"trials": []},
        calibration=pd.DataFrame({"label": [0, 1], "probability": [0.1, 0.9]}),
        threshold_costs=pd.DataFrame({"threshold": [0.5], "total_cost": [5.0]}),
        plots=DEFAULT_PLOTS if plots is _DEFAULT else plots,
    )


def test_bundle_round_trip_has_content_addressed_identity_and_required_evidence(tmp_path):
    from tabular_ml.artifacts.bundle import REQUIRED_BUNDLE_FILES, load_bundle

    written = _write(tmp_path)
    loaded = load_bundle(written.path)

    assert written.manifest == loaded.manifest
    assert written.path.name == written.artifact_id
    assert loaded.artifact_id == loaded.manifest["artifact_id"]
    assert set(REQUIRED_BUNDLE_FILES).issubset(path.name for path in loaded.path.iterdir())
    assert loaded.manifest["model"]["bytes"] == loaded.model_path.stat().st_size
    assert loaded.manifest["model"]["sha256"] == hashlib.sha256(
        loaded.model_path.read_bytes()
    ).hexdigest()
    assert loaded.manifest["plots"] == [
        {
            "name": "precision-recall.png",
            "bytes": 4,
            "sha256": hashlib.sha256(b"plot").hexdigest(),
        }
    ]


def _remove(field):
    return lambda manifest: manifest.pop(field)


def _replace(field, value):
    return lambda manifest: manifest.__setitem__(field, value)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_replace("schema_version", 1.0), "schema version"),
        (_remove("created_at_utc"), "created at utc|UTC timestamp"),
        (_replace("created_at_utc", "yesterday"), "UTC timestamp"),
        (_remove("git"), "git"),
        (_replace("git", {"sha": 123, "dirty": "no"}), "git"),
        (_remove("mlflow"), "mlflow"),
        (_replace("mlflow", {"run_id": [], "registry_version": {}}), "mlflow"),
        (_remove("duplicate_policy"), "duplicate policy"),
        (_replace("duplicate_policy", 3), "duplicate policy"),
        (_remove("candidate"), "candidate"),
        (_replace("candidate", {"family": 2, "params": []}), "candidate"),
        (_remove("calibration"), "calibration"),
        (_replace("calibration", {"method": "isotonic", "metrics": {}}), "calibration"),
        (_remove("cost_policy"), "cost policy"),
        (_replace("cost_policy", {"threshold": 0.5}), "cost policy"),
        (_remove("runtime"), "runtime"),
        (_replace("runtime", {"python": 313, "libraries": []}), "runtime"),
        (_replace("unexpected", True), "unexpected|fields"),
    ],
)
def test_manifest_blocks_fail_closed_on_write_and_load(
    tmp_path, mutate, message
):
    from tabular_ml.artifacts.bundle import BundleValidationError, load_bundle

    invalid = deepcopy(_manifest())
    mutate(invalid)
    with pytest.raises(ValueError, match=message):
        _write(tmp_path / "write", manifest=invalid)

    written = _write(tmp_path / "load")
    manifest_path = written.path / "manifest.json"
    tampered = json.loads(manifest_path.read_text())
    mutate(tampered)
    manifest_path.write_text(json.dumps(tampered))
    with pytest.raises(BundleValidationError, match=message):
        load_bundle(written.path)


@pytest.mark.parametrize(
    "mlflow",
    [
        {"run_id": None, "registry_version": None},
        {"run_id": "run-123", "registry_version": None},
    ],
)
def test_manifest_allows_only_declared_mlflow_nullability(tmp_path, mlflow):
    manifest = _manifest()
    manifest["mlflow"] = mlflow
    assert _write(tmp_path, manifest=manifest).manifest["mlflow"] == mlflow


def test_bundle_rejects_uncalibrated_ndarray_classifier(tmp_path):
    model = DummyClassifier(strategy="prior").fit(
        np.asarray([[0.0], [1.0]]), np.asarray([0, 1])
    )

    with pytest.raises(ValueError, match="fitted sigmoid calibrated|CalibratedClassifierCV"):
        _write(tmp_path, model=model)


def test_bundle_rejects_calibrated_model_with_wrong_feature_order(tmp_path):
    wrong_order = list(reversed(FEATURE_COLUMNS))
    model = _fit_calibrated(_frame(14).loc[:, wrong_order])

    with pytest.raises(ValueError, match="feature order"):
        _write(tmp_path, model=model)


def test_bundle_rejects_calibrated_model_with_noncanonical_classes(tmp_path):
    model = _fit_calibrated(_frame(14), np.tile([1, 2], 7))

    with pytest.raises(ValueError, match="classes.*0.*1"):
        _write(tmp_path, model=model)


def test_bundle_requires_nonempty_plot_inventory(tmp_path):
    with pytest.raises(ValueError, match="at least one plot"):
        _write(tmp_path, plots={})


@pytest.mark.parametrize(
    "name",
    [
        *RESERVED_PLOT_NAMES,
        *(name.upper() for name in RESERVED_PLOT_NAMES),
        "Current.Json",
    ],
)
def test_reserved_plot_name_failure_leaves_no_destination_or_retry_collision(
    tmp_path, name
):
    with pytest.raises(ValueError, match="reserved"):
        _write(tmp_path, plots={name: b"plot"})
    assert list(tmp_path.iterdir()) == []

    assert _write(tmp_path).path.is_dir()


def test_post_publish_validation_failure_is_removed_and_retryable(
    tmp_path, monkeypatch
):
    from tabular_ml.artifacts import bundle

    real_load_bundle = bundle.load_bundle
    attempts = 0

    def fail_first_load(path):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise bundle.BundleValidationError("simulated post-publish failure")
        return real_load_bundle(path)

    monkeypatch.setattr(bundle, "load_bundle", fail_first_load)

    with pytest.raises(bundle.BundleValidationError, match="post-publish"):
        _write(tmp_path)
    assert list(tmp_path.iterdir()) == []

    assert _write(tmp_path).path.is_dir()


def test_bundle_rejects_empty_plot_payload_without_residue(tmp_path):
    with pytest.raises(ValueError, match="empty|positive"):
        _write(tmp_path, plots={"precision-recall.png": b""})

    assert list(tmp_path.iterdir()) == []


def test_load_bundle_rejects_nonpositive_declared_plot_size(tmp_path):
    from tabular_ml.artifacts.bundle import BundleValidationError, load_bundle

    written = _write(tmp_path)
    manifest_path = written.path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["plots"][0]["bytes"] = 0
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(BundleValidationError, match="positive|nonempty"):
        load_bundle(written.path)


@pytest.mark.parametrize("tamper", ["remove", "content"])
def test_bundle_rejects_missing_or_tampered_declared_plot(tmp_path, tamper):
    from tabular_ml.artifacts.bundle import BundleValidationError, load_bundle

    written = _write(tmp_path)
    plot_path = written.path / "precision-recall.png"
    if tamper == "remove":
        plot_path.unlink()
    else:
        plot_path.write_bytes(b"tampered")

    with pytest.raises(BundleValidationError, match="plot"):
        load_bundle(written.path)


def test_bundle_identity_is_recomputed_and_rejects_directory_or_manifest_tampering(tmp_path):
    from tabular_ml.artifacts.bundle import BundleValidationError, load_bundle

    written = _write(tmp_path)
    manifest_path = written.path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifact_id"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(BundleValidationError, match="artifact identity"):
        load_bundle(written.path)


def test_bundle_rejects_model_checksum_tampering(tmp_path):
    from tabular_ml.artifacts.bundle import BundleValidationError, load_bundle

    written = _write(tmp_path)
    with (written.path / "model.joblib").open("ab") as stream:
        stream.write(b"tampered")

    with pytest.raises(BundleValidationError, match="checksum|byte size"):
        load_bundle(written.path)


def test_bundle_rejects_manifest_missing_model_integrity_block(tmp_path):
    from tabular_ml.artifacts.bundle import BundleValidationError, load_bundle

    written = _write(tmp_path)
    manifest_path = written.path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("model")
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(BundleValidationError, match="model"):
        load_bundle(written.path)


@pytest.mark.parametrize("missing", ["model.joblib", "evaluation.json"])
def test_bundle_rejects_missing_required_file(tmp_path, missing):
    from tabular_ml.artifacts.bundle import BundleValidationError, load_bundle

    written = _write(tmp_path)
    (written.path / missing).unlink()

    with pytest.raises(BundleValidationError, match="missing required bundle file"):
        load_bundle(written.path)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda manifest: manifest.update(schema_version=2), "schema version"),
        (
            lambda manifest: manifest["cost_policy"].update(threshold=float("nan")),
            "threshold",
        ),
        (
            lambda manifest: manifest["metrics"]["test"].update(
                average_precision=float("inf")
            ),
            "finite",
        ),
        (
            lambda manifest: manifest["metrics"]["test"].update(
                average_precision="high"
            ),
            "numeric",
        ),
        (
            lambda manifest: manifest["fingerprints"].pop("config_sha256"),
            "fingerprint",
        ),
        (
            lambda manifest: manifest["feature_schema"].reverse(),
            "feature order|feature schema",
        ),
    ],
)
def test_bundle_rejects_invalid_manifest_before_writing(tmp_path, mutate, message):
    manifest = deepcopy(_manifest())
    mutate(manifest)

    with pytest.raises(ValueError, match=message):
        _write(tmp_path, manifest=manifest)
    assert list(tmp_path.iterdir()) == []


def test_bundle_atomic_failure_leaves_no_partial_or_temp_directory(tmp_path, monkeypatch):
    from tabular_ml.artifacts import bundle

    def fail_replace(source, destination):
        raise OSError("simulated atomic rename failure")

    monkeypatch.setattr(bundle.os, "replace", fail_replace)

    with pytest.raises(OSError, match="simulated"):
        _write(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_load_bundle_rejects_incomplete_temp_path(tmp_path):
    from tabular_ml.artifacts.bundle import BundleValidationError, load_bundle

    temporary = tmp_path / ".bundle-tmp-incomplete"
    temporary.mkdir()

    with pytest.raises(BundleValidationError, match="temporary|incomplete"):
        load_bundle(temporary)


def test_predictor_round_trip_and_threshold_equality(tmp_path):
    from tabular_ml.inference.predictor import BundlePredictor

    frame = _frame(3)
    written = _write(tmp_path)
    predictor = BundlePredictor.from_bundle(written.path)
    scored = predictor.predict_frame(frame)
    expected = predictor.model.predict_proba(frame)[:, 1]

    np.testing.assert_allclose(scored["fraud_probability"], expected)
    np.testing.assert_array_equal(scored["is_fraud"], expected >= 0.5)
    assert scored["threshold"].tolist() == [0.5] * len(frame)
    assert scored["artifact_id"].tolist() == [written.artifact_id] * len(frame)


class _ProbabilityModel:
    def __init__(self, classes):
        self.classes_ = np.asarray(classes)

    def predict_proba(self, frame):
        positive = np.full(len(frame), 0.75)
        return np.column_stack([1 - positive, positive])


def test_positive_probability_helper_accepts_exact_binary_class_order():
    from tabular_ml.inference.predictor import _positive_class_probabilities

    probabilities = _positive_class_probabilities(
        _ProbabilityModel([0, 1]), _frame(2)
    )

    np.testing.assert_allclose(probabilities, [0.75, 0.75])


@pytest.mark.parametrize("classes", [[1, 0], [1, 2], [-1, 1]])
def test_positive_probability_helper_rejects_noncanonical_classes(classes):
    from tabular_ml.inference.predictor import _positive_class_probabilities

    with pytest.raises(ValueError, match="classes.*0.*1"):
        _positive_class_probabilities(_ProbabilityModel(classes), _frame(2))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda frame: frame.drop(columns="V28"), "feature order"),
        (
            lambda frame: frame.loc[:, list(reversed(frame.columns))],
            "feature order",
        ),
        (lambda frame: frame.assign(V1=np.nan), "finite"),
        (lambda frame: frame.assign(Amount=-1), "nonnegative"),
    ],
)
def test_predictor_strictly_validates_raw_frame(tmp_path, mutate, message):
    from tabular_ml.inference.predictor import BundlePredictor

    predictor = BundlePredictor.from_bundle(_write(tmp_path).path)

    with pytest.raises(ValueError, match=message):
        predictor.predict_frame(mutate(_frame(2)))


def test_existing_bundle_identity_is_immutable(tmp_path):
    first = _write(tmp_path)

    with pytest.raises(FileExistsError, match="immutable"):
        _write(tmp_path)

    assert first.path.exists()


class RawV1Classifier(ClassifierMixin, BaseEstimator):
    def __init__(self, scale: float = 0.8):
        self.scale = scale

    def fit(self, X, y):
        self.classes_ = np.asarray([0, 1])
        self.prevalence_ = float(np.mean(y))
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(X.columns)
        return self

    def predict_proba(self, X):
        probability = np.clip(
            0.05 + self.prevalence_ + self.scale * X["V1"].to_numpy() / 4,
            0,
            1,
        )
        return np.column_stack([1 - probability, probability])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _raw_partition(start: int, groups: int):
    group_ids = np.repeat(np.arange(start, start + groups), 2)
    labels = np.tile([0, 1], groups)
    frame = pd.DataFrame(
        np.zeros((len(labels), len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS
    )
    frame["Time"] = np.arange(len(labels), dtype=float) + start * 100
    frame["V1"] = labels + np.linspace(0, 0.1, len(labels))
    frame["Amount"] = np.where(labels == 1, 40.0, 2.0)
    frame.index = np.arange(start * 100, start * 100 + len(labels))
    return (frame, pd.Series(labels, index=frame.index, name="Class")), pd.Series(
        group_ids, index=frame.index
    )


def _raw_split_bundle():
    partitions = {
        "train": _raw_partition(0, 15),
        "tune": _raw_partition(100, 10),
        "calibration": _raw_partition(200, 10),
        "test": _raw_partition(300, 10),
    }
    return SimpleNamespace(
        **{role: partition[0] for role, partition in partitions.items()},
        group_ids={role: partition[1] for role, partition in partitions.items()},
        policy="grouped",
        seed=42,
        data_fingerprint="1" * 64,
        schema_fingerprint="2" * 64,
        split_fingerprints={
            role: str(index) * 64
            for index, role in enumerate(partitions, start=4)
        },
    )


def _raw_specifications():
    from tabular_ml.features.engineering import build_feature_pipeline

    return [
        (
            name,
            Pipeline(
                [
                    ("features", build_feature_pipeline()),
                    ("classifier", RawV1Classifier(scale)),
                ]
            ),
        )
        for name, scale in (
            ("XGBoost", 0.8),
            ("LightGBM", 0.9),
            ("CatBoost", 1.0),
        )
    ]


@pytest.mark.parametrize("selected_design", ["Blending", "Stacking"])
def test_selected_ensemble_calibrator_preserves_raw_feature_contract(
    monkeypatch, selected_design
):
    from tabular_ml.models import orchestration

    def forced_scores(candidates, X_tune, y_tune):
        scores = {name: 0.1 for name in orchestration.DESIGN_ORDER}
        scores[selected_design] = 0.9
        return scores

    monkeypatch.setattr(orchestration, "_tune_scores", forced_scores)
    result = orchestration.run_training_workflow(
        _raw_split_bundle(), _raw_specifications(), seed=42
    )

    assert result.calibrator.feature_names_in_.tolist() == FEATURE_COLUMNS


@pytest.mark.anyio
async def test_workflow_bundle_reload_and_api_endpoints_have_probability_parity(tmp_path):
    from httpx import ASGITransport, AsyncClient

    from tabular_ml.api.app import _state, app
    from tabular_ml.artifacts.bundle import write_bundle
    from tabular_ml.inference.predictor import BundlePredictor
    from tabular_ml.models.orchestration import run_training_workflow

    split = _raw_split_bundle()
    result = run_training_workflow(
        split,
        _raw_specifications(),
        seed=42,
    )
    X_test, _ = split.test
    evaluator = BundlePredictor.for_evaluation(
        result.calibrator,
        FEATURE_COLUMNS,
        threshold=result.threshold_selection.threshold,
    )
    evaluator_scores = evaluator.predict_frame(X_test)
    np.testing.assert_allclose(
        evaluator_scores["fraud_probability"], result.test_probabilities
    )

    manifest = _manifest()
    manifest["candidate"] = {
        "family": result.selected_design,
        "params": {"scale": 0.8},
    }
    manifest["cost_policy"]["threshold"] = result.threshold_selection.threshold
    manifest["metrics"]["tune"] = result.tune_scores
    manifest["metrics"]["test"] = result.test_metrics
    calibration_frame, calibration_labels = split.calibration
    calibration_probabilities = BundlePredictor.for_evaluation(
        result.calibrator, FEATURE_COLUMNS
    ).predict_probabilities(calibration_frame)
    written = write_bundle(
        tmp_path,
        model=result.calibrator,
        manifest=manifest,
        evaluation={"test": result.test_metrics},
        split_summary={"test": {"rows": len(X_test)}},
        tuning_history={"trials": []},
        calibration=pd.DataFrame(
            {
                "label": calibration_labels.to_numpy(),
                "probability": calibration_probabilities,
            }
        ),
        threshold_costs=pd.DataFrame(
            {
                "threshold": [result.threshold_selection.threshold],
                "total_cost": [result.threshold_selection.total_cost],
            }
        ),
        plots=DEFAULT_PLOTS,
    )
    loaded = BundlePredictor.from_bundle(written.path)
    loaded_scores = loaded.predict_frame(X_test)
    np.testing.assert_allclose(
        loaded_scores["fraud_probability"], result.test_probabilities
    )

    transactions = [
        {column: float(value) for column, value in row.items()}
        for _, row in X_test.iloc[:2].iterrows()
    ]
    _state["predictor"] = loaded
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            single_response = await client.post("/predict", json=transactions[0])
            batch_response = await client.post(
                "/predict/batch", json={"transactions": transactions}
            )
    finally:
        _state["predictor"] = None

    assert single_response.status_code == batch_response.status_code == 200
    assert single_response.json()["fraud_probability"] == round(
        result.test_probabilities[0], 6
    )
    assert [
        prediction["fraud_probability"]
        for prediction in batch_response.json()["predictions"]
    ] == [round(probability, 6) for probability in result.test_probabilities[:2]]

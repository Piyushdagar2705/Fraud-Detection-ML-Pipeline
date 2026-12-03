"""Contracts for bundle-backed FastAPI inference."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

from tabular_ml.api.app import BUNDLE_ROOT, FEATURE_COLUMNS, _state, app
from tabular_ml.inference.predictor import BundlePredictor
from tests.test_bundle import _write


TRANSACTION = {column: 0.0 for column in FEATURE_COLUMNS}
TRANSACTION["Amount"] = 1.0


@pytest.fixture(autouse=True)
def load_predictor_state(tmp_path):
    predictor = BundlePredictor.from_bundle(_write(tmp_path).path)
    _state["predictor"] = predictor
    yield predictor
    _state["predictor"] = None


@pytest.fixture
def transport():
    return ASGITransport(app=app)


@pytest.mark.anyio
async def test_health_reports_loaded_bundle_metadata(transport, load_predictor_state):
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "model_loaded": True,
        "pipeline_loaded": True,
        "model_name": "LogisticRegression",
        "model_version": "7",
        "schema_version": 1,
        "run_id": "run-123",
        "registry_version": "7",
        "artifact_id": load_predictor_state.artifact_id,
        "threshold": 0.5,
    }


@pytest.mark.anyio
async def test_single_and_batch_use_reloaded_predictor_with_identical_results(
    transport, load_predictor_state
):
    frame = pd.DataFrame([TRANSACTION], columns=FEATURE_COLUMNS)
    expected = load_predictor_state.predict_frame(frame).iloc[0]

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        single_response = await client.post("/predict", json=TRANSACTION)
        batch_response = await client.post(
            "/predict/batch", json={"transactions": [TRANSACTION]}
        )

    assert single_response.status_code == batch_response.status_code == 200
    single = single_response.json()
    batch = batch_response.json()["predictions"][0]
    assert single == batch
    assert single["fraud_probability"] == round(
        float(expected["fraud_probability"]), 6
    )
    assert single["is_fraud"] is bool(expected["is_fraud"])
    assert single["threshold"] == expected["threshold"]
    assert single["artifact_id"] == load_predictor_state.artifact_id


class EqualityModel:
    classes_ = np.asarray([0, 1])

    def predict_proba(self, frame):
        probability = np.full(len(frame), 0.5)
        return np.column_stack([1 - probability, probability])


@pytest.mark.anyio
async def test_probability_equal_to_manifest_threshold_is_fraud(transport):
    _state["predictor"] = BundlePredictor(
        model=EqualityModel(),
        threshold=0.5,
        feature_columns=tuple(FEATURE_COLUMNS),
        metadata={
            "artifact_id": "threshold-artifact",
            "release": "0.2.0",
            "schema_version": 1,
            "candidate": {"family": "Equality"},
            "mlflow": {"run_id": None, "registry_version": None},
            "cost_policy": {"threshold": 0.5},
        },
    )

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/predict", json=TRANSACTION)

    assert response.status_code == 200
    assert response.json()["fraud_probability"] == 0.5
    assert response.json()["is_fraud"] is True


@pytest.mark.anyio
@pytest.mark.parametrize("rows", [1, 10_000])
async def test_batch_accepts_documented_row_boundaries(transport, rows):
    request = {"transactions": [TRANSACTION] * rows}

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/predict/batch", json=request)

    assert response.status_code == 200
    assert response.json()["count"] == rows


@pytest.mark.anyio
async def test_batch_rejects_10_001_rows(transport):
    request = {"transactions": [TRANSACTION] * 10_001}

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/predict/batch", json=request)

    assert response.status_code == 422


@pytest.mark.anyio
@pytest.mark.parametrize(
    "transaction",
    [
        {key: value for key, value in TRANSACTION.items() if key != "Amount"},
        {**TRANSACTION, "Amount": -1.0},
        {**TRANSACTION, "unexpected": 1.0},
        {**TRANSACTION, "V1": float("nan")},
        {**TRANSACTION, "V1": float("inf")},
    ],
)
async def test_single_rejects_missing_extra_negative_and_nonfinite_input(
    transport, transaction
):
    body = json.dumps(transaction, allow_nan=True)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/predict", content=body, headers={"content-type": "application/json"}
        )

    assert response.status_code == 422


@pytest.mark.anyio
async def test_batch_request_forbids_extra_fields(transport):
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/predict/batch",
            json={"transactions": [TRANSACTION], "unexpected": True},
        )

    assert response.status_code == 422


@pytest.mark.anyio
async def test_unavailable_bundle_fails_startup_with_operator_instruction(
    tmp_path, monkeypatch
):
    missing = tmp_path / "missing-bundles"
    _state["predictor"] = None
    monkeypatch.setenv("TABULAR_ML_BUNDLE_DIR", str(missing))

    with pytest.raises(
        RuntimeError,
        match=r"TABULAR_ML_BUNDLE_DIR.*validated model bundle.*promote|materialize",
    ):
        async with app.router.lifespan_context(app):
            pass


def test_default_bundle_root_is_distribution_directory():
    assert BUNDLE_ROOT == "dist/model-bundles"
    assert FEATURE_COLUMNS[0] == "Time"
    assert FEATURE_COLUMNS[-1] == "Amount"

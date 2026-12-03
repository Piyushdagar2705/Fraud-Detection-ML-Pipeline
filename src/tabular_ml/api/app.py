"""FastAPI inference service backed by one validated immutable bundle."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import math
import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from tabular_ml.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionResponse,
    TransactionFeatures,
)
from tabular_ml.artifacts.bundle import RAW_FEATURE_COLUMNS
from tabular_ml.config import load_config
from tabular_ml.inference.predictor import BundlePredictor


FEATURE_COLUMNS = list(RAW_FEATURE_COLUMNS)
BUNDLE_ROOT = "dist/model-bundles"
_state: dict[str, BundlePredictor | None] = {"predictor": None}


def _resolve_bundle_path(root: Path) -> Path:
    if (root / "manifest.json").is_file():
        return root
    pointer = root / "current.json"
    if pointer.is_file():
        try:
            payload = json.loads(pointer.read_text())
            artifact_id = payload["artifact_id"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
            raise ValueError(f"invalid bundle pointer {pointer}: {error}") from error
        return root / str(artifact_id)
    if root.is_dir():
        candidates = sorted(
            child for child in root.iterdir() if (child / "manifest.json").is_file()
        )
        if len(candidates) == 1:
            return candidates[0]
    raise ValueError(f"no current immutable bundle found under {root}")


def _load_configured_predictor() -> BundlePredictor:
    root = Path(os.getenv("TABULAR_ML_BUNDLE_DIR", BUNDLE_ROOT))
    try:
        return BundlePredictor.from_bundle(_resolve_bundle_path(root))
    except Exception as error:
        raise RuntimeError(
            "TABULAR_ML_BUNDLE_DIR must point to a validated model bundle or "
            "materialized bundle root; run the promote/materialize workflow and "
            f"set TABULAR_ML_BUNDLE_DIR. Cause: {error}"
        ) from error


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Validate and load exactly one predictor for the process lifetime."""
    _state["predictor"] = _load_configured_predictor()
    try:
        yield
    finally:
        _state["predictor"] = None


_config = load_config()
_api_config = _config.get("serving", {}).get("api", {})
app = FastAPI(
    title=_api_config.get("title", "Fraud Detection API"),
    description=_api_config.get(
        "description", "Credit card fraud detection inference service."
    ),
    version=_api_config.get("version", "0.2.0"),
    lifespan=lifespan,
)


def _json_safe_validation_detail(value):
    if isinstance(value, dict):
        return {key: _json_safe_validation_detail(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe_validation_detail(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(request, error):
    """Return JSON-compliant 422 details even when the rejected input is non-finite."""
    return JSONResponse(
        status_code=422,
        content={"detail": _json_safe_validation_detail(error.errors())},
    )


def _require_predictor() -> BundlePredictor:
    predictor = _state["predictor"]
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return predictor


def _transaction_to_dataframe(transaction: TransactionFeatures) -> pd.DataFrame:
    return pd.DataFrame([transaction.model_dump()], columns=FEATURE_COLUMNS)


def _transactions_to_dataframe(
    transactions: list[TransactionFeatures],
) -> pd.DataFrame:
    return pd.DataFrame(
        [transaction.model_dump() for transaction in transactions],
        columns=FEATURE_COLUMNS,
    )


def _response_from_row(row: pd.Series, predictor: BundlePredictor) -> PredictionResponse:
    return PredictionResponse(
        is_fraud=bool(row["is_fraud"]),
        fraud_probability=round(float(row["fraud_probability"]), 6),
        threshold=float(row["threshold"]),
        model_name=predictor.model_name,
        model_version=predictor.model_version,
        artifact_id=str(row["artifact_id"]),
    )


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Report loaded artifact identity and registry lineage."""
    predictor = _require_predictor()
    metadata = predictor.metadata
    mlflow = metadata.get("mlflow", {})
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        pipeline_loaded=True,
        model_name=predictor.model_name,
        model_version=predictor.model_version,
        schema_version=int(metadata["schema_version"]),
        run_id=mlflow.get("run_id"),
        registry_version=mlflow.get("registry_version"),
        artifact_id=str(predictor.artifact_id),
        threshold=predictor.threshold,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(transaction: TransactionFeatures) -> PredictionResponse:
    """Score one raw transaction through the shared predictor."""
    predictor = _require_predictor()
    scored = predictor.predict_frame(_transaction_to_dataframe(transaction))
    return _response_from_row(scored.iloc[0], predictor)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Score between one and 10,000 raw transactions in one vectorized call."""
    predictor = _require_predictor()
    scored = predictor.predict_frame(
        _transactions_to_dataframe(request.transactions)
    )
    predictions = [
        _response_from_row(row, predictor) for _, row in scored.iterrows()
    ]
    return BatchPredictionResponse(predictions=predictions, count=len(predictions))

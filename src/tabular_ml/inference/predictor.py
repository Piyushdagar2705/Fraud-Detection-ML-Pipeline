"""The single raw-input scoring and decision path."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from tabular_ml.artifacts.bundle import Bundle, load_bundle


def _positive_class_probabilities(model: Any, frame: Any) -> np.ndarray:
    """Call one binary classifier and validate its positive-class probabilities."""
    predict = getattr(model, "predict_proba", None)
    if not callable(predict):
        raise ValueError("model must provide predict_proba")
    classes = np.asarray(getattr(model, "classes_", None))
    if classes.shape != (2,) or not np.array_equal(classes, np.asarray([0, 1])):
        raise ValueError("model classes must be exactly [0, 1] in that order")
    probabilities = np.asarray(predict(frame), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape != (len(frame), 2):
        raise ValueError("model predict_proba must return one two-class row per input")
    positive = probabilities[:, 1]
    if not np.isfinite(positive).all() or ((positive < 0) | (positive > 1)).any():
        raise ValueError("model probabilities must be finite and between 0 and 1")
    return positive


@dataclass(frozen=True)
class BundlePredictor:
    """Score validated raw frames with a calibrated model and frozen threshold."""

    model: Any
    threshold: float
    feature_columns: tuple[str, ...]
    metadata: Mapping[str, Any]

    @classmethod
    def from_bundle(cls, path: str | Path) -> "BundlePredictor":
        """Load and validate a bundle before constructing its predictor."""
        return cls.from_loaded_bundle(load_bundle(path))

    @classmethod
    def from_loaded_bundle(cls, bundle: Bundle) -> "BundlePredictor":
        """Construct from an already validated bundle."""
        manifest = bundle.manifest
        return cls(
            model=bundle.model,
            threshold=float(manifest["cost_policy"]["threshold"]),
            feature_columns=tuple(entry["name"] for entry in manifest["feature_schema"]),
            metadata=manifest,
        )

    @classmethod
    def for_evaluation(
        cls,
        model: Any,
        feature_columns: Sequence[str],
        *,
        threshold: float = 0.5,
    ) -> "BundlePredictor":
        """Construct the same scoring path before deployment metadata exists."""
        return cls(
            model=model,
            threshold=float(threshold),
            feature_columns=tuple(feature_columns),
            metadata={},
        )

    @property
    def artifact_id(self) -> str | None:
        value = self.metadata.get("artifact_id")
        return None if value is None else str(value)

    @property
    def model_name(self) -> str:
        return str(self.metadata.get("candidate", {}).get("family", "unknown"))

    @property
    def model_version(self) -> str:
        registry_version = self.metadata.get("mlflow", {}).get("registry_version")
        return str(registry_version or self.metadata.get("release", "unknown"))

    def _validated_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("raw inference input must be a pandas DataFrame")
        if list(frame.columns) != list(self.feature_columns):
            raise ValueError("raw inference feature order must exactly match the bundle")
        if frame.empty:
            raise ValueError("raw inference frame must contain at least one row")
        try:
            values = frame.to_numpy(dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("raw inference features must be numeric and finite") from error
        if not np.isfinite(values).all():
            raise ValueError("raw inference features must be finite")
        if "Amount" in frame and (frame["Amount"].to_numpy(dtype=float) < 0).any():
            raise ValueError("Amount must be nonnegative")
        return frame

    def predict_probabilities(self, frame: pd.DataFrame) -> np.ndarray:
        """Return validated positive-class probabilities."""
        validated = self._validated_frame(frame)
        return _positive_class_probabilities(self.model, validated)

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return probability, inclusive decision, threshold, and artifact lineage."""
        probabilities = self.predict_probabilities(frame)
        return pd.DataFrame(
            {
                "fraud_probability": probabilities,
                "is_fraud": probabilities >= self.threshold,
                "threshold": np.full(len(probabilities), self.threshold),
                "artifact_id": np.full(
                    len(probabilities), self.artifact_id, dtype=object
                ),
            },
            index=frame.index,
        )

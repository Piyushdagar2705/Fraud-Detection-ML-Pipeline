"""Content-addressed, immutable serving model bundles."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.utils.validation import check_is_fitted


SCHEMA_VERSION = 1
RELEASE = "0.2.0"
RAW_FEATURE_COLUMNS = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount")
REQUIRED_BUNDLE_FILES = (
    "model.joblib",
    "manifest.json",
    "evaluation.json",
    "split-summary.json",
    "tuning-history.json",
    "calibration.csv",
    "threshold-costs.csv",
)
RESERVED_BUNDLE_FILENAMES = frozenset(
    filename.casefold() for filename in (*REQUIRED_BUNDLE_FILES, "current.json")
)


class BundleValidationError(ValueError):
    """Raised when a serving bundle is incomplete or fails integrity checks."""


@dataclass(frozen=True)
class Bundle:
    """A validated immutable bundle on disk."""

    path: Path
    manifest: Mapping[str, Any]
    model: Any

    @property
    def artifact_id(self) -> str:
        return str(self.manifest["artifact_id"])

    @property
    def model_path(self) -> Path:
        return self.path / "model.joblib"


def _canonical_json(value: Any) -> bytes:
    try:
        payload = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("manifest values must be JSON serializable and finite") from error
    return payload.encode("utf-8")


def _artifact_id(model_bytes: bytes, manifest: Mapping[str, Any]) -> str:
    pre_identity = dict(manifest)
    pre_identity.pop("artifact_id", None)
    digest = hashlib.sha256()
    digest.update(model_bytes)
    digest.update(_canonical_json(pre_identity))
    return digest.hexdigest()


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"manifest {name} must be an object")
    return value


def _require_exact_keys(
    value: Any, required: set[str], name: str
) -> Mapping[str, Any]:
    mapping = _require_mapping(value, name)
    if set(mapping) != required:
        raise ValueError(
            f"manifest {name} must contain exactly: {sorted(required)}"
        )
    return mapping


def _is_nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_hex_digest(value: Any, length: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _validate_created_at_utc(value: Any) -> None:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("manifest created_at_utc must be a UTC timestamp ending in Z")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise ValueError("manifest created_at_utc must be a valid UTC timestamp") from error
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError("manifest created_at_utc must be a valid UTC timestamp")


def _validate_model_contract(model: Any, feature_names: list[str]) -> None:
    if not isinstance(model, CalibratedClassifierCV):
        raise ValueError(
            "bundle model must be a fitted sigmoid calibrated CalibratedClassifierCV"
        )
    if model.method != "sigmoid" or not isinstance(model.estimator, FrozenEstimator):
        raise ValueError(
            "bundle model must use sigmoid calibration over a FrozenEstimator"
        )
    try:
        check_is_fitted(model)
    except Exception as error:
        raise ValueError("bundle model must be fitted before serialization") from error
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("bundle model must provide predict_proba")
    classes = np.asarray(getattr(model, "classes_", None))
    if classes.shape != (2,) or not np.array_equal(classes, np.asarray([0, 1])):
        raise ValueError("bundle model classes must be exactly [0, 1] in that order")
    if not hasattr(model, "feature_names_in_"):
        raise ValueError("bundle model must expose exact feature_names_in_")
    model_names = [str(name) for name in model.feature_names_in_]
    if model_names != feature_names:
        raise ValueError("model feature order does not match manifest feature schema")


def _validate_finite_metrics(value: Any, location: str) -> None:
    if isinstance(value, Mapping):
        if not value:
            raise ValueError(f"manifest {location} must contain numeric metrics")
        for key, nested in value.items():
            _validate_finite_metrics(nested, f"{location}.{key}")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            raise ValueError(f"manifest {location} values must be finite")
    else:
        raise ValueError(f"manifest {location} values must be numeric")


def _validate_manifest(
    manifest: Mapping[str, Any],
    *,
    model: Any | None = None,
    require_identity: bool = False,
) -> None:
    required = {
        "schema_version",
        "release",
        "created_at_utc",
        "git",
        "mlflow",
        "feature_schema",
        "fingerprints",
        "duplicate_policy",
        "candidate",
        "calibration",
        "cost_policy",
        "metrics",
        "runtime",
        "plots",
        "model",
    }
    if require_identity:
        required.add("artifact_id")
    missing = sorted(required.difference(manifest))
    if missing:
        readable = [field.replace("_", " ") for field in missing]
        raise ValueError(f"manifest missing required fields: {readable}")
    unexpected = sorted(set(manifest).difference(required))
    if unexpected:
        raise ValueError(f"manifest contains unexpected fields: {unexpected}")
    if (
        type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError(
            f"unsupported manifest schema version {manifest['schema_version']!r}; "
            f"expected {SCHEMA_VERSION}"
        )
    if manifest["release"] != RELEASE:
        raise ValueError(f"manifest release must be {RELEASE}")
    _validate_created_at_utc(manifest["created_at_utc"])

    git = _require_exact_keys(manifest["git"], {"sha", "dirty"}, "git")
    if not _is_hex_digest(git["sha"], 40) or not isinstance(git["dirty"], bool):
        raise ValueError("manifest git requires a 40-character SHA and boolean dirty flag")
    mlflow = _require_exact_keys(
        manifest["mlflow"], {"run_id", "registry_version"}, "mlflow"
    )
    if any(
        value is not None and not _is_nonempty_string(value)
        for value in mlflow.values()
    ):
        raise ValueError("manifest mlflow values must be nonempty strings or null")
    if not _is_nonempty_string(manifest["duplicate_policy"]):
        raise ValueError("manifest duplicate policy must be a nonempty string")

    candidate = _require_exact_keys(
        manifest["candidate"], {"family", "params"}, "candidate"
    )
    if not _is_nonempty_string(candidate["family"]) or not isinstance(
        candidate["params"], Mapping
    ):
        raise ValueError("manifest candidate requires a family string and params object")
    calibration = _require_exact_keys(
        manifest["calibration"], {"method", "metrics"}, "calibration"
    )
    if calibration["method"] != "sigmoid":
        raise ValueError("manifest calibration method must be sigmoid")
    _validate_finite_metrics(calibration["metrics"], "calibration.metrics")

    feature_schema = manifest["feature_schema"]
    if not isinstance(feature_schema, list):
        raise ValueError("manifest feature schema must be an ordered list")
    try:
        if any(set(entry) != {"name", "dtype"} for entry in feature_schema):
            raise ValueError
        names = [entry["name"] for entry in feature_schema]
        dtypes = [entry["dtype"] for entry in feature_schema]
    except (KeyError, TypeError) as error:
        raise ValueError("manifest feature schema entries require name and dtype") from error
    if names != list(RAW_FEATURE_COLUMNS):
        raise ValueError("manifest feature order must match the raw serving schema")
    if dtypes != ["float64"] * len(RAW_FEATURE_COLUMNS):
        raise ValueError("manifest feature schema requires float64 for every feature")

    cost_policy = _require_exact_keys(
        manifest["cost_policy"],
        {"name", "review_cost", "missed_fraud_cost", "threshold"},
        "cost policy",
    )
    if (
        not _is_nonempty_string(cost_policy["name"])
        or cost_policy["missed_fraud_cost"] != "transaction_amount"
        or isinstance(cost_policy["review_cost"], bool)
        or not isinstance(cost_policy["review_cost"], (int, float))
        or not math.isfinite(float(cost_policy["review_cost"]))
        or float(cost_policy["review_cost"]) < 0
    ):
        raise ValueError("manifest cost policy is incomplete or invalid")
    threshold = cost_policy.get("threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or not 0 <= float(threshold) <= 1
    ):
        raise ValueError("manifest threshold must be finite and between 0 and 1")

    fingerprints = _require_exact_keys(
        manifest["fingerprints"],
        {"raw_data_sha256", "schema_sha256", "config_sha256", "split_sha256"},
        "fingerprints",
    )
    fingerprint_keys = {
        "raw_data_sha256",
        "schema_sha256",
        "config_sha256",
        "split_sha256",
    }
    if set(fingerprints) != fingerprint_keys:
        raise ValueError("manifest fingerprint block is incomplete")
    split_fingerprints = _require_exact_keys(
        fingerprints["split_sha256"],
        {"train", "tune", "calibration", "test"},
        "fingerprints.split_sha256",
    )
    fingerprint_values = [
        fingerprints["raw_data_sha256"],
        fingerprints["schema_sha256"],
        fingerprints["config_sha256"],
        *(split_fingerprints.get(role) for role in ("train", "tune", "calibration", "test")),
    ]
    if any(
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value.lower())
        for value in fingerprint_values
    ):
        raise ValueError("manifest fingerprints must be complete SHA-256 hex digests")

    metrics = _require_exact_keys(
        manifest["metrics"], {"tune", "calibration", "test"}, "metrics"
    )
    for role in ("tune", "calibration", "test"):
        if role not in metrics:
            raise ValueError(f"manifest metrics missing {role} role")
        _validate_finite_metrics(metrics[role], f"metrics.{role}")
    runtime = _require_exact_keys(
        manifest["runtime"], {"python", "libraries"}, "runtime"
    )
    libraries = _require_mapping(runtime["libraries"], "runtime.libraries")
    if (
        not _is_nonempty_string(runtime["python"])
        or not libraries
        or any(
            not _is_nonempty_string(name) or not _is_nonempty_string(version)
            for name, version in libraries.items()
        )
    ):
        raise ValueError("manifest runtime requires Python and library version strings")

    plots = manifest["plots"]
    if not isinstance(plots, list) or not plots:
        raise ValueError("manifest requires at least one plot")
    plot_names: set[str] = set()
    for plot in plots:
        plot = _require_exact_keys(plot, {"name", "sha256", "bytes"}, "plot")
        name = plot["name"]
        if (
            not _is_nonempty_string(name)
            or Path(name).name != name
            or name.casefold() in plot_names
            or name.casefold() in RESERVED_BUNDLE_FILENAMES
            or not _is_hex_digest(plot["sha256"], 64)
            or isinstance(plot["bytes"], bool)
            or not isinstance(plot["bytes"], int)
            or plot["bytes"] <= 0
        ):
            raise ValueError(
                "manifest plot inventory requires unique, nonempty, non-reserved "
                "files with positive byte sizes"
            )
        plot_names.add(name.casefold())

    model_metadata = _require_exact_keys(
        manifest["model"], {"sha256", "bytes"}, "model"
    )
    if (
        not _is_hex_digest(model_metadata["sha256"], 64)
        or isinstance(model_metadata["bytes"], bool)
        or not isinstance(model_metadata["bytes"], int)
        or model_metadata["bytes"] < 0
        or (
            require_identity
            and not _is_hex_digest(manifest["artifact_id"], 64)
        )
    ):
        raise ValueError("manifest model or artifact identity is invalid")
    if model is not None:
        _validate_model_contract(model, names)
    _canonical_json(manifest)


def _write_json(path: Path, value: Any) -> None:
    path.write_bytes(_canonical_json(value) + b"\n")


def write_bundle(
    root: str | Path,
    *,
    model: Any,
    manifest: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    split_summary: Mapping[str, Any],
    tuning_history: Mapping[str, Any],
    calibration: pd.DataFrame,
    threshold_costs: pd.DataFrame,
    plots: Mapping[str, bytes] | None = None,
) -> Bundle:
    """Atomically write one content-addressed bundle beneath ``root``."""
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".bundle-tmp-", dir=root_path))
    destination: Path | None = None
    published = False
    try:
        model_path = temporary / "model.joblib"
        joblib.dump(model, model_path)
        model_bytes = model_path.read_bytes()
        complete_manifest = dict(manifest)
        complete_manifest["model"] = {
            "sha256": hashlib.sha256(model_bytes).hexdigest(),
            "bytes": len(model_bytes),
        }
        if not plots:
            raise ValueError("bundle requires at least one plot")
        plot_inventory = []
        for name, content in sorted(plots.items()):
            if Path(name).name != name or not name:
                raise ValueError("plot names must be plain file names")
            if name.casefold() in RESERVED_BUNDLE_FILENAMES:
                raise ValueError(f"plot name is reserved by the bundle: {name}")
            if not isinstance(content, bytes):
                raise ValueError("plot content must be bytes")
            if not content:
                raise ValueError("plot content must be nonempty")
            plot_inventory.append(
                {
                    "name": name,
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "bytes": len(content),
                }
            )
        complete_manifest["plots"] = plot_inventory
        _validate_manifest(complete_manifest, model=model)
        complete_manifest["artifact_id"] = _artifact_id(model_bytes, complete_manifest)
        artifact_id = complete_manifest["artifact_id"]
        destination = root_path / artifact_id
        if destination.exists():
            raise FileExistsError(
                f"immutable bundle already exists for artifact {artifact_id}"
            )

        _write_json(temporary / "manifest.json", complete_manifest)
        _write_json(temporary / "evaluation.json", evaluation)
        _write_json(temporary / "split-summary.json", split_summary)
        _write_json(temporary / "tuning-history.json", tuning_history)
        calibration.to_csv(temporary / "calibration.csv", index=False)
        threshold_costs.to_csv(temporary / "threshold-costs.csv", index=False)
        for name, content in plots.items():
            (temporary / name).write_bytes(content)

        os.replace(temporary, destination)
        published = True
        return load_bundle(destination)
    except Exception:
        cleanup_path = destination if published else temporary
        shutil.rmtree(cleanup_path, ignore_errors=True)
        raise


def _read_json(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(),
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON value {value}")
            ),
        )
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise BundleValidationError(f"invalid bundle JSON file {path.name}: {error}") from error


def load_bundle(path: str | Path) -> Bundle:
    """Load a model bundle only after strict completeness and integrity checks."""
    bundle_path = Path(path)
    if bundle_path.name.startswith(".bundle-tmp-"):
        raise BundleValidationError("refusing incomplete temporary bundle path")
    if not bundle_path.is_dir():
        raise BundleValidationError(f"bundle directory does not exist: {bundle_path}")
    for filename in REQUIRED_BUNDLE_FILES:
        if not (bundle_path / filename).is_file():
            raise BundleValidationError(f"missing required bundle file: {filename}")

    manifest = _read_json(bundle_path / "manifest.json")
    try:
        _validate_manifest(manifest, require_identity=True)
    except ValueError as error:
        raise BundleValidationError(str(error)) from error
    model_bytes = (bundle_path / "model.joblib").read_bytes()
    try:
        expected_model = _require_mapping(manifest.get("model"), "model")
    except ValueError as error:
        raise BundleValidationError(str(error)) from error
    actual_checksum = hashlib.sha256(model_bytes).hexdigest()
    if expected_model.get("bytes") != len(model_bytes):
        raise BundleValidationError("model byte size does not match manifest")
    if expected_model.get("sha256") != actual_checksum:
        raise BundleValidationError("model checksum does not match manifest")
    for plot in manifest["plots"]:
        plot_path = bundle_path / plot["name"]
        if not plot_path.is_file():
            raise BundleValidationError(f"missing declared plot: {plot['name']}")
        plot_bytes = plot_path.read_bytes()
        if (
            len(plot_bytes) != plot["bytes"]
            or hashlib.sha256(plot_bytes).hexdigest() != plot["sha256"]
        ):
            raise BundleValidationError(f"declared plot integrity mismatch: {plot['name']}")
    expected_artifact_id = _artifact_id(model_bytes, manifest)
    if manifest.get("artifact_id") != expected_artifact_id:
        raise BundleValidationError("manifest artifact identity does not match content")
    if bundle_path.name != expected_artifact_id:
        raise BundleValidationError("bundle directory artifact identity does not match content")

    try:
        model = joblib.load(bundle_path / "model.joblib")
        _validate_manifest(manifest, model=model, require_identity=True)
    except BundleValidationError:
        raise
    except Exception as error:
        raise BundleValidationError(f"unable to load bundle model: {error}") from error
    for filename in ("evaluation.json", "split-summary.json", "tuning-history.json"):
        _read_json(bundle_path / filename)
    return Bundle(path=bundle_path, manifest=manifest, model=model)

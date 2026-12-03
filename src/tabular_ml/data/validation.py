"""Credit-card dataset validation and content fingerprints."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


RAW_FEATURE_COLUMNS = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount")
DEFAULT_TARGET_COLUMN = "Class"


@dataclass(frozen=True)
class DataValidationReport:
    row_count: int
    positives: int
    prevalence: float
    exact_duplicates: int
    duplicate_feature_groups: int
    conflicting_label_groups: int
    raw_data_sha256: str
    schema_sha256: str


def content_group_ids(
    df: pd.DataFrame, target_column: str = DEFAULT_TARGET_COLUMN
) -> pd.Series:
    """Return stable identifiers for rows with identical ordered raw features."""
    expected = list(RAW_FEATURE_COLUMNS)
    missing = [column for column in expected if column not in df.columns]
    if missing:
        raise ValueError(f"cannot group content; missing raw feature columns: {missing}")
    hashes = pd.util.hash_pandas_object(
        df.loc[:, expected], index=False, categorize=False
    ).to_numpy(dtype=np.uint64)
    identifiers = pd.Series(
        [f"{value:016x}" for value in hashes], index=df.index, name="content_group"
    )
    return identifiers


def validate_dataset(
    df: pd.DataFrame,
    target_column: str = "Class",
    raw_path: str | Path | None = None,
) -> DataValidationReport:
    """Validate the exact raw schema and return reproducibility metadata."""
    expected_columns = [*RAW_FEATURE_COLUMNS, target_column]
    if list(df.columns) != expected_columns:
        raise ValueError(
            "dataset columns must exactly match the required ordered schema: "
            f"{expected_columns}"
        )
    if df.isna().to_numpy().any():
        raise ValueError("dataset contains missing values")

    non_numeric = [
        column
        for column in expected_columns
        if not is_numeric_dtype(df[column].dtype) or is_bool_dtype(df[column].dtype)
    ]
    if non_numeric:
        raise ValueError(f"dataset columns must be numeric: {non_numeric}")

    values = df.loc[:, expected_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("dataset values must be finite")
    if (df["Amount"] < 0).any():
        raise ValueError("Amount must be non-negative")

    labels = df[target_column]
    if not labels.isin([0, 1]).all():
        raise ValueError("target values must be 0 or 1")

    groups = content_group_ids(df, target_column=target_column)
    labels_by_group = pd.DataFrame({"group": groups, "label": labels.to_numpy()})
    conflicting_label_groups = int(
        (labels_by_group.groupby("group", sort=False)["label"].nunique() > 1).sum()
    )
    if conflicting_label_groups:
        raise ValueError(
            "dataset contains feature-identical groups with conflicting labels: "
            f"{conflicting_label_groups}"
        )

    group_sizes = groups.value_counts(sort=False)
    schema_payload = json.dumps(
        [(column, str(df[column].dtype)) for column in expected_columns],
        separators=(",", ":"),
    ).encode("utf-8")
    schema_sha256 = hashlib.sha256(schema_payload).hexdigest()
    if raw_path is not None:
        raw_bytes = Path(raw_path).read_bytes()
    else:
        row_hashes = pd.util.hash_pandas_object(
            df.loc[:, expected_columns], index=False, categorize=False
        ).to_numpy(dtype=np.uint64)
        raw_bytes = schema_sha256.encode("ascii") + row_hashes.tobytes()

    row_count = len(df)
    positives = int(labels.sum())
    return DataValidationReport(
        row_count=row_count,
        positives=positives,
        prevalence=float(positives / row_count) if row_count else 0.0,
        exact_duplicates=int(df.duplicated().sum()),
        duplicate_feature_groups=int((group_sizes > 1).sum()),
        conflicting_label_groups=conflicting_label_groups,
        raw_data_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        schema_sha256=schema_sha256,
    )

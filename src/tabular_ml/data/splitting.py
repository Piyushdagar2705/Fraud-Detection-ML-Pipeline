"""Leakage-safe dataset splitting policies."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from tabular_ml.data.validation import content_group_ids, validate_dataset


Partition = tuple[pd.DataFrame, pd.Series]
ROLE_NAMES = ("train", "tune", "calibration", "test")
DEFAULT_PROPORTIONS = (0.6, 0.1, 0.1, 0.2)


@dataclass(frozen=True)
class SplitBundle:
    """Four evaluation roles plus the evidence needed to reproduce them."""

    train: Partition
    tune: Partition
    calibration: Partition
    test: Partition
    group_ids: Mapping[str, pd.Series]
    support: Mapping[str, Mapping[str, int | float]]
    policy: str
    seed: int
    data_fingerprint: str
    schema_fingerprint: str
    split_fingerprints: Mapping[str, str]

    @property
    def partitions(self) -> dict[str, Partition]:
        return {role: getattr(self, role) for role in ROLE_NAMES}

    @property
    def train_groups(self) -> pd.Series:
        return self.group_ids["train"]

    @property
    def tune_groups(self) -> pd.Series:
        return self.group_ids["tune"]

    @property
    def calibration_groups(self) -> pd.Series:
        return self.group_ids["calibration"]

    @property
    def test_groups(self) -> pd.Series:
        return self.group_ids["test"]


def _validated_proportions(proportions: tuple[float, float, float, float]) -> np.ndarray:
    values = np.asarray(proportions, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("proportions must contain four finite values")
    if (values <= 0).any() or not np.isclose(values.sum(), 1.0):
        raise ValueError("proportions must be positive and sum to 1")
    return values


def _split_fingerprint(
    data_fingerprint: str,
    schema_fingerprint: str,
    seed: int,
    role: str,
    positions: np.ndarray,
    groups: pd.Series,
) -> str:
    digest = hashlib.sha256()
    digest.update(data_fingerprint.encode("ascii"))
    digest.update(schema_fingerprint.encode("ascii"))
    digest.update(str(seed).encode("ascii"))
    digest.update(role.encode("ascii"))
    digest.update(positions.astype(np.int64).tobytes())
    digest.update("\n".join(groups.astype(str)).encode("utf-8"))
    return digest.hexdigest()


def _build_bundle(
    df: pd.DataFrame,
    positions_by_role: Mapping[str, np.ndarray],
    groups: pd.Series,
    policy: str,
    seed: int,
    data_fingerprint: str,
    schema_fingerprint: str,
    target_column: str,
) -> SplitBundle:
    partitions: dict[str, Partition] = {}
    role_groups: dict[str, pd.Series] = {}
    support: dict[str, dict[str, int | float]] = {}
    fingerprints: dict[str, str] = {}

    for role in ROLE_NAMES:
        positions = np.asarray(positions_by_role[role], dtype=int)
        role_df = df.iloc[positions]
        X = role_df.drop(columns=target_column).copy()
        y = role_df[target_column].copy()
        selected_groups = groups.iloc[positions].copy()
        partitions[role] = (X, y)
        role_groups[role] = selected_groups
        positives = int(y.sum())
        rows = len(y)
        support[role] = {
            "rows": rows,
            "positives": positives,
            "negatives": rows - positives,
            "prevalence": float(positives / rows) if rows else 0.0,
        }
        fingerprints[role] = _split_fingerprint(
            data_fingerprint,
            schema_fingerprint,
            seed,
            role,
            positions,
            selected_groups,
        )

    group_sets = [set(role_groups[role]) for role in ROLE_NAMES]
    for index, left in enumerate(group_sets):
        for right in group_sets[index + 1 :]:
            if not left.isdisjoint(right):
                raise ValueError("content groups overlap across split roles")

    return SplitBundle(
        train=partitions["train"],
        tune=partitions["tune"],
        calibration=partitions["calibration"],
        test=partitions["test"],
        group_ids=role_groups,
        support=support,
        policy=policy,
        seed=seed,
        data_fingerprint=data_fingerprint,
        schema_fingerprint=schema_fingerprint,
        split_fingerprints=fingerprints,
    )


def make_grouped_splits(
    df: pd.DataFrame,
    target_column: str = "Class",
    seed: int = 42,
    proportions: tuple[float, float, float, float] = DEFAULT_PROPORTIONS,
) -> SplitBundle:
    """Assign deterministic stratified content-group folds to four roles."""
    requested = _validated_proportions(proportions)
    report = validate_dataset(df, target_column=target_column)
    groups = content_group_ids(df, target_column=target_column)
    if groups.nunique() < 10:
        raise ValueError("grouped splitting requires at least 10 content groups")

    y = df[target_column].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    fold_ids = np.full(len(df), -1, dtype=int)
    dummy = np.zeros((len(df), 1), dtype=np.uint8)
    for fold, (_, held_out) in enumerate(splitter.split(dummy, y, groups)):
        fold_ids[held_out] = fold
    if (fold_ids < 0).any():
        raise RuntimeError("not every row was assigned to a grouped fold")

    positions_by_role = {
        "train": np.flatnonzero(fold_ids <= 5),
        "tune": np.flatnonzero(fold_ids == 6),
        "calibration": np.flatnonzero(fold_ids == 7),
        "test": np.flatnonzero(fold_ids >= 8),
    }
    bundle = _build_bundle(
        df,
        positions_by_role,
        groups,
        policy="stratified_group_10_fold",
        seed=seed,
        data_fingerprint=report.raw_data_sha256,
        schema_fingerprint=report.schema_sha256,
        target_column=target_column,
    )

    for role, expected in zip(ROLE_NAMES, requested):
        actual = bundle.support[role]["rows"] / len(df)
        if abs(actual - expected) > 0.02:
            raise ValueError(
                f"{role} proportion {actual:.6f} differs from requested "
                f"{expected:.6f} by more than 0.02"
            )
        if bundle.support[role]["positives"] < 20:
            raise ValueError(f"{role} must contain at least 20 positives")
    return bundle


def make_chronological_splits(
    df: pd.DataFrame,
    target_column: str = "Class",
    seed: int = 42,
    proportions: tuple[float, float, float, float] = DEFAULT_PROPORTIONS,
) -> SplitBundle:
    """Split in Time order without separating equal-Time or content groups."""
    requested = _validated_proportions(proportions)
    report = validate_dataset(df, target_column=target_column)
    groups = content_group_ids(df, target_column=target_column)
    order = np.argsort(df["Time"].to_numpy(), kind="stable")
    ordered_time = df["Time"].to_numpy()[order]
    ordered_groups = groups.to_numpy()[order]

    allowed = [
        position
        for position in range(1, len(df))
        if ordered_time[position - 1] != ordered_time[position]
        and ordered_groups[position - 1] != ordered_groups[position]
    ]
    if len(allowed) < 3:
        raise ValueError("chronological splitting requires at least four boundary groups")

    targets = np.cumsum(requested)[:-1] * len(df)
    boundaries: list[int] = []
    previous = 0
    for boundary_number, target in enumerate(targets):
        remaining = len(targets) - boundary_number - 1
        candidates = [
            position
            for candidate_index, position in enumerate(allowed)
            if position > previous and len(allowed) - candidate_index - 1 >= remaining
        ]
        if not candidates:
            raise ValueError("chronological boundaries would create an empty role")
        selected = min(candidates, key=lambda position: (abs(position - target), position))
        boundaries.append(selected)
        previous = selected

    ordered_roles = np.split(order, boundaries)
    positions_by_role = dict(zip(ROLE_NAMES, ordered_roles))
    return _build_bundle(
        df,
        positions_by_role,
        groups,
        policy="chronological_time_grouped",
        seed=seed,
        data_fingerprint=report.raw_data_sha256,
        schema_fingerprint=report.schema_sha256,
        target_column=target_column,
    )


def legacy_random_split(
    df: pd.DataFrame,
    target_column: str = "Class",
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
) -> dict[str, Partition]:
    """Preserve the v0.1 random split contract for legacy callers."""
    X = df.drop(columns=[target_column])
    y = df[target_column]
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if stratify else None,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=val_size,
        random_state=random_state,
        stratify=y_temp if stratify else None,
    )
    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }

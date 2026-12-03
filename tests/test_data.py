"""Tests for data loading, validation, and leakage-safe splitting."""

import numpy as np
import pandas as pd
import pytest

from tabular_ml.data.loader import load_data, split_data
from tabular_ml.data.splitting import make_chronological_splits, make_grouped_splits
from tabular_ml.data.validation import content_group_ids, validate_dataset


def raw_frame(n: int = 1000, positives: int = 250) -> pd.DataFrame:
    """Construct a canonical-schema frame with unique content groups."""
    values = np.arange(n, dtype=float)
    data = {"Time": values}
    data.update({f"V{i}": values + i / 100 for i in range(1, 29)})
    data["Amount"] = values + 1
    labels = np.zeros(n, dtype=int)
    labels[np.linspace(0, n - 1, positives, dtype=int)] = 1
    data["Class"] = labels
    return pd.DataFrame(data)


@pytest.fixture
def sample_df():
    """Create a small synthetic dataset mimicking the fraud dataset structure."""
    rng = np.random.RandomState(42)
    n = 1000
    data = {
        "Time": rng.uniform(0, 172792, n),
        "Amount": rng.exponential(88, n),
        "Class": np.concatenate([np.zeros(990, dtype=int), np.ones(10, dtype=int)]),
    }
    # Add V1-V28
    for i in range(1, 29):
        data[f"V{i}"] = rng.randn(n)
    return pd.DataFrame(data)


class TestLoadData:
    def test_data_package_exports_evaluation_protocol(self):
        import tabular_ml.data as data_package

        assert data_package.validate_dataset is validate_dataset
        assert data_package.make_grouped_splits is make_grouped_splits
        assert data_package.make_chronological_splits is make_chronological_splits

    def test_load_csv_from_path(self, sample_df, tmp_path):
        """Load a CSV from disk and preserve its columns and row count."""
        csv_path = tmp_path / "creditcard.csv"
        sample_df.to_csv(csv_path, index=False)

        df = load_data(csv_path)
        assert df.shape == sample_df.shape
        assert list(df.columns) == list(sample_df.columns)

    def test_load_missing_file_raises(self):
        """Missing file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_data("data/raw/nonexistent.csv")


class TestSplitData:
    def test_split_sizes(self, sample_df):
        """Verify split proportions are approximately correct."""
        splits = split_data(sample_df, test_size=0.2, val_size=0.2)

        n_total = len(sample_df)
        n_test = len(splits["test"][0])
        n_val = len(splits["val"][0])
        n_train = len(splits["train"][0])

        # All rows accounted for
        assert n_train + n_val + n_test == n_total

        # Approximate proportions (allow 5% tolerance)
        assert abs(n_test / n_total - 0.2) < 0.05
        assert abs(n_val / n_total - 0.16) < 0.05  # 0.2 * 0.8 = 0.16

    def test_no_data_leakage(self, sample_df):
        """Verify no index overlap between splits."""
        splits = split_data(sample_df, test_size=0.2, val_size=0.2)

        train_idx = set(splits["train"][0].index)
        val_idx = set(splits["val"][0].index)
        test_idx = set(splits["test"][0].index)

        assert len(train_idx & val_idx) == 0, "Train/val overlap"
        assert len(train_idx & test_idx) == 0, "Train/test overlap"
        assert len(val_idx & test_idx) == 0, "Val/test overlap"

    def test_stratification_preserves_class_ratio(self, sample_df):
        """Fraud rate should be roughly equal across all splits."""
        splits = split_data(sample_df, test_size=0.2, val_size=0.2, stratify=True)

        original_rate = sample_df["Class"].mean()
        for name, (X, y) in splits.items():
            split_rate = y.mean()
            # Allow 2% absolute tolerance (small dataset)
            assert abs(split_rate - original_rate) < 0.02, (
                f"{name} fraud rate {split_rate:.4f} differs from original {original_rate:.4f}"
            )

    def test_target_separated_from_features(self, sample_df):
        """Target column should not appear in X."""
        splits = split_data(sample_df)
        for name, (X, y) in splits.items():
            assert "Class" not in X.columns, f"Target in {name} features"
            assert y.name == "Class"


class TestValidateDataset:
    def test_reports_known_duplicate_counts_and_stable_fingerprints(self, tmp_path):
        df = raw_frame(5, positives=2)
        df = pd.concat([df, df.iloc[[0]], df.iloc[[0]]], ignore_index=True)
        raw_path = tmp_path / "raw.csv"
        df.to_csv(raw_path, index=False)

        first = validate_dataset(df, raw_path=raw_path)
        second = validate_dataset(df.copy(), raw_path=raw_path)

        assert first.row_count == 7
        assert first.positives == 4
        assert first.prevalence == pytest.approx(4 / 7)
        assert first.exact_duplicates == 2
        assert first.duplicate_feature_groups == 1
        assert first.conflicting_label_groups == 0
        assert first.raw_data_sha256 == second.raw_data_sha256
        assert first.schema_sha256 == second.schema_sha256
        assert content_group_ids(df).iloc[0] == content_group_ids(df).iloc[-1]

    @pytest.mark.parametrize(
        ("mutate", "message"),
        [
            (lambda df: df.drop(columns="V28"), "columns must exactly match"),
            (lambda df: df.assign(V1=np.nan), "missing values"),
            (lambda df: df.assign(V1="not numeric"), "must be numeric"),
            (lambda df: df.assign(V1=np.inf), "finite"),
            (lambda df: df.assign(Amount=-1), "Amount must be non-negative"),
            (lambda df: df.assign(Class=2), "target values must be 0 or 1"),
        ],
    )
    def test_rejects_invalid_dataset(self, mutate, message):
        with pytest.raises(ValueError, match=message):
            validate_dataset(mutate(raw_frame(4, positives=1)))

    def test_rejects_feature_identical_rows_with_conflicting_labels(self):
        df = raw_frame(4, positives=1)
        conflicting = df.iloc[[0]].copy()
        conflicting["Class"] = 1 - conflicting["Class"]
        df = pd.concat([df, conflicting], ignore_index=True)

        with pytest.raises(ValueError, match="conflicting labels"):
            validate_dataset(df)


class TestLeakageSafeSplits:
    def test_grouped_roles_are_deterministic_non_overlapping_and_preserve_duplicates(self):
        df = raw_frame()
        duplicates = df.iloc[[0, 1, 2]].copy()
        df = pd.concat([df, duplicates], ignore_index=True)

        first = make_grouped_splits(df)
        second = make_grouped_splits(df.copy())

        assert first.split_fingerprints == second.split_fingerprints
        assert first.data_fingerprint == second.data_fingerprint
        assert first.schema_fingerprint == second.schema_fingerprint
        role_groups = [set(groups) for groups in first.group_ids.values()]
        for i, left in enumerate(role_groups):
            for right in role_groups[i + 1 :]:
                assert left.isdisjoint(right)
        assert sum(len(partition[0]) for partition in first.partitions.values()) == len(df)
        duplicate_group = content_group_ids(df).iloc[0]
        assert sum((groups == duplicate_group).sum() for groups in first.group_ids.values()) == 2
        assert sum(duplicate_group in groups.values for groups in first.group_ids.values()) == 1

    def test_grouped_split_rejects_insufficient_positive_support(self):
        with pytest.raises(ValueError, match="at least 20 positives"):
            make_grouped_splits(raw_frame(400, positives=40))

    def test_chronological_roles_are_ordered_and_equal_times_stay_together(self):
        df = raw_frame(100, positives=25)
        df.loc[55:64, "Time"] = 60
        split = make_chronological_splits(df)

        roles = ["train", "tune", "calibration", "test"]
        for left, right in zip(roles, roles[1:]):
            assert split.partitions[left][0]["Time"].max() <= split.partitions[right][0]["Time"].min()
        role_by_time = {}
        for role, (X, _) in split.partitions.items():
            for time in X["Time"]:
                assert time not in role_by_time or role_by_time[time] == role
                role_by_time[time] = role

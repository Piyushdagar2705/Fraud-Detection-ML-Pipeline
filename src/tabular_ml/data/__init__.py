"""Data loading, validation, and leakage-safe splitting utilities."""

from tabular_ml.data.loader import load_data, split_data
from tabular_ml.data.splitting import (
    SplitBundle,
    make_chronological_splits,
    make_grouped_splits,
)
from tabular_ml.data.validation import (
    DataValidationReport,
    content_group_ids,
    validate_dataset,
)

__all__ = [
    "DataValidationReport",
    "SplitBundle",
    "content_group_ids",
    "load_data",
    "make_chronological_splits",
    "make_grouped_splits",
    "split_data",
    "validate_dataset",
]

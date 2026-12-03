"""Leakage-safe stacking and blending for raw-input estimators."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.validation import check_is_fitted

from tabular_ml.inference.predictor import _positive_class_probabilities


def _rows(X: pd.DataFrame | np.ndarray, indices: np.ndarray):
    return X.iloc[indices] if hasattr(X, "iloc") else np.asarray(X)[indices]


def _require_unfitted(specifications: list[tuple[str, Any]]) -> None:
    if not specifications:
        raise ValueError("at least one unfitted estimator specification is required")
    names = [name for name, _ in specifications]
    if len(names) != len(set(names)):
        raise ValueError("estimator names must be unique")
    for name, estimator in specifications:
        try:
            check_is_fitted(estimator)
        except NotFittedError:
            continue
        raise ValueError(f"{name} must be an unfitted estimator specification")


class StackingEnsemble(ClassifierMixin, BaseEstimator):
    """Fit raw-input pipelines in group-aware folds and stack genuine OOF scores."""

    def __init__(
        self,
        base_models: list[tuple[str, Any]],
        n_folds: int = 5,
        random_state: int = 42,
    ):
        self.base_models = base_models
        self.n_folds = n_folds
        self.random_state = random_state
        self.meta_learner = LogisticRegression(
            random_state=random_state,
            max_iter=1000,
            class_weight="balanced",
        )
        self._is_fitted = False

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        *,
        groups: pd.Series | np.ndarray,
        fit_meta_learner: bool = True,
        fit_final_estimators: bool = True,
    ) -> "StackingEnsemble":
        """Fit fold-local clones, the OOF meta learner, then full-train clones."""
        _require_unfitted(self.base_models)
        y = np.asarray(y_train)
        group_values = np.asarray(groups)
        if y.ndim != 1 or len(y) != len(X_train):
            raise ValueError("y_train must be one-dimensional and match X_train")
        if group_values.ndim != 1 or len(group_values) != len(y):
            raise ValueError("groups must be one-dimensional and match X_train")
        if len(np.unique(group_values)) < self.n_folds:
            raise ValueError("groups must contain at least n_folds unique values")

        oof = np.full((len(y), len(self.base_models)), np.nan, dtype=float)
        counts = np.zeros(len(y), dtype=int)
        splitter = StratifiedGroupKFold(
            n_splits=self.n_folds,
            shuffle=True,
            random_state=self.random_state,
        )
        self.fold_records_: list[dict[str, Any]] = []
        dummy = np.zeros((len(y), 1), dtype=np.uint8)
        for fold, (train_indices, held_out_indices) in enumerate(
            splitter.split(dummy, y, group_values)
        ):
            X_fold_train = _rows(X_train, train_indices)
            X_fold_held_out = _rows(X_train, held_out_indices)
            y_fold_train = y[train_indices]
            y_fold_held_out = y[held_out_indices]
            fold_models: dict[str, Any] = {}
            fold_scores: dict[str, float] = {}
            for model_index, (name, specification) in enumerate(self.base_models):
                model = clone(specification)
                model.fit(X_fold_train, y_fold_train)
                probabilities = _positive_class_probabilities(
                    model, X_fold_held_out
                )
                oof[held_out_indices, model_index] = probabilities
                fold_models[name] = model
                fold_scores[name] = float(
                    average_precision_score(y_fold_held_out, probabilities)
                )
            counts[held_out_indices] += 1
            self.fold_records_.append(
                {
                    "fold": fold,
                    "train_groups": tuple(sorted(set(group_values[train_indices]))),
                    "held_out_groups": tuple(
                        sorted(set(group_values[held_out_indices]))
                    ),
                    "models": fold_models,
                    "base_scores": fold_scores,
                }
            )

        if not np.isfinite(oof).all() or not np.all(counts == 1):
            raise RuntimeError("every OOF row must be predicted exactly once")
        self.oof_predictions_ = oof
        self.oof_prediction_counts_ = counts
        self.classes_ = np.array([0, 1])
        if fit_meta_learner:
            self.meta_learner.fit(oof, y)
            self.base_weights_ = dict(
                zip(
                    (name for name, _ in self.base_models),
                    self.meta_learner.coef_[0],
                )
            )
        self.fitted_base_models_ = []
        if fit_final_estimators:
            for name, specification in self.base_models:
                fitted = clone(specification).fit(X_train, y)
                self.fitted_base_models_.append((name, fitted))
        self._is_fitted = fit_meta_learner and fit_final_estimators
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("StackingEnsemble is not fitted. Call fit() first.")
        base_predictions = np.column_stack(
            [
                _positive_class_probabilities(model, X)
                for _, model in self.fitted_base_models_
            ]
        )
        positive = _positive_class_probabilities(self.meta_learner, base_predictions)
        return np.column_stack([1 - positive, positive])

    def predict(
        self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5
    ) -> np.ndarray:
        return (_positive_class_probabilities(self, X) >= threshold).astype(int)

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "StackingEnsemble":
        return joblib.load(path)


class BlendingEnsemble(ClassifierMixin, BaseEstimator):
    """Weighted average whose simplex weights are learned only from OOF scores."""

    def __init__(self, base_models: list[tuple[str, Any]]):
        self.base_models = base_models
        self.weights_: np.ndarray | None = None
        self._is_fitted = False

    def fit(
        self,
        oof_predictions: np.ndarray,
        y_train: pd.Series | np.ndarray,
        n_steps: int = 21,
    ) -> "BlendingEnsemble":
        predictions = np.asarray(oof_predictions, dtype=float)
        y = np.asarray(y_train)
        if predictions.shape != (len(y), len(self.base_models)):
            raise ValueError("OOF predictions must match rows and base model count")
        if not np.isfinite(predictions).all():
            raise ValueError("OOF predictions must be finite")
        if n_steps < 2:
            raise ValueError("n_steps must be at least 2")

        best_key: tuple[float, tuple[float, ...]] | None = None
        best_weights: np.ndarray | None = None
        for weights in _simplex_grid(len(self.base_models), n_steps):
            score = float(average_precision_score(y, predictions @ weights))
            key = (-score, tuple(float(value) for value in weights))
            if best_key is None or key < best_key:
                best_key = key
                best_weights = weights
        assert best_weights is not None and best_key is not None
        self.weights_ = best_weights
        self.oof_score_ = -best_key[0]
        self.classes_ = np.array([0, 1])
        self._is_fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("BlendingEnsemble is not fitted. Call fit() first.")
        base_predictions = np.column_stack(
            [
                _positive_class_probabilities(model, X)
                for _, model in self.base_models
            ]
        )
        blended = base_predictions @ self.weights_
        return np.column_stack([1 - blended, blended])

    def predict(
        self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5
    ) -> np.ndarray:
        return (_positive_class_probabilities(self, X) >= threshold).astype(int)

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "BlendingEnsemble":
        return joblib.load(path)


def _simplex_grid(n_models: int, n_steps: int):
    """Yield a deterministic simplex grid for the small set of base learners."""
    if n_models == 1:
        yield np.ones(1)
        return
    denominator = n_steps - 1
    for numerators in product(range(denominator + 1), repeat=n_models - 1):
        used = sum(numerators)
        if used > denominator:
            continue
        final = denominator - used
        yield np.asarray((*numerators, final), dtype=float) / denominator

"""Leakage and serialization contracts for stacking and blending."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from tabular_ml.models.ensemble import BlendingEnsemble, StackingEnsemble


class GroupTrackingTransformer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.fit_groups_ = frozenset(X["group_marker"])
        return self

    def transform(self, X):
        return X[["signal"]].copy()


class SignalClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.offset_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        signal = np.asarray(X["signal"], dtype=float)
        positive = np.clip(0.05 + self.offset_ + self.scale * signal / 4, 0, 1)
        return np.column_stack([1 - positive, positive])


def _raw_training_data():
    groups = np.repeat(np.arange(20), 2)
    y = pd.Series(np.tile([0, 1], 20), name="Class")
    X = pd.DataFrame(
        {
            "group_marker": groups,
            "signal": y.to_numpy() + np.linspace(0, 0.2, len(y)),
        }
    )
    return X, y, groups


def _specifications():
    return [
        (
            "ModelA",
            Pipeline(
                [
                    ("features", GroupTrackingTransformer()),
                    ("model", SignalClassifier(scale=0.8)),
                ]
            ),
        ),
        (
            "ModelB",
            Pipeline(
                [
                    ("features", GroupTrackingTransformer()),
                    ("model", SignalClassifier(scale=1.0)),
                ]
            ),
        ),
    ]


class TestStackingEnsemble:
    def test_each_oof_row_is_predicted_once_without_held_out_group_fit(self):
        X, y, groups = _raw_training_data()
        ensemble = StackingEnsemble(_specifications(), n_folds=5, random_state=42)

        ensemble.fit(X, y, groups=groups)

        np.testing.assert_array_equal(ensemble.oof_prediction_counts_, 1)
        assert ensemble.oof_predictions_.shape == (len(X), 2)
        for fold in ensemble.fold_records_:
            assert set(fold["train_groups"]).isdisjoint(fold["held_out_groups"])
            for pipeline in fold["models"].values():
                assert pipeline.named_steps["features"].fit_groups_.isdisjoint(
                    fold["held_out_groups"]
                )
            assert set(fold["base_scores"]) == {"ModelA", "ModelB"}

    def test_folds_and_predictions_are_deterministic(self):
        X, y, groups = _raw_training_data()
        first = StackingEnsemble(_specifications(), n_folds=5, random_state=42).fit(
            X, y, groups=groups
        )
        second = StackingEnsemble(_specifications(), n_folds=5, random_state=42).fit(
            X, y, groups=groups
        )

        np.testing.assert_allclose(first.oof_predictions_, second.oof_predictions_)
        assert [record["held_out_groups"] for record in first.fold_records_] == [
            record["held_out_groups"] for record in second.fold_records_
        ]

    def test_rejects_an_already_fitted_estimator(self):
        X, y, groups = _raw_training_data()
        fitted = LogisticRegression().fit(X[["signal"]], y)
        ensemble = StackingEnsemble([("fitted", fitted)], n_folds=5)

        with pytest.raises(ValueError, match="unfitted"):
            ensemble.fit(X[["signal"]], y, groups=groups)

    def test_predict_and_serialization_use_final_full_train_models(self, tmp_path):
        X, y, groups = _raw_training_data()
        ensemble = StackingEnsemble(_specifications(), n_folds=5).fit(
            X, y, groups=groups
        )
        path = tmp_path / "stacking.joblib"
        ensemble.save(path)

        loaded = StackingEnsemble.load(path)
        np.testing.assert_allclose(loaded.predict_proba(X), ensemble.predict_proba(X))
        assert loaded.predict(X).shape == (len(X),)

    def test_oof_only_fit_is_not_a_predictable_final_ensemble(self):
        X, y, groups = _raw_training_data()
        ensemble = StackingEnsemble(_specifications(), n_folds=5).fit(
            X,
            y,
            groups=groups,
            fit_final_estimators=False,
        )

        assert ensemble.oof_predictions_.shape == (len(X), 2)
        with pytest.raises(RuntimeError, match="not fitted"):
            ensemble.predict_proba(X)


class TestBlendingEnsemble:
    def test_weights_are_learned_from_oof_and_respect_simplex(self):
        X, y, groups = _raw_training_data()
        stacking = StackingEnsemble(_specifications(), n_folds=5).fit(
            X, y, groups=groups
        )
        blending = BlendingEnsemble(stacking.fitted_base_models_).fit(
            stacking.oof_predictions_, y
        )

        assert (blending.weights_ >= 0).all()
        assert blending.weights_.sum() == pytest.approx(1.0)
        assert blending.oof_score_ >= 0
        probabilities = blending.predict_proba(X)
        assert probabilities.shape == (len(X), 2)
        assert np.isfinite(probabilities).all()

    def test_serialization_preserves_weights_and_predictions(self, tmp_path):
        X, y, groups = _raw_training_data()
        stacking = StackingEnsemble(_specifications(), n_folds=5).fit(
            X, y, groups=groups
        )
        blending = BlendingEnsemble(stacking.fitted_base_models_).fit(
            stacking.oof_predictions_, y
        )
        path = tmp_path / "blend.joblib"
        blending.save(path)

        loaded = BlendingEnsemble.load(path)
        np.testing.assert_allclose(loaded.weights_, blending.weights_)
        np.testing.assert_allclose(loaded.predict_proba(X), blending.predict_proba(X))

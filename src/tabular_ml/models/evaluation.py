"""Model evaluation utilities — metrics, thresholds, and visualization."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _validated_metric_inputs(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    *,
    require_both_classes: bool,
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(y_true)
    probabilities = np.asarray(y_pred_proba)
    if labels.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("labels and probabilities must be one-dimensional")
    if len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must have the same length")
    if not len(labels):
        raise ValueError("labels and probabilities must not be empty")
    try:
        finite_labels = np.isfinite(labels.astype(float)).all()
        finite_probabilities = np.isfinite(probabilities.astype(float)).all()
    except (TypeError, ValueError) as error:
        raise ValueError("labels and probabilities must be numeric and finite") from error
    if not finite_labels or not finite_probabilities:
        raise ValueError("labels and probabilities must be finite")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must contain only 0 and 1")
    probabilities = probabilities.astype(float)
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("probabilities must be between 0 and 1")
    labels = labels.astype(int)
    if require_both_classes and np.unique(labels).size != 2:
        raise ValueError("ranking metrics require both classes in y_true")
    return labels, probabilities


def compute_reliability_data(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Return equal-frequency reliability bins and expected calibration error."""
    labels, probabilities = _validated_metric_inputs(
        y_true, y_pred_proba, require_both_classes=False
    )
    if not isinstance(n_bins, int) or n_bins <= 0:
        raise ValueError("n_bins must be a positive integer")

    order = np.argsort(probabilities, kind="stable")
    bins = []
    weighted_error = 0.0
    for indices in np.array_split(order, min(n_bins, len(order))):
        bin_probabilities = probabilities[indices]
        bin_labels = labels[indices]
        mean_probability = float(bin_probabilities.mean())
        observed_rate = float(bin_labels.mean())
        count = len(indices)
        weighted_error += count * abs(mean_probability - observed_rate)
        bins.append(
            {
                "lower_bound": float(bin_probabilities.min()),
                "upper_bound": float(bin_probabilities.max()),
                "count": count,
                "mean_probability": mean_probability,
                "observed_rate": observed_rate,
            }
        )
    return {"ece": float(weighted_error / len(labels)), "bins": bins}


def compute_metrics(
    y_true: np.ndarray, y_pred_proba: np.ndarray, threshold: float = 0.5
) -> dict[str, float | int]:
    """Compute all relevant classification metrics.

    Args:
        y_true: True binary labels.
        y_pred_proba: Predicted probabilities for the positive class.
        threshold: Classification threshold.

    Returns:
        Dictionary of metric name → value.
    """
    labels, probabilities = _validated_metric_inputs(
        y_true, y_pred_proba, require_both_classes=True
    )
    if not np.isscalar(threshold) or not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if threshold < 0 or threshold > 1:
        raise ValueError("threshold must be between 0 and 1")
    y_pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, y_pred, labels=[0, 1]).ravel()

    return {
        "average_precision": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "f1": float(f1_score(labels, y_pred, zero_division=0)),
        "precision": float(precision_score(labels, y_pred, zero_division=0)),
        "recall": float(recall_score(labels, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "alert_rate": float(y_pred.mean()),
        "threshold": float(threshold),
        "prevalence": float(labels.mean()),
        "support": int(len(labels)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def compute_group_bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    groups: np.ndarray,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute percentile intervals by resampling whole content groups."""
    labels, probabilities = _validated_metric_inputs(
        y_true, y_pred_proba, require_both_classes=True
    )
    group_values = np.asarray(groups)
    if group_values.ndim != 1 or len(group_values) != len(labels):
        raise ValueError("groups must be one-dimensional and match label length")
    if pd.isna(group_values).any():
        raise ValueError("groups must not contain missing values")
    if not isinstance(n_bootstrap, int) or n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be a positive integer")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")

    unique_groups = pd.unique(group_values)
    group_indices = [np.flatnonzero(group_values == group) for group in unique_groups]
    estimate = compute_metrics(labels, probabilities, threshold=threshold)
    sampled_metrics: list[dict[str, float | int]] = []
    rng = np.random.default_rng(seed)
    max_attempts = n_bootstrap * 100
    attempts = 0
    while len(sampled_metrics) < n_bootstrap and attempts < max_attempts:
        attempts += 1
        selected = rng.integers(0, len(unique_groups), size=len(unique_groups))
        indices = np.concatenate([group_indices[index] for index in selected])
        if np.unique(labels[indices]).size != 2:
            continue
        sampled_metrics.append(
            compute_metrics(labels[indices], probabilities[indices], threshold=threshold)
        )
    if len(sampled_metrics) != n_bootstrap:
        raise ValueError("unable to produce bootstrap replicates containing both classes")

    alpha = (1 - confidence_level) / 2
    intervals: dict[str, dict[str, float]] = {}
    for metric, point_estimate in estimate.items():
        if metric == "threshold":
            continue
        samples = np.asarray([result[metric] for result in sampled_metrics], dtype=float)
        intervals[metric] = {
            "estimate": float(point_estimate),
            "lower": float(np.quantile(samples, alpha)),
            "upper": float(np.quantile(samples, 1 - alpha)),
        }
    return intervals


group_bootstrap_confidence_intervals = compute_group_bootstrap_confidence_intervals

ThresholdComparison = dict[str, float | int | None]


@dataclass(frozen=True)
class ThresholdSelection:
    """Frozen amount-aware alert decision and its calibration comparisons."""

    threshold: float
    total_cost: float
    review_cost: float
    missed_cost: float
    predicted_alerts: int
    false_negatives: int
    comparisons: dict[str, ThresholdComparison]

    @property
    def baselines(self) -> dict[str, ThresholdComparison]:
        """Return the non-selected comparison policies."""
        return {
            name: values
            for name, values in self.comparisons.items()
            if name != "selected"
        }


def _cost_at_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
) -> ThresholdComparison:
    predictions = probabilities >= threshold
    false_negative_mask = (labels == 1) & ~predictions
    predicted_alerts = int(predictions.sum())
    review_cost = float(5 * predicted_alerts)
    missed_cost = float(amounts[false_negative_mask].sum())
    return {
        "threshold": float(threshold),
        "total_cost": review_cost + missed_cost,
        "review_cost": review_cost,
        "missed_cost": missed_cost,
        "predicted_alerts": predicted_alerts,
        "false_negatives": int(false_negative_mask.sum()),
    }


def _alert_none_cost(labels: np.ndarray, amounts: np.ndarray) -> ThresholdComparison:
    missed_cost = float(amounts[labels == 1].sum())
    return {
        "threshold": None,
        "total_cost": missed_cost,
        "review_cost": 0.0,
        "missed_cost": missed_cost,
        "predicted_alerts": 0,
        "false_negatives": int(labels.sum()),
    }


def select_cost_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    amounts: np.ndarray,
) -> ThresholdSelection:
    """Minimize review plus missed-amount cost on calibration rows.

    Candidate predictions use the serving boundary ``probability >= threshold``.
    Equal-cost candidates deterministically prefer fewer alerts, then the higher
    threshold.
    """
    labels, probabilities = _validated_metric_inputs(
        y_true, y_pred_proba, require_both_classes=True
    )
    amount_values = np.asarray(amounts, dtype=float)
    if amount_values.ndim != 1 or len(amount_values) != len(labels):
        raise ValueError("amounts must be one-dimensional and match labels")
    if not np.isfinite(amount_values).all() or (amount_values < 0).any():
        raise ValueError("amounts must be finite and nonnegative")

    maximum_probability = float(probabilities.max())
    candidates = probabilities.copy()
    if maximum_probability < 1:
        candidates = np.concatenate(
            [candidates, np.asarray([np.nextafter(maximum_probability, np.inf)])]
        )
    candidates = np.unique(candidates)
    evaluated = [
        _cost_at_threshold(labels, probabilities, amount_values, float(threshold))
        for threshold in candidates
    ]
    selected = min(
        evaluated,
        key=lambda result: (
            result["total_cost"],
            result["predicted_alerts"],
            -result["threshold"],
        ),
    )
    f1_threshold = find_optimal_threshold(labels, probabilities)
    comparisons = {
        "selected": dict(selected),
        "alert_none": _alert_none_cost(labels, amount_values),
        "alert_all": _cost_at_threshold(
            labels, probabilities, amount_values, float(probabilities.min())
        ),
        "threshold_0_5": _cost_at_threshold(
            labels, probabilities, amount_values, 0.5
        ),
        "f1": _cost_at_threshold(
            labels, probabilities, amount_values, f1_threshold
        ),
    }
    return ThresholdSelection(
        threshold=float(selected["threshold"]),
        total_cost=float(selected["total_cost"]),
        review_cost=float(selected["review_cost"]),
        missed_cost=float(selected["missed_cost"]),
        predicted_alerts=int(selected["predicted_alerts"]),
        false_negatives=int(selected["false_negatives"]),
        comparisons=comparisons,
    )


def find_optimal_threshold(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
    """Find the threshold that maximizes F1 score on the precision-recall curve.

    Args:
        y_true: True binary labels.
        y_pred_proba: Predicted probabilities for the positive class.

    Returns:
        Optimal threshold value.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred_proba)
    # F1 = 2 * (precision * recall) / (precision + recall)
    # Avoid division by zero
    denominator = precisions[:-1] + recalls[:-1]
    f1_scores = np.divide(
        2 * precisions[:-1] * recalls[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_idx = np.argmax(f1_scores)
    return float(thresholds[best_idx])


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot the precision-recall curve with average-precision annotation.

    Args:
        y_true: True binary labels.
        y_pred_proba: Predicted probabilities.
        model_name: Name for the plot title.
        save_path: Optional path to save the figure.

    Returns:
        Matplotlib Figure.
    """
    precisions, recalls, _ = precision_recall_curve(y_true, y_pred_proba)
    average_precision = average_precision_score(y_true, y_pred_proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(
        recalls,
        precisions,
        linewidth=2,
        label=f"Average precision = {average_precision:.4f}",
    )
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"Precision-Recall Curve — {model_name}", fontsize=14)
    ax.legend(fontsize=12)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=100)

    plt.close(fig)
    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot a confusion matrix heatmap.

    Args:
        y_true: True binary labels.
        y_pred: Predicted binary labels.
        model_name: Name for the plot title.
        save_path: Optional path to save the figure.

    Returns:
        Matplotlib Figure.
    """
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legitimate", "Fraud"])
    ax.set_yticklabels(["Legitimate", "Fraud"])
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14)

    # Annotate cells
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color=color,
                fontsize=14,
            )

    fig.colorbar(im)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=100)

    plt.close(fig)
    return fig


def format_results_table(results: list[dict[str, Any]]) -> str:
    """Format a list of model results into a readable markdown table.

    Args:
        results: List of dicts with keys: model_name, average_precision, roc_auc,
            f1, precision, recall.

    Returns:
        Markdown-formatted table string.
    """
    header = "| Model | Average Precision | ROC-AUC | F1 | Precision | Recall |"
    separator = "|---|---|---|---|---|---|"
    rows = []
    for r in sorted(results, key=lambda x: x["average_precision"], reverse=True):
        rows.append(
            f"| {r['model_name']} | {r['average_precision']:.4f} | {r['roc_auc']:.4f} "
            f"| {r['f1']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} |"
        )
    return "\n".join([header, separator] + rows)

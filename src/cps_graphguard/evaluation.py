"""Chronological training, calibration and point-wise test evaluation."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .baselines import baseline_scores, standardize
from .models import reconstruction_scores


def evaluate(calibration, scores, labels):
    """Set the threshold exclusively from the normal calibration interval."""
    threshold = np.quantile(calibration, 0.99)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, scores > threshold, average="binary", zero_division=0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auroc": roc_auc_score(labels, scores),
        "auprc": average_precision_score(labels, scores),
        "threshold": threshold,
    }


def compare(stream, seed=42, epochs=60):
    """Return metrics and aligned test scores for all six detectors."""
    cut = stream.train_end
    n_cal = stream.test_start - cut
    train, unseen = standardize(stream.values[:cut], stream.values[cut:])
    scores = baseline_scores(train, unseen, stream.graph, seed)
    for name, use_gsp in [("GCN AE", False), ("GSP-GNN", True)]:
        scores[name] = reconstruction_scores(
            train, unseen, stream.graph, seed, epochs, use_gsp
        )

    labels = stream.labels[stream.test_start:]
    results = {
        name: evaluate(s[:n_cal], s[n_cal:], labels) for name, s in scores.items()
    }
    return results, {name: s[n_cal:] for name, s in scores.items()}

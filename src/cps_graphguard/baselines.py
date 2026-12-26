"""Fit on training rows and return one anomaly score per unseen row."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .gsp import laplacian, smoothness


def standardize(train, unseen):
    scaler = StandardScaler().fit(train)
    return scaler.transform(train), scaler.transform(unseen)


def baseline_scores(train, unseen, graph, seed):
    """Inputs are standardized using training means and standard deviations."""
    forest = IsolationForest(n_estimators=100, random_state=seed).fit(train)
    pca = PCA(n_components=0.90, svd_solver="full").fit(train)
    residual = unseen - pca.inverse_transform(pca.transform(unseen))
    return {
        "Z-score": np.abs(unseen).max(axis=1),
        "Isolation Forest": -forest.score_samples(unseen),
        "PCA": np.mean(residual**2, axis=1),
        "Graph energy": smoothness(unseen, laplacian(graph)),
    }

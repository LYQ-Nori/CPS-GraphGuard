"""Dense spectral operators for small, undirected sensor graphs."""

import networkx as nx
import numpy as np
from scipy.linalg import eigh


def laplacian(graph):
    """Return D - A in ascending sensor ID order."""
    return nx.laplacian_matrix(graph, nodelist=sorted(graph)).toarray().astype(float)


def smoothness(x, lap):
    """Dirichlet energy for each row. Larger values mean less smooth signals."""
    return np.sum((x @ lap) * x, axis=-1)


def graph_fourier(x, lap):
    """Return ascending frequencies, eigenvectors and row-wise coefficients."""
    frequencies, basis = eigh(lap)
    return frequencies, basis, x @ basis

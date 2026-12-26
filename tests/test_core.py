from dataclasses import replace

import networkx as nx
import numpy as np
import pytest
import torch

from cps_graphguard.baselines import standardize
from cps_graphguard.data import generate
from cps_graphguard.evaluation import compare, evaluate
from cps_graphguard.gsp import graph_fourier, laplacian, smoothness


def test_seed_and_labels():
    data = generate()
    other = generate()
    assert nx.is_connected(data.graph)
    assert data.graph.edges == other.graph.edges
    np.testing.assert_array_equal(data.values, other.values)
    assert not np.array_equal(data.values, generate(seed=7).values)
    assert not data.labels[:data.test_start].any()
    np.testing.assert_array_equal(data.labels, data.event != "normal")
    counts = data.affected.sum(axis=1)
    assert set(data.event) == {"normal", "spike", "drift", "correlated"}
    assert (counts[data.event == "correlated"] >= 2).all()
    assert (counts[np.isin(data.event, ["spike", "drift"])] == 1).all()


@pytest.mark.parametrize("kwargs", [{"nodes": 4}, {"steps": 20}])
def test_invalid_dimensions(kwargs):
    with pytest.raises(ValueError):
        generate(**kwargs)


def test_laplacian_and_spectrum():
    lap = laplacian(nx.path_graph(3))
    np.testing.assert_array_equal(lap, [[1, -1, 0], [-1, 2, -1], [0, -1, 1]])
    x = np.array([[1, 1, 1], [1, 2, 4]])
    np.testing.assert_allclose(smoothness(x, lap), [0, 5])
    freq, basis, coeff = graph_fourier(x, lap)
    np.testing.assert_allclose(freq, [0, 1, 3], atol=1e-12)
    np.testing.assert_allclose(coeff @ basis.T, x)
    np.testing.assert_allclose(coeff**2 @ freq, [0, 5], atol=1e-12)


def test_training_statistics_and_threshold():
    train, unseen = standardize([[1], [3]], [[101]])
    np.testing.assert_allclose(train.ravel(), [-1, 1])
    np.testing.assert_allclose(unseen, [[99]])
    row = evaluate(np.arange(101), np.array([1, 99, 100]), [0, 0, 1])
    assert row.pop("threshold") == 99
    assert all(value == 1 for value in row.values())


def test_no_future_leakage():
    torch.set_num_threads(1)
    stream = generate(nodes=8, steps=300)
    changed = stream.values.copy()
    changed[-1] += 100
    first, scores = compare(stream, epochs=2)
    second, altered = compare(replace(stream, values=changed), epochs=2)
    assert len(scores) == 6
    for name, values in scores.items():
        assert first[name]["threshold"] == pytest.approx(second[name]["threshold"])
        np.testing.assert_allclose(values[:-1], altered[name][:-1])
        assert np.isfinite(values).all()

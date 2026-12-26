"""Seeded sensor streams. Columns correspond to integer node IDs."""

from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class SensorStream:
    graph: nx.Graph
    values: np.ndarray
    affected: np.ndarray
    event: np.ndarray
    train_end: int
    test_start: int

    @property
    def labels(self):
        return self.affected.any(axis=1)


def generate(seed=42, nodes=24, steps=1200):
    """Simulate a clean prefix followed by three blocks of injected faults."""
    if nodes < 6 or steps < 300:
        raise ValueError("Need at least 6 sensors and 300 time steps")
    graph = nx.connected_watts_strogatz_graph(nodes, 4, 0.15, seed=seed)
    rng = np.random.default_rng(seed)
    adjacency = nx.to_numpy_array(graph, nodelist=range(nodes))
    transition = adjacency / adjacency.sum(axis=1, keepdims=True)
    # Diffusion couples neighbors. A stable AR process supplies temporal memory.
    state = np.zeros(nodes)
    values = np.empty((steps, nodes))
    for t in range(-100, steps):
        noise = rng.normal(size=nodes)
        state = 0.65 * state + 0.25 * (transition @ state) + 0.28 * (
            noise + transition @ noise
        )
        if t >= 0:
            values[t] = state + 0.6 * np.sin(2 * np.pi * t / 60)

    train_end, test_start = steps // 2, 7 * steps // 10
    affected = np.zeros_like(values, dtype=bool)
    event = np.full(steps, "normal", dtype="<U10")
    for block in np.array_split(np.arange(test_start, steps), 3):
        width = len(block)
        for t in rng.choice(block[: width // 3], max(1, width // 30), replace=False):
            node = rng.integers(nodes)
            values[t, node] += rng.choice([-1, 1]) * rng.uniform(2.0, 4.0)
            affected[t, node] = True
            event[t] = "spike"

        start = width // 3 + rng.integers(width // 10)
        drift = block[start : start + width // 10]
        node = rng.integers(nodes)
        values[drift, node] += rng.choice([-1, 1]) * np.linspace(0.2, 3.2, len(drift))
        affected[drift, node] = True
        event[drift] = "drift"

        start = 2 * width // 3 + rng.integers(width // 10)
        fault = block[start : start + width // 15]
        root = int(rng.integers(nodes))
        region = [root, *graph.neighbors(root)]
        values[np.ix_(fault, region)] += rng.choice([-1, 1]) * rng.uniform(1.5, 2.5)
        affected[np.ix_(fault, region)] = True
        event[fault] = "correlated"

    return SensorStream(graph, values, affected, event, train_end, test_start)

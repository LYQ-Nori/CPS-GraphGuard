# CPS-GraphGuard

[![Tests](https://github.com/LYQ-Nori/CPS-GraphGuard/actions/workflows/tests.yml/badge.svg)](https://github.com/LYQ-Nori/CPS-GraphGuard/actions/workflows/tests.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Graph-Based Anomaly Detection for Cyber-Physical Systems**

Run a CPU benchmark of six anomaly detectors on the same synthetic sensor
network. Inspect the graph, injected faults, per-step scores and thresholds
behind each reported metric. No external dataset or GPU is required.

## Research Motivation

A sensor reading can look ordinary in isolation while disagreeing with its
neighbors. Conversely, a cluster of sensors can fail together and retain
local agreement. When does a graph help distinguish faults from normal
variation? CPS-GraphGuard compares spatial signals, multivariate baselines
and learned reconstructions under one time-ordered evaluation protocol.

## Installation

Start in a fresh Python 3.11+ virtual environment on Windows or Linux.
The CI matrix covers Python 3.11 on Linux and 3.13 on Windows.

```sh
git clone https://github.com/LYQ-Nori/CPS-GraphGuard.git
cd CPS-GraphGuard
pip install -e .
```

For a smaller Linux installation, you can install the CPU build before
`pip install -e .` with `python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu`.
The package caps PyTorch below 2.12 because PyG 2.8.1 imports
`torch.jit.script`. We verified 2.11.0 and observed an import failure on 2.16.0.

## Quick Start

```sh
python -m cps_graphguard.benchmark
```

The command generates the stream, fits the detectors, calibrates thresholds,
prints metrics and writes to `outputs/`. Reusing a directory replaces its
benchmark files. Choose a separate directory for each experiment.

```sh
python -m cps_graphguard.benchmark --seed 7 --epochs 60 --output outputs/seed7
```

| Output | Contents |
| --- | --- |
| `results.csv` | Five metrics and a threshold per detector |
| `scores.csv` | Test time index, binary label, event type and six scores |
| `run.json` | Seed, epochs, split boundaries, platform and package versions |
| `topology.png`, `timeseries.png` | Sensor graph and test signals with labeled fault intervals |
| `performance.png`, `roc.png` | Metric comparison and ROC curves |

## Architecture Diagram

```mermaid
flowchart TD
    G[Connected sensor graph] --> S[Diffusion and temporal dynamics]
    S --> D[Chronological split]
    D --> T[Clean training data]
    D --> C[Clean calibration data]
    D --> X[Test data with injected faults]
    G --> M[Six detectors]
    T -->|Fit scaler and models| M
    M --> B[Calibration scores]
    C --> B
    B --> Q[99th percentile thresholds]
    M --> R[Test scores]
    X --> R
    R --> E[Point-wise evaluation]
    Q --> E
    X -->|Labels only| E
    E --> O[CSVs, metadata and figures]
```

## Methodology

### Sensor stream

The [generator](src/cps_graphguard/data.py) creates a connected Watts–Strogatz
graph with 24 nodes, initial degree 4 and rewiring probability 0.15.
With neighbor averaging matrix P and independent standard Gaussian innovations
ε, the state follows

```text
s(t) = 0.65 s(t-1) + 0.25 P s(t-1) + 0.28 (I + P) ε(t)
x(t) = s(t) + 0.6 sin(2πt / 60)
```

After 100 warm-up steps, the generator retains 1,200 snapshots. Each of
three test blocks contains four random single-sensor spikes, a 12-step
linear drift and an eight-step offset shared by a node and its neighbors.
Signs and sensor locations are seeded. The generator returns a node mask
and an event type. Any affected sensor makes the time step positive.

### Protocol

| Zero-based time steps | Role | Data use |
| --- | --- | --- |
| 0–599 | Training | Fit per-sensor means, scales, PCA, forest and neural weights |
| 600–839 | Calibration | Estimate each detector's 99th percentile on normal scores |
| 840–1199 | Test | Score 288 normal and 72 anomalous time steps |

The topology is fixed before simulation. Each detector scores a snapshot
independently. An alarm requires a score strictly above the calibration
threshold. Test labels enter only after scoring. Precision, recall and F1
use these binary decisions, with undefined precision set to zero. AUROC and
AUPRC use continuous scores. AUPRC is non-interpolated average precision
(`average_precision_score`). All metrics are point-wise, without expanding
a detection to the rest of its event.

### Detectors

| Method | Anomaly score |
| --- | --- |
| Z-score | Maximum absolute standardized reading |
| Isolation Forest | Negative `score_samples` from 100 trees |
| PCA | Mean squared residual after retaining at least 90% of training variance |
| Graph energy | Dirichlet energy xᵀLx on standardized readings |
| GCN AE | Maximum squared node reconstruction error |
| GSP-GNN | Same error with a second input channel measuring deviation from the neighbor mean |

The [GSP module](src/cps_graphguard/gsp.py) computes the combinatorial
Laplacian L = D − A and graph Fourier coefficients in its orthonormal
eigenbasis. In that basis, energy is the sum of squared coefficients
weighted by eigenvalues. The benchmark computes energy directly.
[Both autoencoders](src/cps_graphguard/models.py) use two PyTorch Geometric
GCN layers with 12 hidden channels and a ReLU between layers. GSP-GNN
adds the high-pass feature (I − P)x. Both reconstruct the standardized
reading, minimizing full-batch mean squared error with Adam at 0.02 for
60 epochs.

## Experimental Results

One Windows CPU run with seed 42 and 60 epochs. Values are rounded to four
decimals. See the [full metrics](results/results.csv), [test scores](results/scores.csv)
and [environment](results/run.json).

| Detector | Precision | Recall | F1 | AUROC | AUPRC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Z-score | 1.0000 | 0.4167 | 0.5882 | 0.7799 | 0.6982 |
| Isolation Forest | 0.0000 | 0.0000 | 0.0000 | 0.5646 | 0.2694 |
| PCA | 0.8571 | 0.6667 | 0.7500 | 0.9228 | 0.8468 |
| Graph energy | 0.9184 | 0.6250 | 0.7438 | 0.9141 | 0.8246 |
| GCN AE | 0.9778 | 0.6111 | 0.7521 | 0.9012 | 0.8244 |
| GSP-GNN | 1.0000 | 0.5556 | 0.7143 | 0.8894 | 0.8189 |

GCN AE detected 44 of 72 anomalous steps with one false alarm. PCA detected
48 with eight false alarms and led both ranking metrics. GSP-GNN detected all
12 spikes but only 17 of 36 drift steps and 11 of 24 correlated fault steps.
Adding the high-pass feature did not improve F1 in this run. Isolation Forest
made no alarms at the calibrated threshold. Its ranking metrics still measure
how well it orders test samples.

## Visualization

![Sensor readings with spike, drift and correlated fault intervals above GSP-GNN scores and the calibration threshold](results/timeseries.png)

| Sensor topology | Test ROC curves |
| --- | --- |
| ![Graph with numbered nodes](results/topology.png) | ![ROC curves for six detectors](results/roc.png) |

![Five point-wise metrics for six detectors](results/performance.png)

## Reproducibility

Check out `v0.1.0` to reproduce the release. The reference run uses the
default command above. The CLI sets one PyTorch CPU thread. The seed controls
topology, dynamics, injection, forest fitting and neural initialization.
Dependency versions and floating-point arithmetic can affect scores.
A second Windows environment reproduced the table to four decimal places.

To run the tests, including a future-sample perturbation check and a
subprocess smoke test that recomputes metrics from CSV files, use

```sh
python -m pip install -e ".[test]"
python -m pytest -q
```

## Limitations

- This is one synthetic graph and one seed. Small differences in F1 do not
  establish a reliable ordering or industrial performance.
- The simulation assumes known links, clean training and calibration,
  synchronous measurements and no missing values.
- The models use snapshots. Temporal dynamics enter the data generator only.
  Point-wise metrics do not measure event detection delay.
- Dense operators target small graphs. This release has no real-time control
  or safety function.

## Roadmap

- Evaluate multiple seeds, graph perturbations and detection delays.
- Test on real industrial datasets with documented usage rights and temporal splits.
- Study game-theoretic resource allocation for limited sensor monitoring budgets.
- Investigate privacy-preserving learning across sites and measure the accuracy cost.

## Citation

If you use this software, cite the release using [CITATION.cff](CITATION.cff).

> LYQ-Nori. *CPS-GraphGuard: Graph-Based Anomaly Detection for Cyber-Physical Systems*.
> Version 0.1.0. [GitHub release](https://github.com/LYQ-Nori/CPS-GraphGuard/releases/tag/v0.1.0).

## License

[MIT](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) for development and reporting guidance.

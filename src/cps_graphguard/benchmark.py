"""Run with python -m cps_graphguard.benchmark."""

import argparse
import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path

import torch

from .data import generate
from .evaluation import compare
from .plots import render


def run(out, seed=42, epochs=60):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stream = generate(seed=seed)
    results, scores = compare(stream, seed, epochs)

    with (out / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, ["model", *next(iter(results.values()))], lineterminator="\n")
        writer.writeheader()
        for name, row in results.items():
            writer.writerow(dict(model=name, **row))
            print(f"{name:18}" + "  ".join(f"{k}={v:.4f}" for k, v in row.items()))

    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["step", "label", "event", *scores])
        for t, row in enumerate(zip(*scores.values(), strict=True), stream.test_start):
            writer.writerow([t, int(stream.labels[t]), stream.event[t], *row])

    packages = ["numpy", "scipy", "networkx", "matplotlib", "scikit-learn", "torch", "torch-geometric"]
    metadata = {
        "seed": seed, "epochs": epochs, "device": "cpu",
        "steps": len(stream.values), "nodes": len(stream.graph),
        "train_end_exclusive": stream.train_end, "test_start": stream.test_start,
        "system": platform.system(), "python": platform.python_version(),
        "versions": {name: version(name) for name in packages},
    }
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    render(stream, results, scores, out)
    print(f"Saved results to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.seed, args.epochs)


if __name__ == "__main__":
    main()

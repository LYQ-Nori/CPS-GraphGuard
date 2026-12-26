import csv
import json
import subprocess
import sys

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def test_cli(tmp_path):
    subprocess.run(
        [sys.executable, "-m", "cps_graphguard.benchmark", "--epochs", "2"],
        cwd=tmp_path, check=True,
    )
    out = tmp_path / "outputs"
    for stem in ("performance", "roc", "timeseries", "topology"):
        assert (out / f"{stem}.png").read_bytes().startswith(b"\x89PNG")
    assert json.loads((out / "run.json").read_text())["epochs"] == 2
    with (out / "scores.csv").open() as file:
        scores = list(csv.DictReader(file))
    with (out / "results.csv").open() as file:
        results = list(csv.DictReader(file))
    assert len(results) == 6
    assert [int(r["step"]) for r in scores] == list(range(840, 1200))
    y = [int(r["label"]) for r in scores]
    assert sum(y) == 72
    for row in results:
        values = np.array([float(r[row["model"]]) for r in scores])
        predictions = values > float(row["threshold"])
        assert float(row["f1"]) == pytest.approx(f1_score(y, predictions))
        assert float(row["auroc"]) == pytest.approx(roc_auc_score(y, values))
        assert float(row["auprc"]) == pytest.approx(average_precision_score(y, values))

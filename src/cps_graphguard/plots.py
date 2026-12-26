"""Headless figures for the benchmark."""

import networkx as nx
import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import roc_curve


def render(stream, results, scores, out):
    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")

    fig = Figure(figsize=(5, 5), layout="constrained")
    ax = fig.subplots()
    nx.draw_networkx(
        stream.graph, pos=nx.circular_layout(stream.graph), ax=ax,
        node_color="#125b68", font_color="white", font_size=8, node_size=320,
        edge_color="#94acb4",
    )
    ax.set_title("Sensor topology  /  node IDs")
    ax.set_axis_off()
    save(fig, "topology")

    fig = Figure(figsize=(8, 3.6), layout="constrained")
    ax = fig.subplots()
    metrics = ["precision", "recall", "f1", "auroc", "auprc"]
    table = np.array([[row[m] for m in metrics] for row in results.values()])
    ax.imshow(table, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(5), ["Precision", "Recall", "F1", "AUROC", "AUPRC"])
    ax.set_yticks(range(len(results)), list(results))
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    for (i, j), v in np.ndenumerate(table):
        ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                color="white" if v > 0.62 else "#122442")
    save(fig, "performance")

    fig = Figure(figsize=(6, 4), layout="constrained")
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], "--", color="0.7")
    start = stream.test_start
    for name, values in scores.items():
        fpr, tpr, _ = roc_curve(stream.labels[start:], values)
        ax.step(fpr, tpr, where="post", label=f"{name}  {results[name]['auroc']:.3f}")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Test ROC")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, "roc")

    fig = Figure(figsize=(10, 5), layout="constrained")
    signal, score = fig.subplots(2, 1, sharex=True)
    t = np.arange(start, len(stream.values))
    signal.plot(t, stream.values[start:], color="#52748c", alpha=0.3, lw=0.7)
    signal.set(ylabel="Sensor reading", title="Test interval  /  injected faults")
    score.plot(t, scores["GSP-GNN"], color="#124b5e", lw=1.4)
    score.axhline(results["GSP-GNN"]["threshold"], ls="--", color="#a42b3e",
                  label="Calibration threshold")
    for kind, color in zip(["spike", "drift", "correlated"], ["#da8335", "#7054b5", "#13997e"]):
        times = t[stream.event[start:] == kind]
        for ax in [signal, score]:
            for i, step in enumerate(times):
                ax.axvspan(step - 0.5, step + 0.5, color=color, alpha=0.28,
                           lw=0, label=kind if i == 0 else None)
    score.set(xlabel="Time step", ylabel="GSP-GNN score", xlim=(t[0]-0.5, t[-1]+0.5))
    score.legend(ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.24))
    save(fig, "timeseries")

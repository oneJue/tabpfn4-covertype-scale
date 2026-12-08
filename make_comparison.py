#!/usr/bin/env python3
"""Compare TabPFN-4 and TabPFN-3.5 at matched training sizes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def load(name: str) -> list[dict]:
    runs = json.loads((RESULTS / name).read_text())
    return sorted(runs, key=lambda run: run["train_rows_requested"])


def main() -> None:
    v4 = load("runs_main.json")
    v35 = load("runs_baseline35.json")
    by_size_v4 = {run["train_rows_actual"]: run for run in v4}
    by_size_v35 = {run["train_rows_actual"]: run for run in v35}
    shared = sorted(set(by_size_v4) & set(by_size_v35))

    columns = [
        "train_rows",
        "v4_accuracy",
        "v35_accuracy",
        "accuracy_delta_v4_minus_v35",
        "v4_end_to_end_s",
        "v35_end_to_end_s",
        "v4_tokens",
        "v35_tokens",
    ]
    with (RESULTS / "model_comparison.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for rows in shared:
            a, b = by_size_v4[rows], by_size_v35[rows]
            writer.writerow(
                [
                    rows,
                    f"{a['metrics']['accuracy']:.6f}",
                    f"{b['metrics']['accuracy']:.6f}",
                    f"{a['metrics']['accuracy'] - b['metrics']['accuracy']:.6f}",
                    f"{a['total_seconds']:.2f}",
                    f"{b['total_seconds']:.2f}",
                    a["usage_delta"],
                    b["usage_delta"],
                ]
            )

    lines = [
        "| Training rows | TabPFN-4 accuracy | TabPFN-3.5 accuracy | Δ (v4 − v3.5) | v4 end-to-end (s) | v3.5 end-to-end (s) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for rows in shared:
        a, b = by_size_v4[rows], by_size_v35[rows]
        acc_a, acc_b = a["metrics"]["accuracy"], b["metrics"]["accuracy"]
        lines.append(
            f"| {rows:,} | {100 * acc_a:.2f}% | {100 * acc_b:.2f}% | "
            f"{100 * (acc_a - acc_b):+.2f} pp | {a['total_seconds']:.1f} | {b['total_seconds']:.1f} |"
        )
    (RESULTS / "model_comparison.md").write_text("\n".join(lines) + "\n")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    rows = np.array(shared) / 1000
    v4_acc = np.array([100 * by_size_v4[r]["metrics"]["accuracy"] for r in shared])
    v35_acc = np.array([100 * by_size_v35[r]["metrics"]["accuracy"] for r in shared])
    v4_time = np.array([by_size_v4[r]["total_seconds"] for r in shared])
    v35_time = np.array([by_size_v35[r]["total_seconds"] for r in shared])
    v4_tokens = np.array([by_size_v4[r]["usage_delta"] for r in shared]) / 1000
    v35_tokens = np.array([by_size_v35[r]["usage_delta"] for r in shared]) / 1000

    ax = axes[0]
    ax.plot(rows, v4_acc, marker="o", lw=2.5, color="#4C5FD5", label="TabPFN-4")
    ax.plot(rows, v35_acc, marker="s", lw=2.0, color="#12A594", label="TabPFN-3.5")
    hand, lab = ax.get_legend_handles_labels()
    ax.legend(hand, lab, frameon=False)
    ax.set_title("Accuracy at matched training rows")
    ax.set_xlabel("Training rows (thousands)")
    ax.set_ylabel("Accuracy (%)")

    ax = axes[1]
    ax.plot(rows, v4_time, marker="o", lw=2.5, color="#D97706", label="TabPFN-4")
    ax.plot(rows, v35_time, marker="s", lw=2.0, color="#E86FA7", label="TabPFN-3.5")
    ax.set_yscale("log")
    hand, lab = ax.get_legend_handles_labels()
    ax.legend(hand, lab, frameon=False)
    ax.set_title("End-to-end time (log scale)")
    ax.set_xlabel("Training rows (thousands)")
    ax.set_ylabel("Seconds")

    ax = axes[2]
    ax.plot(rows, v4_tokens, marker="o", lw=2.5, color="#7C3AED", label="TabPFN-4")
    ax.plot(rows, v35_tokens, marker="s", lw=2.0, color="#0F766E", label="TabPFN-3.5")
    hand, lab = ax.get_legend_handles_labels()
    ax.legend(hand, lab, frameon=False)
    ax.set_title("Measured token usage")
    ax.set_xlabel("Training rows (thousands)")
    ax.set_ylabel("Tokens (thousands)")

    fig.suptitle("TabPFN-4 vs TabPFN-3.5 on the same Covertype split", fontsize=16, fontweight="bold")
    fig.savefig(FIGURES / "model_comparison.png", dpi=180)
    plt.close(fig)
    print("wrote", RESULTS / "model_comparison.md")
    print("wrote", FIGURES / "model_comparison.png")


if __name__ == "__main__":
    main()

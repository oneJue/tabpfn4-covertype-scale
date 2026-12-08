#!/usr/bin/env python3
"""Build the result table and scale plots from runs_main.json."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def fmt_int(value: int | None) -> str:
    return "—" if value is None else f"{value:,}"


def fmt_pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    runs = json.loads((RESULTS / "runs_main.json").read_text())
    meta = json.loads((RESULTS / "metadata.json").read_text())
    runs = sorted(runs, key=lambda run: run["train_rows_requested"])
    full_rows = runs[-1]["train_rows_actual"]

    columns = [
        "train_rows",
        "share_of_full_train",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "log_loss",
        "actual_tokens",
        "fit_seconds",
        "predict_seconds",
        "total_seconds",
    ]
    with (RESULTS / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for run in runs:
            writer.writerow(
                [
                    run["train_rows_actual"],
                    f"{run['train_rows_actual'] / full_rows:.4f}",
                    f"{run['metrics']['accuracy']:.6f}",
                    f"{run['metrics']['balanced_accuracy']:.6f}",
                    f"{run['metrics']['macro_f1']:.6f}",
                    f"{run['metrics']['log_loss']:.6f}",
                    fmt_int(run["usage_delta"]),
                    f"{run['fit_seconds']:.2f}",
                    f"{run['predict_seconds']:.2f}",
                    f"{run['total_seconds']:.2f}",
                ]
            )

    lines = [
        "| Training rows | Share of full train | Accuracy | Balanced accuracy | Macro F1 | Log loss | Tokens | Fit (s) | Predict (s) | End-to-end (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        metric = run["metrics"]
        lines.append(
            "| {rows} | {share} | {acc} | {bal} | {f1} | {loss} | {tokens} | {fit:.1f} | {pred:.1f} | {total:.1f} |".format(
                rows=fmt_int(run["train_rows_actual"]),
                share=fmt_pct(run["train_rows_actual"] / full_rows),
                acc=fmt_pct(metric["accuracy"]),
                bal=fmt_pct(metric["balanced_accuracy"]),
                f1=fmt_pct(metric["macro_f1"]),
                loss=f"{metric['log_loss']:.4f}",
                tokens=fmt_int(run["usage_delta"]),
                fit=run["fit_seconds"],
                pred=run["predict_seconds"],
                total=run["total_seconds"],
            )
        )
    (RESULTS / "results_table.md").write_text("\n".join(lines) + "\n")

    rows = np.array([run["train_rows_actual"] for run in runs])
    acc = np.array([run["metrics"]["accuracy"] for run in runs])
    bal = np.array([run["metrics"]["balanced_accuracy"] for run in runs])
    f1 = np.array([run["metrics"]["macro_f1"] for run in runs])
    total = np.array([run["total_seconds"] for run in runs])
    tokens = np.array([run["usage_delta"] or 0 for run in runs])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "figure.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    xs = rows / 1000

    ax = axes[0, 0]
    ax.plot(xs, 100 * acc, marker="o", lw=2.5, color="#4C5FD5", label="Accuracy")
    ax.plot(xs, 100 * bal, marker="s", lw=2.0, color="#12A594", label="Balanced accuracy")
    for x, y in zip(xs, 100 * acc):
        ax.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    ax.set_title("Predictive quality vs. training rows")
    ax.set_xlabel("Training rows (thousands)")
    ax.set_ylabel("Test score (%)")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    ax.plot(xs, 100 * f1, marker="o", lw=2.5, color="#E86FA7")
    for x, y in zip(xs, 100 * f1):
        ax.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    ax.set_title("Macro F1 on the seven classes")
    ax.set_xlabel("Training rows (thousands)")
    ax.set_ylabel("Macro F1 (%)")

    ax = axes[1, 0]
    ax.plot(xs, total, marker="o", lw=2.5, color="#D97706")
    for x, y in zip(xs, total):
        ax.annotate(f"{y:.0f}s", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    ax.set_title("Observed end-to-end time")
    ax.set_xlabel("Training rows (thousands)")
    ax.set_ylabel("Seconds")
    ax.text(
        0.02,
        0.96,
        "Client upload + API fit + prediction",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        color="#555555",
    )

    ax = axes[1, 1]
    ax.plot(xs, tokens / 1000, marker="o", lw=2.5, color="#7C3AED")
    for x, y in zip(xs, tokens / 1000):
        ax.annotate(f"{y:.0f}k", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    ax.set_title("Measured TabPFN token usage")
    ax.set_xlabel("Training rows (thousands)")
    ax.set_ylabel("Tokens (thousands)")

    fig.suptitle(
        "TabPFN-4 on Covertype: what do the extra rows buy?",
        fontsize=17,
        fontweight="bold",
    )
    fig.savefig(FIGURES / "scale_results.png", dpi=180)
    plt.close(fig)

    gain_lines = []
    for previous, current in zip(runs, runs[1:]):
        delta_rows = current["train_rows_actual"] - previous["train_rows_actual"]
        delta_acc = current["metrics"]["accuracy"] - previous["metrics"]["accuracy"]
        gain_lines.append(
            f"- {fmt_int(previous['train_rows_actual'])} → {fmt_int(current['train_rows_actual'])}: "
            f"{100 * delta_acc:+.2f} accuracy points for {fmt_int(delta_rows)} extra rows."
        )
    (RESULTS / "marginal_gains.md").write_text("\n".join(gain_lines) + "\n")
    print("wrote", RESULTS / "summary.csv")
    print("wrote", RESULTS / "results_table.md")
    print("wrote", FIGURES / "scale_results.png")


if __name__ == "__main__":
    main()

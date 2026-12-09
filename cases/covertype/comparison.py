"""Render the frozen Covertype model-comparison evidence bundle.

This is an offline report over publication evidence. It requires the saved
protocol snapshot and legacy run records and is not a fresh-hosted-output
renderer.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .evidence import (
    DEFAULT_RESULTS_DIR,
    load_protocol_evidence,
    require_publication_evidence,
    run_evidence_status,
    test_errors,
)


def load(name: str, results_dir: Path) -> list[dict]:
    runs = json.loads((results_dir / name).read_text())
    if len({run["run_id"] for run in runs}) != len(runs):
        raise ValueError(f"Duplicate run_id values in {name}")
    return sorted(runs, key=lambda run: run["train_rows_requested"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=(
            "Offline publication-evidence directory containing runs and "
            "covertype_protocol.json (default: cases/covertype/results)"
        ),
    )
    args = parser.parse_args()
    results_dir = args.results_dir.expanduser().resolve()
    require_publication_evidence(results_dir)
    figures = results_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    v4 = load("runs_main.json", results_dir)
    v35 = load("runs_baseline35.json", results_dir)
    if any(r["model_path"] != "v4_default" for r in v4) or any(r["model_path"] != "v3.5_default" for r in v35):
        raise ValueError("Unexpected model assignment")
    evidence, _ = load_protocol_evidence(v4 + v35, results_dir)
    by_size_v4 = {run["train_rows_actual"]: run for run in v4}
    by_size_v35 = {run["train_rows_actual"]: run for run in v35}
    shared = sorted(set(by_size_v4) & set(by_size_v35))
    if not shared:
        raise ValueError("No matched training sizes between runs_main.json and runs_baseline35.json")
    for rows in shared:
        a, b = by_size_v4[rows], by_size_v35[rows]
        if int(a["test_rows"]) != int(b["test_rows"]):
            raise ValueError(f"Test row count mismatch at {rows:,} training rows")
        if int(a["train_rows_requested"]) != int(b["train_rows_requested"]):
            raise ValueError(f"Requested row count mismatch at {rows:,} training rows")

    columns = [
        "train_rows",
        "v4_accuracy",
        "v35_accuracy",
        "accuracy_delta_v4_minus_v35",
        "v4_test_errors",
        "v35_test_errors",
        "net_errors_v4_minus_v35",
        "v4_log_loss",
        "v35_log_loss",
        "v4_end_to_end_s",
        "v35_end_to_end_s",
        "v4_tokens",
        "v35_tokens",
        "evidence_status",
    ]
    with (results_dir / "model_comparison.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for rows in shared:
            a, b = by_size_v4[rows], by_size_v35[rows]
            status = run_evidence_status(a, evidence)
            if status != run_evidence_status(b, evidence):
                status = "pair evidence differs"
            writer.writerow(
                [
                    rows,
                    f"{a['metrics']['accuracy']:.6f}",
                    f"{b['metrics']['accuracy']:.6f}",
                    f"{a['metrics']['accuracy'] - b['metrics']['accuracy']:.6f}",
                    test_errors(a),
                    test_errors(b),
                    test_errors(a) - test_errors(b),
                    f"{a['metrics']['log_loss']:.6f}",
                    f"{b['metrics']['log_loss']:.6f}",
                    f"{a['total_seconds']:.2f}",
                    f"{b['total_seconds']:.2f}",
                    a["usage_delta"],
                    b["usage_delta"],
                    status,
                ]
            )

    lines = [
        "| Training rows | TabPFN-4 accuracy | TabPFN-3.5 accuracy | Δ accuracy (v4 − v3.5) | v4 test errors | v3.5 test errors | Net errors (v4 − v3.5) | v4 log loss | v3.5 log loss |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rows in shared:
        a, b = by_size_v4[rows], by_size_v35[rows]
        acc_a, acc_b = a["metrics"]["accuracy"], b["metrics"]["accuracy"]
        err_a, err_b = test_errors(a), test_errors(b)
        lines.append(
            f"| {rows:,} | {100 * acc_a:.2f}% | {100 * acc_b:.2f}% | "
            f"{100 * (acc_a - acc_b):+.2f} pp | {err_a:,} | {err_b:,} | "
            f"{err_a - err_b:+,} | {a['metrics']['log_loss']:.4f} | "
            f"{b['metrics']['log_loss']:.4f} |"
        )
    lines.extend(
        [
            "",
            "**Evidence boundary.** The paired records share the same test-row and training-row "
            "counts, and the published seed reconstructs one identical sample hash per size for "
            "both models. The legacy JSON does not store that hash or per-row predictions, so the "
            "pairing is reconstructed rather than cryptographically proven. Net errors are aggregate "
            "accuracy counts, not a fixed/introduced error decomposition. Log loss is a secondary "
            "diagnostic: the historical probability row sums and warning payloads were not stored.",
        ]
    )
    (results_dir / "model_comparison.md").write_text("\n".join(lines) + "\n")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.105, hspace=0.30, wspace=0.24)
    rows = np.array(shared) / 1000
    v4_acc = np.array([100 * by_size_v4[r]["metrics"]["accuracy"] for r in shared])
    v35_acc = np.array([100 * by_size_v35[r]["metrics"]["accuracy"] for r in shared])
    net_errors = np.array([test_errors(by_size_v4[r]) - test_errors(by_size_v35[r]) for r in shared])
    v4_time = np.array([by_size_v4[r]["total_seconds"] for r in shared])
    v35_time = np.array([by_size_v35[r]["total_seconds"] for r in shared])
    v4_tokens = np.array([by_size_v4[r]["usage_delta"] for r in shared]) / 1000
    v35_tokens = np.array([by_size_v35[r]["usage_delta"] for r in shared]) / 1000

    ax = axes[0, 0]
    ax.plot(rows, v4_acc, marker="o", lw=2.5, color="#4C5FD5", label="TabPFN-4")
    ax.plot(rows, v35_acc, marker="s", lw=2.0, color="#12A594", label="TabPFN-3.5")
    ax.legend(frameon=False)
    ax.set_title("Accuracy at matched training rows")
    ax.set_xlabel("Training rows (thousands)")
    ax.set_ylabel("Accuracy (%)")

    ax = axes[0, 1]
    ax.axhline(0, color="#555555", lw=1)
    ax.bar(rows, net_errors, width=12, color="#E86FA7", alpha=0.9)
    for x, y in zip(rows, net_errors):
        ax.annotate(f"{y:+,}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=9)
    ax.set_title("Aggregate net errors (v4 − v3.5)")
    ax.set_xlabel("Training rows (thousands)")
    ax.set_ylabel("Errors (negative favors v4)")

    ax = axes[1, 0]
    ax.plot(rows, v4_time, marker="o", lw=2.5, color="#D97706", label="TabPFN-4")
    ax.plot(rows, v35_time, marker="s", lw=2.0, color="#E86FA7", label="TabPFN-3.5")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    ax.set_title("End-to-end time (log scale)")
    ax.set_xlabel("Training rows (thousands)")
    ax.set_ylabel("Seconds")

    ax = axes[1, 1]
    ax.plot(rows, v4_tokens, marker="o", lw=2.5, color="#7C3AED", label="TabPFN-4")
    ax.plot(rows, v35_tokens, marker="s", lw=2.0, color="#0F766E", label="TabPFN-3.5")
    ax.legend(frameon=False)
    ax.set_title("Measured token usage")
    ax.set_xlabel("Training rows (thousands)")
    ax.set_ylabel("Tokens (thousands)")

    fig.suptitle(
        "TabPFN-4 vs TabPFN-3.5 on the same Covertype split",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.022,
        "Legacy run records; split/sample hashes reconstructed. Net errors are aggregate, "
        "not a per-sample error decomposition; log loss is diagnostic only.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.savefig(figures / "model_comparison.png", dpi=180)
    plt.close(fig)
    print("wrote", results_dir / "model_comparison.csv")
    print("wrote", results_dir / "model_comparison.md")
    print("wrote", figures / "model_comparison.png")


if __name__ == "__main__":
    main()

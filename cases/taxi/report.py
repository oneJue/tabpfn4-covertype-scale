"""Prediction scoring and published-output verification for the taxi case."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import RUN_IDS, row_ids_sha256


def scores(actual: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """Return the three metrics stored for every run."""
    if np.shape(prediction) != np.shape(actual):
        raise ValueError("Prediction shape differs from target shape")
    error = np.asarray(prediction, dtype=float) - np.asarray(actual, dtype=float)
    if error.ndim != 1 or not np.isfinite(error).all():
        raise ValueError("Invalid predictions")
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.abs(error).mean()),
        "gt5_rate": float((np.abs(error) > 5).mean()),
    }


def verify_output(output: Path) -> None:
    """Check cohort fingerprints, checkpoint accounting, and stored metrics."""
    summary = json.loads((output / "summary.json").read_text())
    predictions = pd.read_csv(
        output / "predictions.csv.gz", float_precision="round_trip"
    )
    if (
        len(predictions) != summary["test_rows"]
        or not predictions.row_id.is_unique
        or row_ids_sha256(predictions.row_id) != summary["test_row_ids_sha256"]
        or not (predictions.groupby("day").size() == 4000).all()
        or predictions.day.nunique() != 7
    ):
        raise ValueError("Test row identity / daily sample mismatch")

    run_ids = [run["id"] for run in summary["runs"]]
    if (
        not run_ids
        or len(set(run_ids)) != len(run_ids)
        or set(run_ids) != set(RUN_IDS).intersection(predictions.columns)
    ):
        raise ValueError("Record and prediction columns disagree")

    for run in summary["runs"]:
        if (
            run["test_row_ids_sha256"] != summary["test_row_ids_sha256"]
            or run["train_row_ids_sha256"]
            != summary["train_row_ids_sha256"][run["id"]]
        ):
            raise ValueError("Run fingerprint does not match cohort")
        if (
            run.get("usage_after") is not None
            and run["tokens"] != run["usage_after"] - run["usage_before"]
        ):
            raise ValueError("Token counter mismatch")
        for name, value in scores(predictions.actual_min, predictions[run["id"]]).items():
            if not np.isclose(value, run[name], rtol=0, atol=1e-10):
                raise ValueError(f"{run['id']} {name} mismatch")

    print(
        "Verified",
        len(summary["runs"]),
        "runs on",
        len(predictions),
        "identical test trips",
        flush=True,
    )

#!/usr/bin/env python3
"""TabPFN-4 scale experiment on the UCI Covertype dataset.

The split is created once and every training-size condition is scored on the
same held-out test rows. Results are written after each fit so an interrupted
run can be resumed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import fetch_covtype
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA_DIR = ROOT / ".data"
SEED = 42
TEST_FRACTION = 0.20


def load_local_env() -> None:
    """Load .env.local without overriding variables already in the shell."""
    env_path = ROOT.parent.parent / ".env.local"
    if not env_path.exists():
        raise SystemExit(
            "Missing .env.local. Set TABPFN_TOKEN or create .env.local in the task root."
        )
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def api_usage_tokens() -> int | None:
    from tabpfn_client import get_api_usage

    message = get_api_usage()
    match = re.search(r"used\s+(\d+)\s+of", message)
    return int(match.group(1)) if match else None


def load_covertype() -> tuple[np.ndarray, np.ndarray]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    bundle = fetch_covtype(data_home=str(DATA_DIR), download_if_missing=True)
    return bundle.data.astype(np.float32), bundle.target.astype(np.int8)


def make_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = load_covertype()
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=TEST_FRACTION,
        random_state=SEED,
        stratify=y,
    )
    return X, y, train_idx, test_idx, indices


def sample_train_indices(
    train_idx: np.ndarray,
    y: np.ndarray,
    requested_rows: int,
    seed: int,
) -> np.ndarray:
    if requested_rows >= len(train_idx):
        return np.sort(train_idx)
    if requested_rows <= 0:
        raise ValueError("Training size must be positive")
    sampled, _ = train_test_split(
        train_idx,
        train_size=requested_rows,
        random_state=seed,
        stratify=y[train_idx],
    )
    return np.sort(sampled)


def load_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text())


def write_results(path: Path, runs: list[dict]) -> None:
    path.write_text(json.dumps(runs, indent=2, ensure_ascii=False) + "\n")


def run_one(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    requested_rows: int,
    model_path: str,
    api_model_version: str,
    n_estimators: int,
    full_train_rows: int,
) -> dict:
    from tabpfn_client import TabPFNClassifier, estimate_cost

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    estimate = estimate_cost(
        X_train,
        X_test,
        model_version=api_model_version,
        n_estimators=n_estimators,
    ).estimated_cost
    usage_before = api_usage_tokens()

    model = TabPFNClassifier(
        model_path=model_path,
        n_estimators=n_estimators,
        random_state=SEED,
    )
    t0 = time.perf_counter()
    model.fit(X_train, y_train, description="Covertype scale comparison")
    fit_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    proba = model.predict_proba(X_test)
    predict_seconds = time.perf_counter() - t1
    total_seconds = time.perf_counter() - t0

    classes = np.asarray(model.classes_)
    pred = classes[np.argmax(proba, axis=1)]
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro")),
        "log_loss": float(log_loss(y_test, proba, labels=classes)),
    }
    usage_after = api_usage_tokens()
    usage_delta = (
        usage_after - usage_before
        if usage_after is not None and usage_before is not None
        else None
    )

    record = {
        "run_id": f"{model_path}-{requested_rows}-{n_estimators}est-seed{SEED}",
        "model_path": model_path,
        "api_model_version": api_model_version,
        "n_estimators": n_estimators,
        "train_rows_requested": requested_rows,
        "train_rows_actual": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_fraction_of_full_train": float(len(train_idx) / full_train_rows),
        "estimate_tokens": int(estimate),
        "usage_before": usage_before,
        "usage_after": usage_after,
        "usage_delta": usage_delta,
        "fit_seconds": float(fit_seconds),
        "predict_seconds": float(predict_seconds),
        "total_seconds": float(total_seconds),
        "metrics": metrics,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    print(json.dumps(record, indent=2), flush=True)
    return record


def hardware_record() -> dict:
    import tabpfn_client

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "tabpfn_client": getattr(tabpfn_client, "__version__", None),
        "hardware_note": "Remote TabPFN-4 hosted API; local machine only prepares data and scores predictions.",
    }


def parse_sizes(values: list[str]) -> list[int]:
    sizes = [len(make_split()[2]) if value == "full" else int(value) for value in values]
    if any(value <= 0 for value in sizes):
        raise argparse.ArgumentTypeError("Sizes must be positive")
    return sizes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=["100000", "250000", "full"],
        help="Training row counts; use 'full' for all 464,809 training rows.",
    )
    parser.add_argument("--model-path", default="v4_default")
    parser.add_argument("--api-model-version", default="v4")
    parser.add_argument("--n-estimators", type=int, default=4)
    parser.add_argument("--tag", default="main")
    parser.add_argument("--force", action="store_true", help="Re-run existing conditions")
    args = parser.parse_args()

    load_local_env()
    RESULTS.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS / f"runs_{args.tag}.json"
    runs = load_results(result_path)
    by_key = {run["run_id"]: run for run in runs}

    X, y, train_idx, test_idx, _ = make_split()
    sizes = parse_sizes(args.sizes)
    meta_path = RESULTS / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update(
        {
            "dataset": "UCI Covertype",
            "dataset_rows": int(len(y)),
            "features": int(X.shape[1]),
            "classes": np.unique(y).astype(int).tolist(),
            "test_fraction": TEST_FRACTION,
            "seed": SEED,
            "full_train_rows": int(len(train_idx)),
            "test_rows": int(len(test_idx)),
            "hardware": hardware_record(),
        }
    )
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    for requested_rows in sizes:
        run_idx = sample_train_indices(train_idx, y, requested_rows, SEED)
        run_id = f"{args.model_path}-{requested_rows}-{args.n_estimators}est-seed{SEED}"
        if run_id in by_key and not args.force:
            print(f"skip existing {run_id}", flush=True)
            continue
        record = run_one(
            X,
            y,
            run_idx,
            test_idx,
            requested_rows,
            args.model_path,
            args.api_model_version,
            args.n_estimators,
            len(train_idx),
        )
        by_key[record["run_id"]] = record
        ordered = sorted(by_key.values(), key=lambda item: item["train_rows_requested"])
        write_results(result_path, ordered)


if __name__ == "__main__":
    main()

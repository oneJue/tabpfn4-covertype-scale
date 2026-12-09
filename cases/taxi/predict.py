"""Hosted prediction, checkpoint reuse, and run accounting for the taxi case."""

from __future__ import annotations

import importlib.metadata as metadata
import json
import os
import platform
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .data import (
    CATEGORICAL_FEATURE_INDICES,
    FEATURES,
    N_ESTIMATORS,
    RUN_IDS,
    SEED,
    SOURCE_SHA256,
    TaxiData,
)
from .report import scores, verify_output


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def model_family(run_id: str) -> str:
    if run_id == "route_mean":
        return "route_mean"
    return "v3.5" if run_id.startswith("v35") else "v4"


def account_usage() -> tuple[int, int | None]:
    from tabpfn_client import get_api_usage

    match = re.search(
        r"used (\d+) of the allowed limit of (\d+|Unlimited)", get_api_usage()
    )
    if not match:
        raise RuntimeError("Unrecognized quota counter; stop before another call")
    return int(match[1]), None if match[2] == "Unlimited" else int(match[2])


def estimate_tokens(train_rows: int, model_version: str, test_rows: int) -> int:
    from tabpfn_client import estimate_cost

    def shape(rows: int) -> SimpleNamespace:
        return SimpleNamespace(shape=(rows, len(FEATURES)))

    return int(
        estimate_cost(
            shape(train_rows),
            shape(test_rows),
            model_version=model_version,
            n_estimators=N_ESTIMATORS,
        ).estimated_cost
    )


def save_checkpoint(path: Path, prediction: np.ndarray, record: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, pred=prediction, record=json.dumps(record))
    tmp.replace(path)


def _load_checkpoint(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as blob:
        return blob["pred"], json.loads(blob["record"].item())


def _run_protocol(run_id: str, data: TaxiData, client_version: str) -> dict:
    version = model_family(run_id)
    sampling = (
        "recent"
        if run_id == "v4_recent100k"
        else ("full" if run_id in ("v4_full", "route_mean") else "random")
    )
    return {
        "id": run_id,
        "model": version,
        "sampling": sampling,
        "train_rows": len(data.row_ids[run_id]),
        "train_row_ids_sha256": data.manifest["train_row_ids_sha256"][run_id],
        "test_row_ids_sha256": data.manifest["test_row_ids_sha256"],
        "raw_sha256": SOURCE_SHA256,
        "features": FEATURES,
        "categorical_feature_indices": CATEGORICAL_FEATURE_INDICES,
        "n_estimators": N_ESTIMATORS if version != "route_mean" else None,
        "random_state": SEED,
        "client": client_version,
    }


def _hardware(client_version: str) -> dict:
    return {
        "local": platform.platform(),
        "remote": "Prior Labs hosted API; accelerator type/count not exposed",
        "python": platform.python_version(),
        "client": client_version,
        "packages": {
            package: metadata.version(package)
            for package in ["numpy", "pandas", "pyarrow"]
        },
    }


def _predict_hosted(
    run_id: str,
    version: str,
    data: TaxiData,
    test_features: np.ndarray,
    protocol: dict,
    marker: Path,
) -> tuple[np.ndarray, dict]:
    from tabpfn_client import TabPFNRegressor

    if not os.environ.get("TABPFN_TOKEN"):
        raise SystemExit("Set TABPFN_TOKEN in the environment")
    cost = estimate_tokens(len(data.row_ids[run_id]), version, len(data.test))
    before, limit = account_usage()
    if limit is not None and before + cost > limit:
        raise SystemExit(f"{run_id}: estimated cost {cost} exceeds remaining quota")

    train_ids = data.row_ids[run_id]
    x_train = data.train.loc[train_ids, FEATURES].to_numpy(dtype=np.float32)
    y_train = data.train.loc[train_ids, "actual_min"].to_numpy(dtype=np.float32)
    model = TabPFNRegressor(
        model_path=version + "_default",
        n_estimators=N_ESTIMATORS,
        random_state=SEED,
        categorical_features_indices=CATEGORICAL_FEATURE_INDICES,
    )
    with marker.open("x") as f:
        json.dump({"quote": cost, "before": before}, f)

    print(
        f"{run_id}: fit {len(x_train):,} rows, predict {len(test_features):,}; "
        f"estimated {cost:,} tokens",
        flush=True,
    )
    started = time.perf_counter()
    model.fit(x_train, y_train)
    fit_finished = time.perf_counter()
    prediction = np.asarray(model.predict(test_features), dtype=float).reshape(-1)
    finished = time.perf_counter()
    if prediction.shape != (len(data.test),):
        raise ValueError("Incomplete predict response")

    record = dict(
        **protocol,
        model_path=version + "_default",
        seconds=finished - started,
        fit_seconds=fit_finished - started,
        predict_seconds=finished - fit_finished,
        estimate_tokens=cost,
        usage_before=before,
        usage_after=None,
        tokens=None,
        finished_at_utc=datetime.now(UTC).isoformat(),
    )
    return prediction, record


def run(data: TaxiData, output: Path, cache: Path, requested_ids: list[str]) -> None:
    """Run or resume all checkpoints and publish predictions plus summary."""
    from tabpfn_client import __version__ as client_version

    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    summary = {
        **data.manifest,
        "hardware": _hardware(client_version),
        "runs": [],
    }
    frame = data.test[
        ["day", "actual_min", "pickup_zone", "dropoff_zone", "train_route_count"]
    ].copy()
    test_features = data.test[FEATURES].to_numpy(dtype=np.float32)

    for run_id in RUN_IDS:
        version = model_family(run_id)
        protocol = _run_protocol(run_id, data, client_version)
        checkpoint = cache / (run_id + ".npz")
        marker = cache / (run_id + ".pending")

        if checkpoint.exists():
            prediction, record = _load_checkpoint(checkpoint)
            if any(record.get(key) != value for key, value in protocol.items()):
                raise ValueError(f"Stale checkpoint: {checkpoint}")
        else:
            if run_id not in requested_ids:
                continue
            if marker.exists():
                raise SystemExit(
                    f"{run_id}: ambiguous previous request. Check account use and "
                    f"cache before deliberately removing {marker}."
                )
            if version == "route_mean":
                prediction = data.test.route_mean.to_numpy()
                record = dict(
                    **protocol,
                    seconds=None,
                    tokens=0,
                    fit_seconds=None,
                    predict_seconds=None,
                    estimate_tokens=0,
                )
            else:
                prediction, record = _predict_hosted(
                    run_id,
                    version,
                    data,
                    test_features,
                    protocol,
                    marker,
                )
            record.update(scores(data.test.actual_min, prediction))

            # Persist before accounting so a paid response is never repeated
            # merely because reading the post-call counter failed.
            save_checkpoint(checkpoint, prediction, record)
            if version != "route_mean":
                after, _ = account_usage()
                record.update(usage_after=after, tokens=after - record["usage_before"])
                save_checkpoint(checkpoint, prediction, record)
                marker.unlink()
            print(
                run_id,
                {
                    "rmse": record["rmse"],
                    "mae": record["mae"],
                    "gt5_rate": record["gt5_rate"],
                    "seconds": record["seconds"],
                    "estimated_tokens": record["estimate_tokens"],
                    "metered_tokens": record["tokens"],
                },
                flush=True,
            )

        summary["runs"].append(record)
        frame[run_id] = prediction
        tmp = output / "predictions.tmp"
        frame.to_csv(tmp, compression={"method": "gzip", "mtime": 0})
        tmp.replace(output / "predictions.csv.gz")
        write_json(output / "summary.json", summary)

    verify_output(output)

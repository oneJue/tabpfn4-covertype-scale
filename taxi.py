"""At-pickup travel-time regression on the January 2024 TLC Yellow Taxi file."""

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet"
)
SHA = "c4d59da7bbc8abaeeeb1727947ee93d9891a71acb42854bd80db1571b2030510"
FEATURES = [
    "pickup_zone",
    "dropoff_zone",
    "pickup_time_sin",
    "pickup_time_cos",
    "pickup_weekday",
]
CATEGORICAL = [0, 1, 4]
SEED = 42
ESTIMATORS = 2
IDS = ["route_mean", "v4_100k", "v4_1m", "v4_full", "v35_1m", "v4_recent100k"]
OUT = ROOT / "results/taxi"
DEFAULT_DATA = ROOT / ".data/yellow_tripdata_2024-01.parquet"


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def idx_hash(x):
    return hashlib.sha256(np.asarray(x, dtype="<i8").tobytes()).hexdigest()


def dataset(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        urlretrieve(SOURCE, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA:
            raise ValueError("Downloaded TLC file checksum mismatch")
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected TLC file; use the pinned January 2024 release")
    d = pd.read_parquet(
        path,
        columns=[
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "PULocationID",
            "DOLocationID",
        ],
    )
    d.columns = ["pickup", "dropoff", "pickup_zone", "dropoff_zone"]
    d.index = pd.RangeIndex(len(d), name="row_id")
    d["actual_min"] = (d.dropoff - d.pickup).dt.total_seconds() / 60
    valid = (
        d.actual_min.between(1, 120)
        & d.pickup_zone.between(1, 263)
        & d.dropoff_zone.between(1, 263)
    )
    hist = valid & d.pickup.between("2024-01-01", "2024-01-25", inclusive="left")
    future = valid & d.pickup.between("2024-01-25", "2024-02-01", inclusive="left")
    tr = d[hist & (d.dropoff < "2024-01-25")].copy()
    pool = d[future].copy()
    pool["day"] = pool.pickup.dt.strftime("%Y-%m-%d")
    rng = np.random.default_rng(SEED)
    test_ids = np.sort(
        np.concatenate(
            [
                rng.choice(g.index.to_numpy(), 4000, replace=False)
                for _, g in pool.groupby("day", sort=True)
            ]
        )
    )
    te = pool.loc[test_ids].copy()
    perm = np.random.default_rng(SEED).permutation(tr.index.to_numpy())
    full = tr.index.to_numpy()
    recent = np.sort(tr.sort_values("pickup", kind="stable").index[-100000:])
    idx = {
        "route_mean": full,
        "v4_100k": np.sort(perm[:100000]),
        "v4_1m": np.sort(perm[:1000000]),
        "v4_full": full,
        "v35_1m": np.sort(perm[:1000000]),
        "v4_recent100k": recent,
    }
    for f in (tr, te):
        minute = f.pickup.dt.hour * 60 + f.pickup.dt.minute
        angle = 2 * np.pi * minute / 1440
        f["pickup_time_sin"] = np.sin(angle)
        f["pickup_time_cos"] = np.cos(angle)
        f["pickup_weekday"] = f.pickup.dt.dayofweek
    route = tr.groupby(["pickup_zone", "dropoff_zone"]).actual_min.agg(["size", "mean"])
    ref = route.reindex(pd.MultiIndex.from_frame(te[["pickup_zone", "dropoff_zone"]]))
    te["train_route_count"] = ref["size"].fillna(0).to_numpy(dtype=int)
    te["route_mean"] = ref["mean"].fillna(tr.actual_min.mean()).to_numpy()
    p = {
        "source": SOURCE,
        "raw_sha256": SHA,
        "raw_rows": len(d),
        "valid_duration_and_zones": int(valid.sum()),
        "history_pickups_before_completion_filter": int(hist.sum()),
        "history_unfinished_at_cutoff": int(hist.sum() - len(tr)),
        "train_rows": len(tr),
        "test_eligible_by_day": {
            str(k): int(v) for k, v in pool.day.value_counts().sort_index().items()
        },
        "test_start": "2024-01-25",
        "test_end": "2024-01-31",
        "test_rows": len(te),
        "test_rows_per_day": 4000,
        "features": FEATURES,
        "categorical_feature_indices": CATEGORICAL,
        "random_state": SEED,
        "n_estimators": ESTIMATORS,
        "test_row_ids_sha256": idx_hash(te.index),
        "train_row_ids_sha256": {k: idx_hash(v) for k, v in idx.items()},
        "train_rows_by_run": {k: len(v) for k, v in idx.items()},
        "hash_encoding": "zero-based original Parquet row positions; ordered little-endian int64",
        "target": "elapsed minutes; evaluated only on recorded 1–120 minute trips with IDs 1–263",
        "baseline": "mean elapsed time on full pre-cutoff history by directed zone pair; global training mean for unseen routes",
    }
    if (
        len(tr) != 2205325
        or len(te) != 28000
        or len(set(te.index) & set(full))
        or tr.dropoff.max() >= te.pickup.min()
    ):
        raise ValueError("Unexpected chronological coverage")
    return tr, te, idx, p


def model_for(key):
    return (
        "route_mean"
        if key == "route_mean"
        else ("v3.5" if key.startswith("v35") else "v4")
    )


def account():
    from tabpfn_client import get_api_usage

    m = re.search(
        r"used (\d+) of the allowed limit of (\d+|Unlimited)", get_api_usage()
    )
    if not m:
        raise RuntimeError("Unrecognized quota counter; stop before another call")
    return int(m[1]), None if m[2] == "Unlimited" else int(m[2])


def quote(n, ver, ntest):
    from types import SimpleNamespace

    from tabpfn_client import estimate_cost

    shape = lambda n: SimpleNamespace(shape=(n, len(FEATURES)))
    return int(
        estimate_cost(
            shape(n), shape(ntest), model_version=ver, n_estimators=ESTIMATORS
        ).estimated_cost
    )


def scores(y, pred):
    if np.shape(pred) != np.shape(y):
        raise ValueError("Prediction shape differs from target shape")
    err = np.asarray(pred, dtype=float) - np.asarray(y, dtype=float)
    if err.ndim != 1 or not np.isfinite(err).all():
        raise ValueError("Invalid predictions")
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.abs(err).mean()),
        "gt5_rate": float((np.abs(err) > 5).mean()),
    }


def verify(out):
    s = json.loads((out / "summary.json").read_text())
    df = pd.read_csv(out / "predictions.csv.gz", float_precision="round_trip")
    if (
        len(df) != s["test_rows"]
        or not df.row_id.is_unique
        or idx_hash(df.row_id) != s["test_row_ids_sha256"]
        or not (df.groupby("day").size() == 4000).all()
        or df.day.nunique() != 7
    ):
        raise ValueError("Test row identity / daily sample mismatch")
    run_ids = [r["id"] for r in s["runs"]]
    if (
        not run_ids
        or len(set(run_ids)) != len(run_ids)
        or set(run_ids) != set(IDS).intersection(df.columns)
    ):
        raise ValueError("Record and prediction columns disagree")
    for r in s["runs"]:
        if (
            r["test_row_ids_sha256"] != s["test_row_ids_sha256"]
            or r["train_row_ids_sha256"] != s["train_row_ids_sha256"][r["id"]]
        ):
            raise ValueError("Run fingerprint does not match cohort")
        if (
            r.get("usage_after") is not None
            and r["tokens"] != r["usage_after"] - r["usage_before"]
        ):
            raise ValueError("Token counter mismatch")
        for k, v in scores(df.actual_min, df[r["id"]]).items():
            if not np.isclose(v, r[k], rtol=0, atol=1e-10):
                raise ValueError(f"{r['id']} {k} mismatch")
    print(
        "Verified",
        len(s["runs"]),
        "runs on",
        len(df),
        "identical test trips",
        flush=True,
    )


def save_checkpoint(blob, pred, record):
    tmp = blob.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, pred=pred, record=json.dumps(record))
    tmp.replace(blob)


def run(args, tr, te, idx, p):
    from tabpfn_client import TabPFNRegressor
    from tabpfn_client import __version__ as client_version

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    s = {
        **p,
        "hardware": {
            "local": platform.platform(),
            "remote": "Prior Labs hosted API; accelerator type/count not exposed",
            "python": platform.python_version(),
            "client": client_version,
            "packages": {k: md.version(k) for k in ["numpy", "pandas", "pyarrow"]},
        },
        "runs": [],
    }
    df = te[
        ["day", "actual_min", "pickup_zone", "dropoff_zone", "train_route_count"]
    ].copy()
    xt = te[FEATURES].to_numpy(dtype=np.float32)
    for key in IDS:
        ver = model_for(key)
        ids = idx[key]
        blob = args.cache / (key + ".npz")
        marker = args.cache / (key + ".pending")
        proto = {
            "id": key,
            "model": ver,
            "sampling": "recent"
            if key == "v4_recent100k"
            else ("full" if key in ("v4_full", "route_mean") else "random"),
            "train_rows": len(ids),
            "train_row_ids_sha256": p["train_row_ids_sha256"][key],
            "test_row_ids_sha256": p["test_row_ids_sha256"],
            "raw_sha256": SHA,
            "features": FEATURES,
            "categorical_feature_indices": CATEGORICAL,
            "n_estimators": ESTIMATORS if ver != "route_mean" else None,
            "random_state": SEED,
            "client": client_version,
        }
        if blob.exists():
            with np.load(blob, allow_pickle=False) as b:
                pred = b["pred"]
                r = json.loads(b["record"].item())
            if any(r.get(k) != v for k, v in proto.items()):
                raise ValueError(f"Stale checkpoint: {blob}")
        else:
            if key not in args.ids:
                continue
            if marker.exists():
                raise SystemExit(
                    f"{key}: ambiguous previous request. Check account use and cache before deliberately removing {marker}."
                )
            if ver == "route_mean":
                pred = te.route_mean.to_numpy()
                r = dict(
                    **proto,
                    seconds=None,
                    tokens=0,
                    fit_seconds=None,
                    predict_seconds=None,
                    estimate_tokens=0,
                )
            else:
                if not os.environ.get("TABPFN_TOKEN"):
                    raise SystemExit("Set TABPFN_TOKEN in the environment")
                cost = quote(len(ids), ver, len(te))
                before, limit = account()
                if limit is not None and before + cost > limit:
                    raise SystemExit(
                        f"{key}: estimated cost {cost} exceeds remaining quota"
                    )
                x = tr.loc[ids, FEATURES].to_numpy(dtype=np.float32)
                y = tr.loc[ids, "actual_min"].to_numpy(dtype=np.float32)
                model = TabPFNRegressor(
                    model_path=ver + "_default",
                    n_estimators=ESTIMATORS,
                    random_state=SEED,
                    categorical_features_indices=CATEGORICAL,
                )
                with marker.open("x") as f:
                    json.dump({"quote": cost, "before": before}, f)
                print(
                    f"{key}: fit {len(x):,} rows, predict {len(xt):,}; quote {cost:,}",
                    flush=True,
                )
                t = time.perf_counter()
                model.fit(x, y)
                mid = time.perf_counter()
                pred = np.asarray(model.predict(xt), dtype=float).reshape(-1)
                end = time.perf_counter()
                if pred.shape != (len(te),):
                    raise ValueError("Incomplete predict response")
                r = dict(
                    **proto,
                    model_path=ver + "_default",
                    seconds=end - t,
                    fit_seconds=mid - t,
                    predict_seconds=end - mid,
                    estimate_tokens=cost,
                    usage_before=before,
                    usage_after=None,
                    tokens=None,
                    finished_at_utc=datetime.now(UTC).isoformat(),
                )
            r.update(scores(te.actual_min, pred))

            save_checkpoint(
                blob, pred, r
            )  # Persist before accounting or another paid call.
            if ver != "route_mean":
                after, _ = account()
                r.update(usage_after=after, tokens=after - before)
                save_checkpoint(blob, pred, r)
                marker.unlink()
            print(
                key,
                {k: r[k] for k in ["rmse", "mae", "gt5_rate", "seconds", "tokens"]},
                flush=True,
            )
        s["runs"].append(r)
        df[key] = pred
        tmp = out / "predictions.tmp"
        df.to_csv(tmp, compression={"method": "gzip", "mtime": 0})
        tmp.replace(out / "predictions.csv.gz")
        write_json(out / "summary.json", s)
    verify(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["prepare", "quote", "run", "report"])
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--cache", type=Path, default=ROOT / ".data/taxi-checkpoints")
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--ids", nargs="+", choices=IDS, default=IDS)
    args = ap.parse_args()
    if args.command == "report":
        return verify(args.output)
    tr, te, idx, p = dataset(args.data)
    if args.command == "prepare":
        print(json.dumps(p, indent=2))
    elif args.command == "quote":
        quotes = {
            k: quote(len(idx[k]), model_for(k), len(te))
            for k in args.ids
            if k != "route_mean"
        }
        print(
            json.dumps(
                {"estimated_tokens": quotes, "total": sum(quotes.values())}, indent=2
            )
        )
    else:
        run(args, tr, te, idx, p)


if __name__ == "__main__":
    main()

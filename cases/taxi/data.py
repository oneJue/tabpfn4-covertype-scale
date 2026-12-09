"""Fixed data preparation for the NYC yellow-taxi ETA case.

The source file and row identities are pinned. This module only constructs the
chronological train/test cohorts, their deterministic samples, and the protocol
manifest used by the hosted prediction and verification stages.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet"
)
SOURCE_SHA256 = (
    "c4d59da7bbc8abaeeeb1727947ee93d9891a71acb42854bd80db1571b2030510"
)
FEATURES = [
    "pickup_zone",
    "dropoff_zone",
    "pickup_time_sin",
    "pickup_time_cos",
    "pickup_weekday",
]
CATEGORICAL_FEATURE_INDICES = [0, 1, 4]
SEED = 42
N_ESTIMATORS = 2
RUN_IDS = ["route_mean", "v4_100k", "v4_1m", "v4_full", "v35_1m", "v4_recent100k"]

DEFAULT_DATA = REPO_ROOT / ".data" / "yellow_tripdata_2024-01.parquet"
DEFAULT_RESULTS = REPO_ROOT / "cases" / "taxi" / "results"

TEST_START = "2024-01-25"
TEST_END = "2024-01-31"
TEST_ROWS_PER_DAY = 4000


@dataclass(frozen=True)
class TaxiData:
    """Prepared cohorts plus the manifest that pins their identities."""

    train: pd.DataFrame
    test: pd.DataFrame
    row_ids: dict[str, np.ndarray]
    manifest: dict


def row_ids_sha256(ids: np.ndarray) -> str:
    """Hash ordered, zero-based source row positions as little-endian int64."""
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_source(path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        urlretrieve(SOURCE, tmp)
        if _sha256(tmp) != SOURCE_SHA256:
            raise ValueError("Downloaded TLC file checksum mismatch")
        tmp.replace(path)
    if _sha256(path) != SOURCE_SHA256:
        raise ValueError("Unexpected TLC file; use the pinned January 2024 release")


def _read_trips(path: Path) -> pd.DataFrame:
    trips = pd.read_parquet(
        path,
        columns=[
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "PULocationID",
            "DOLocationID",
        ],
    )
    trips.columns = ["pickup", "dropoff", "pickup_zone", "dropoff_zone"]
    trips.index = pd.RangeIndex(len(trips), name="row_id")
    trips["actual_min"] = (trips.dropoff - trips.pickup).dt.total_seconds() / 60
    return trips


def _add_clock_features(frame: pd.DataFrame) -> None:
    minute = frame.pickup.dt.hour * 60 + frame.pickup.dt.minute
    angle = 2 * np.pi * minute / 1440
    frame["pickup_time_sin"] = np.sin(angle)
    frame["pickup_time_cos"] = np.cos(angle)
    frame["pickup_weekday"] = frame.pickup.dt.dayofweek


def prepare_dataset(path: Path = DEFAULT_DATA) -> TaxiData:
    """Load the pinned file and reproduce the fixed taxi cohorts."""

    _ensure_source(path)
    trips = _read_trips(path)
    valid = (
        trips.actual_min.between(1, 120)
        & trips.pickup_zone.between(1, 263)
        & trips.dropoff_zone.between(1, 263)
    )
    history = valid & trips.pickup.between(
        "2024-01-01", "2024-01-25", inclusive="left"
    )
    future = valid & trips.pickup.between(
        "2024-01-25", "2024-02-01", inclusive="left"
    )

    # A trip can only train if it had ended by the cutoff. Test pickups are
    # selected before their labels are used, then evaluated after completion.
    train = trips[history & (trips.dropoff < "2024-01-25")].copy()
    pool = trips[future].copy()
    pool["day"] = pool.pickup.dt.strftime("%Y-%m-%d")

    rng = np.random.default_rng(SEED)
    test_ids = np.sort(
        np.concatenate(
            [
                rng.choice(group.index.to_numpy(), TEST_ROWS_PER_DAY, replace=False)
                for _, group in pool.groupby("day", sort=True)
            ]
        )
    )
    test = pool.loc[test_ids].copy()

    permutation = np.random.default_rng(SEED).permutation(train.index.to_numpy())
    full = train.index.to_numpy()
    recent = np.sort(train.sort_values("pickup", kind="stable").index[-100_000:])
    row_ids = {
        "route_mean": full,
        "v4_100k": np.sort(permutation[:100_000]),
        "v4_1m": np.sort(permutation[:1_000_000]),
        "v4_full": full,
        "v35_1m": np.sort(permutation[:1_000_000]),
        "v4_recent100k": recent,
    }

    for frame in (train, test):
        _add_clock_features(frame)

    # Full-history route exposure is a diagnostic and the route-mean baseline,
    # never a feature supplied to the models trained on sampled prefixes.
    route = train.groupby(["pickup_zone", "dropoff_zone"]).actual_min.agg(
        ["size", "mean"]
    )
    reference = route.reindex(
        pd.MultiIndex.from_frame(test[["pickup_zone", "dropoff_zone"]])
    )
    test["train_route_count"] = reference["size"].fillna(0).to_numpy(dtype=int)
    test["route_mean"] = reference["mean"].fillna(train.actual_min.mean()).to_numpy()

    manifest = {
        "source": SOURCE,
        "raw_sha256": SOURCE_SHA256,
        "raw_rows": len(trips),
        "valid_duration_and_zones": int(valid.sum()),
        "history_pickups_before_completion_filter": int(history.sum()),
        "history_unfinished_at_cutoff": int(history.sum() - len(train)),
        "train_rows": len(train),
        "test_eligible_by_day": {
            str(day): int(count)
            for day, count in pool.day.value_counts().sort_index().items()
        },
        "test_start": TEST_START,
        "test_end": TEST_END,
        "test_rows": len(test),
        "test_rows_per_day": TEST_ROWS_PER_DAY,
        "features": FEATURES,
        "categorical_feature_indices": CATEGORICAL_FEATURE_INDICES,
        "random_state": SEED,
        "n_estimators": N_ESTIMATORS,
        "test_row_ids_sha256": row_ids_sha256(test.index),
        "train_row_ids_sha256": {
            key: row_ids_sha256(ids) for key, ids in row_ids.items()
        },
        "train_rows_by_run": {key: len(ids) for key, ids in row_ids.items()},
        "hash_encoding": (
            "zero-based original Parquet row positions; ordered little-endian int64"
        ),
        "target": (
            "elapsed minutes; evaluated only on recorded 1–120 minute trips "
            "with IDs 1–263"
        ),
        "baseline": (
            "mean elapsed time on full pre-cutoff history by directed zone pair; "
            "global training mean for unseen routes"
        ),
    }

    if (
        len(train) != 2_205_325
        or len(test) != 28_000
        or len(set(test.index) & set(full))
        or train.dropoff.max() >= test.pickup.min()
    ):
        raise ValueError("Unexpected chronological coverage")

    return TaxiData(train=train, test=test, row_ids=row_ids, manifest=manifest)

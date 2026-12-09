"""Read the measured runs used in the film and overview; full reports belong to each case."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

CASES = Path(__file__).resolve().parents[1] / "cases"
TAXI_RESULTS = CASES / "taxi" / "results"
COVER_RESULTS = CASES / "covertype" / "results"


@dataclass(frozen=True)
class TaxiPoint:
    train_rows: int
    rmse: float
    seconds: float
    tokens: int


@dataclass(frozen=True)
class CoverPoint:
    train_rows: int
    accuracy: float
    test_rows: int


@dataclass(frozen=True)
class MediaResults:
    test_trips: int
    taxi_v4: tuple[TaxiPoint, ...]
    taxi_v35_at_1m: TaxiPoint
    covertype_v4: tuple[CoverPoint, ...]


def _positive_int(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(
            f"Expected a positive integer in the run record, got {value!r}"
        )
    return value


def load_media_results() -> MediaResults:
    taxi = json.loads((TAXI_RESULTS / "summary.json").read_text())
    runs = {record["id"]: record for record in taxi["runs"]}
    if len(runs) != len(taxi["runs"]):
        raise ValueError("Duplicate taxi run ID")

    def taxi_point(run_id: str, model: str, sampling: str) -> TaxiPoint:
        r = runs[run_id]
        if (r["model"], r["sampling"]) != (model, sampling):
            raise ValueError(f"{run_id}: wrong model or sampling rule")
        if (
            not r["test_row_ids_sha256"]
            or r["test_row_ids_sha256"] != taxi["test_row_ids_sha256"]
        ):
            raise ValueError(f"{run_id}: taxi test cohort differs")
        if (
            not r["train_row_ids_sha256"]
            or r["train_row_ids_sha256"] != taxi["train_row_ids_sha256"][run_id]
        ):
            raise ValueError(f"{run_id}: taxi training cohort differs")
        if not (
            math.isfinite(r["rmse"])
            and r["rmse"] >= 0
            and math.isfinite(r["seconds"])
            and r["seconds"] > 0
        ):
            raise ValueError(f"{run_id}: invalid measured error or timing")
        # The film compares measured charges. Never substitute a pre-run estimate.
        return TaxiPoint(
            _positive_int(r["train_rows"]),
            r["rmse"],
            r["seconds"],
            _positive_int(r["tokens"]),
        )

    v4 = tuple(
        taxi_point(run_id, "v4", sampling)
        for run_id, sampling in (
            ("v4_100k", "random"),
            ("v4_1m", "random"),
            ("v4_full", "full"),
        )
    )
    baseline = taxi_point("v35_1m", "v3.5", "random")
    if (
        baseline.train_rows != v4[1].train_rows
        or runs["v4_1m"]["train_row_ids_sha256"]
        != runs["v35_1m"]["train_row_ids_sha256"]
    ):
        raise ValueError(
            "Taxi speed and cost comparisons require identical training trips"
        )

    cover = []
    for r in json.loads((COVER_RESULTS / "runs_main.json").read_text()):
        accuracy = r["metrics"]["accuracy"]
        if r["model_path"] != "v4_default" or not 0 <= accuracy <= 1:
            raise ValueError("Expected measured TabPFN-4 classification accuracy")
        cover.append(
            CoverPoint(
                _positive_int(r["train_rows_actual"]),
                accuracy,
                _positive_int(r["test_rows"]),
            )
        )
    if (
        len(cover) != 3
        or len({p.train_rows for p in cover}) != 3
        or len({p.test_rows for p in cover}) != 1
    ):
        raise ValueError(
            "Expected three Covertype training sizes with a common test count"
        )
    return MediaResults(
        _positive_int(taxi["test_rows"]),
        v4,
        baseline,
        tuple(sorted(cover, key=lambda p: p.train_rows)),
    )

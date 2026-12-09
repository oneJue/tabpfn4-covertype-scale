"""Read the two cases' measured records for the film and overview. No inference or plotting."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

CASES = Path(__file__).resolve().parents[1] / "cases"
TAXI_RESULTS = CASES / "taxi" / "results"
COVER_RESULTS = CASES / "covertype" / "results"
COVER_V4_JSON = COVER_RESULTS / "runs_main.json"
COVER_V35_JSON = COVER_RESULTS / "runs_baseline35.json"
TAXI_SUMMARY_JSON = TAXI_RESULTS / "summary.json"


def _read_json(path: Path):
    if not path.is_file():
        raise SystemExit(f"missing required measured data: {path}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise SystemExit(f"invalid JSON in {path}: {exc}") from exc


def _finite_number(value, *, field: str, source: str, minimum=None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SystemExit(f"{source}: {field!r} must be numeric, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise SystemExit(f"{source}: {field!r} must be finite")
    if minimum is not None and value < minimum:
        raise SystemExit(f"{source}: {field!r} must be >= {minimum}, got {value}")
    return value


def _positive_rows(value, *, source: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SystemExit(f"{source}: train_rows must be numeric, got {value!r}")
    if not math.isfinite(float(value)) or float(value) <= 0:
        raise SystemExit(f"{source}: train_rows must be positive")
    if int(value) != value:
        raise SystemExit(f"{source}: expected an integer row count")
    return int(value)


def _normalise_model(value, *, source: str) -> str:
    token = str(value or "").strip().lower().replace("_", "").replace("-", " ")
    token = " ".join(token.split())
    if token in {"v4", "tabpfn4", "tabpfn v4", "tabpfn 4"}:
        return "v4"
    if token in {"v3.5", "v35", "tabpfn3.5", "tabpfn 3.5", "tabpfn 35"}:
        return "v3.5"
    if token in {"routemean", "route mean", "route-mean"}:
        return "route_mean"
    raise SystemExit(f"{source}: unsupported model {value!r}")


@dataclass(frozen=True)
class CoverPoint:
    model: str
    train_rows: int
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    log_loss: float
    seconds: float
    tokens: float
    test_rows: int


@dataclass(frozen=True)
class TaxiRun:
    run_id: str
    model: str
    train_rows: int | None
    rmse: float
    mae: float
    gt5_rate: float
    seconds: float | None
    tokens: float | None
    sampling: str
    train_hash: str | None = None
    test_hash: str | None = None


@dataclass(frozen=True)
class Story:
    cover: tuple[CoverPoint, ...]
    taxi: tuple[TaxiRun, ...]
    start: date
    end: date
    test_rows: int

    def series(self, model, sampling=("random", "full")):
        return sorted(
            (p for p in self.taxi if p.model == model and p.sampling in sampling),
            key=lambda p: p.train_rows,
        )


def load_cover() -> tuple[CoverPoint, ...]:
    points: list[CoverPoint] = []
    for path, fallback_model in ((COVER_V4_JSON, "v4"), (COVER_V35_JSON, "v3.5")):
        raw = _read_json(path)
        if not isinstance(raw, list) or not raw:
            raise SystemExit(f"{path}: expected a non-empty list of runs")
        for index, run in enumerate(raw):
            source = f"{path.name}[{index}]"
            if not isinstance(run, dict):
                raise SystemExit(f"{source}: run must be an object")
            metrics = run.get("metrics")
            if not isinstance(metrics, dict):
                raise SystemExit(f"{source}: missing metrics object")
            model_path = str(run.get("model_path", fallback_model))
            model = "v3.5" if "3.5" in model_path else "v4"
            tokens = run.get("usage_delta", run.get("estimate_tokens"))
            points.append(
                CoverPoint(
                    model=model,
                    train_rows=_positive_rows(
                        run.get("train_rows_actual"), source=source
                    ),
                    accuracy=_finite_number(
                        metrics.get("accuracy"), field="metrics.accuracy", source=source
                    ),
                    balanced_accuracy=_finite_number(
                        metrics.get("balanced_accuracy"),
                        field="metrics.balanced_accuracy",
                        source=source,
                    ),
                    macro_f1=_finite_number(
                        metrics.get("macro_f1"), field="metrics.macro_f1", source=source
                    ),
                    log_loss=_finite_number(
                        metrics.get("log_loss"), field="metrics.log_loss", source=source
                    ),
                    seconds=_finite_number(
                        run.get("total_seconds"),
                        field="total_seconds",
                        source=source,
                        minimum=0,
                    ),
                    tokens=_finite_number(
                        tokens, field="usage_delta", source=source, minimum=0
                    ),
                    test_rows=_positive_rows(run.get("test_rows"), source=source),
                )
            )

    test_row_counts = {point.test_rows for point in points}
    if len(test_row_counts) != 1:
        raise SystemExit(
            f"Covertype runs disagree on test size: {sorted(test_row_counts)}"
        )

    by_key = {(point.model, point.train_rows): point for point in points}
    v4_rows = {point.train_rows for point in points if point.model == "v4"}
    v35_rows = {point.train_rows for point in points if point.model == "v3.5"}
    if not v4_rows:
        raise SystemExit("Covertype TabPFN-4 runs are missing")
    if v35_rows and v4_rows != v35_rows:
        raise SystemExit(
            "Covertype model comparisons are not row-matched: "
            f"v4={sorted(v4_rows)}, v3.5={sorted(v35_rows)}"
        )
    if len(by_key) != len(points):
        raise SystemExit("duplicate Covertype (model, train_rows) rows")

    return tuple(sorted(points, key=lambda p: (p.model, p.train_rows)))


def load_story(taxi_summary: Path = TAXI_SUMMARY_JSON) -> Story:
    raw = _read_json(taxi_summary)
    if not isinstance(raw, dict) or not isinstance(raw.get("runs"), list):
        raise SystemExit("taxi summary must contain a runs array")
    try:
        start, end = (date.fromisoformat(raw[k]) for k in ("test_start", "test_end"))
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit("expected ISO dates for test_start and test_end") from exc
    if end < start:
        raise SystemExit("test_end precedes test_start")
    points, ids, keys = [], set(), set()
    for r in raw["runs"]:
        if not isinstance(r, dict):
            raise SystemExit("taxi run must be an object")
        rid = r.get("id")
        if not isinstance(rid, str) or not rid.strip() or rid in ids:
            raise SystemExit(f"empty or duplicate run id: {rid!r}")
        ids.add(rid)
        if r.get("status") in ("failed", "error"):
            continue
        model = _normalise_model(r.get("model"), source=rid)
        baseline = model == "route_mean"
        sampling = "baseline" if baseline else r.get("sampling")
        if not baseline and sampling not in ("random", "recent", "full"):
            raise SystemExit(f"{rid}: unknown sampling {sampling!r}")
        rows = (
            None
            if baseline and r.get("train_rows") is None
            else _positive_rows(r.get("train_rows"), source=rid)
        )
        key = (model, sampling, None if baseline else rows)
        if key in keys:
            raise SystemExit(f"ambiguous comparison: duplicate {key}")
        keys.add(key)

        def metric(k):
            return _finite_number(r.get(k), field=k, source=rid, minimum=0)

        point = TaxiRun(
            rid,
            model,
            rows,
            metric("rmse"),
            metric("mae"),
            metric("gt5_rate"),
            *(
                metric(k) if r.get(k) is not None else None
                for k in ("seconds", "tokens")
            ),
            sampling,
            r.get("train_row_ids_sha256"),
            r.get("test_row_ids_sha256"),
        )
        if point.gt5_rate > 1:
            raise SystemExit(f"{rid}: gt5_rate must be a fraction")
        points.append(point)
    cover = load_cover()
    story = Story(
        cover,
        tuple(points),
        start,
        end,
        _positive_rows(raw.get("test_rows"), source="test_rows"),
    )
    if not story.series("v4"):
        raise SystemExit("no measured random/full TabPFN-4 taxi runs")
    return story


def cover_series(story: Story, model: str) -> list[CoverPoint]:
    return sorted(
        (point for point in story.cover if point.model == model),
        key=lambda point: point.train_rows,
    )

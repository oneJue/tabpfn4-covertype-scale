#!/usr/bin/env python3
"""Build the judge-facing Day 1 overview and the video storyboard.

Every metric shown or spoken is computed from measured JSON at render time:
  - results/runs_main.json
  - results/runs_baseline35.json
  - results/taxi/summary.json

The taxi file is intentionally required. The script never substitutes sample
numbers when it is missing or malformed.

Run with Python, matplotlib and numpy installed:
  python make_video.py
  python build_video.py
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import date
from dataclasses import dataclass
from pathlib import Path


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
COVER_V4_JSON = RESULTS / "runs_main.json"
COVER_V35_JSON = RESULTS / "runs_baseline35.json"
COVER_METADATA_JSON = RESULTS / "metadata.json"
TAXI_SUMMARY_JSON = RESULTS / "taxi" / "summary.json"
OVERVIEW_PNG = RESULTS / "figures" / "day1_overview.png"

W, H = 16.0, 9.0
SLIDE_DPI = 120  # 1920 x 1080
OVERVIEW_DPI = 240  # 3840 x 2160

BG = "#0A0F1E"
PANEL = "#121A2E"
PANEL_ALT = "#17213A"
GRID = "#27324E"
TEXT = "#F5F7FF"
MUTED = "#A9B3CA"
SUBTLE = "#72809D"
BLUE = "#7D9BFF"
CYAN = "#4DD8C8"
ORANGE = "#FFB45E"
PINK = "#FF7FB2"
GREEN = "#8BE28B"
RED = "#FF7185"

MODEL_ORDER = ("route_mean", "v3.5", "v4")
MODEL_LABEL = {
    "route_mean": "Route mean",
    "v3.5": "TabPFN-3.5",
    "v4": "TabPFN-4",
}
MODEL_COLOR = {
    "route_mean": SUBTLE,
    "v3.5": PINK,
    "v4": BLUE,
}
MODEL_MARKER = {"route_mean": "D", "v3.5": "s", "v4": "o"}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 15,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "figure.facecolor": BG,
        "savefig.facecolor": BG,
        "axes.unicode_minus": False,
    }
)


# ---------------------------------------------------------------------------
# Data loading and validation


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise SystemExit(f"missing required measured data: {path}")


def _read_json(path: Path):
    _require_file(path)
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
        return sorted((p for p in self.taxi if p.model == model and p.sampling in sampling),
                      key=lambda p: p.train_rows)

    @property
    def route(self):
        return next((p for p in self.taxi if p.model == "route_mean"), None)

    def recent_pair(self):
        random = {p.train_rows: p for p in self.series("v4", ("random",))}
        return next(((random[p.train_rows], p) for p in reversed(self.series("v4", ("recent",)))
                     if p.train_rows in random), None)


def load_cover() -> tuple[tuple[CoverPoint, ...], dict]:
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
                    train_rows=_positive_rows(run.get("train_rows_actual"), source=source),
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
                        run.get("total_seconds"), field="total_seconds", source=source, minimum=0
                    ),
                    tokens=_finite_number(tokens, field="usage_delta", source=source, minimum=0),
                    test_rows=_positive_rows(run.get("test_rows"), source=source),
                )
            )

    test_row_counts = {point.test_rows for point in points}
    if len(test_row_counts) != 1:
        raise SystemExit(f"Covertype runs disagree on test size: {sorted(test_row_counts)}")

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

    metadata = _read_json(COVER_METADATA_JSON) if COVER_METADATA_JSON.is_file() else {}
    return tuple(sorted(points, key=lambda p: (p.model, p.train_rows))), metadata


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
        rows = None if baseline and r.get("train_rows") is None else _positive_rows(r.get("train_rows"), source=rid)
        key = (model, sampling, None if baseline else rows)
        if key in keys:
            raise SystemExit(f"ambiguous comparison: duplicate {key}")
        keys.add(key)
        def metric(k):
            return _finite_number(r.get(k), field=k, source=rid, minimum=0)
        point = TaxiRun(rid, model, rows, metric("rmse"), metric("mae"), metric("gt5_rate"),
                       *(metric(k) if r.get(k) is not None else None for k in ("seconds", "tokens")), sampling,
                       r.get("train_row_ids_sha256"), r.get("test_row_ids_sha256"))
        if point.gt5_rate > 1:
            raise SystemExit(f"{rid}: gt5_rate must be a fraction")
        points.append(point)
    cover, _ = load_cover()
    story = Story(cover, tuple(points), start, end, _positive_rows(raw.get("test_rows"), source="test_rows"))
    if not story.series("v4"):
        raise SystemExit("no measured random/full TabPFN-4 taxi runs")
    return story


def _trim_zeros(value: str) -> str:
    return value.rstrip("0").rstrip(".")


def fmt_rows(rows: int | None) -> str:
    if rows is None:
        return "n/a"
    if rows >= 1_000_000:
        return _trim_zeros(f"{rows / 1_000_000:.2f}") + "M"
    if rows >= 1_000:
        return _trim_zeros(f"{rows / 1_000:.1f}") + "k"
    return f"{rows:,}"


def fmt_num(value: float, decimals: int = 2) -> str:
    return f"{value:.{decimals}f}"


def fmt_pct(value: float, decimals: int = 1) -> str:
    return f"{value * 100:.{decimals}f}%"


def fmt_seconds(value: float) -> str:
    if value >= 100:
        return f"{value:.0f}s"
    if value >= 10:
        return f"{value:.1f}s"
    return f"{value:.2f}s"


def fmt_tokens(value: float) -> str:
    if value >= 1_000_000:
        return _trim_zeros(f"{value / 1_000_000:.2f}") + "M"
    if value >= 1_000:
        return _trim_zeros(f"{value / 1_000:.1f}") + "k"
    return f"{value:.0f}"


def cover_series(story: Story, model: str) -> list[CoverPoint]:
    return sorted(
        (point for point in story.cover if point.model == model),
        key=lambda point: point.train_rows,
    )


def new_figure() -> plt.Figure:
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    # Very quiet technical grid in the background.
    for x in np.linspace(0.04, 0.96, 12):
        fig.add_artist(Line2D([x, x], [0.045, 0.955], transform=fig.transFigure,
                              color="#11182C", linewidth=0.8, zorder=0))
    for y in np.linspace(0.06, 0.94, 7):
        fig.add_artist(Line2D([0.035, 0.965], [y, y], transform=fig.transFigure,
                              color="#11182C", linewidth=0.8, zorder=0))
    return fig


def rounded_box(fig: plt.Figure, x: float, y: float, w: float, h: float,
                *, face: str = PANEL, edge: str = "#24304A", radius: float = 0.018,
                linewidth: float = 1.2, zorder: int = 1) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        transform=fig.transFigure,
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=zorder,
    )
    fig.add_artist(patch)
    return patch


def add_header(fig: plt.Figure, section: str, title: str, subtitle: str | None = None,
               *, title_size: float = 38, subtitle_size: float = 20) -> None:
    fig.text(0.055, 0.944, "ADVENT OF TABPFN-4  /  DAY 1", color=BLUE,
             fontsize=14, fontweight="bold", va="top")
    fig.text(0.945, 0.944, section.upper(), color=MUTED, fontsize=13,
             ha="right", va="top")
    fig.text(0.055, 0.887, title, color=TEXT, fontsize=title_size,
             fontweight="bold", va="top")
    if subtitle:
        fig.text(0.057, 0.803, subtitle, color=MUTED, fontsize=subtitle_size,
                 va="top")


def add_footer(fig: plt.Figure, page: int, *, note: str | None = None) -> None:
    note = note or ("UCI Covertype fixed holdout  /  NYC Yellow Taxi out-of-time test  /  "
                    "all figures read from measured JSON")
    fig.text(0.055, 0.026, note, color=SUBTLE, fontsize=11.5, va="bottom")
    fig.text(0.945, 0.026, f"{page:02d}", color=SUBTLE, fontsize=12,
             ha="right", va="bottom")


def style_axes(ax: plt.Axes, *, xgrid: bool = False) -> None:
    ax.set_facecolor("none")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.9, alpha=0.9)
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=0.9, alpha=0.9)
    else:
        ax.grid(axis="x", visible=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", colors=MUTED, labelsize=14, length=0, pad=8)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.label.set_color(MUTED)
    # Figure-level rounded panels are artists with zorder=1. Axes must render
    # above them or their data is hidden behind the panel fill.
    ax.set_zorder(5)


def stat_card(fig: plt.Figure, x: float, y: float, w: float, h: float,
              label: str, value: str, note: str = "", *, color: str = TEXT,
              value_size: float = 31, fill: str = PANEL_ALT) -> None:
    rounded_box(fig, x, y, w, h, face=fill, edge="#2B3858", radius=0.014)
    compact = h < 0.125
    label_size = 11.5 if compact else 12.5
    value_size = min(value_size, 22 if compact else value_size)
    note_size = 10.5 if compact else 12.5
    label_y = y + h - (0.016 if compact else 0.024)
    value_y = y + (0.030 if compact else 0.038)
    note_y = y + (0.010 if compact else 0.017)
    fig.text(x + 0.022, label_y, label.upper(), color=MUTED,
             fontsize=label_size, fontweight="bold", va="top")
    fig.text(x + 0.022, value_y, value, color=color,
             fontsize=value_size, fontweight="bold", va="bottom")
    if note:
        fig.text(x + 0.022, note_y, note, color=SUBTLE,
                 fontsize=note_size, va="bottom")


def panel_label(fig: plt.Figure, x: float, y: float, title: str,
                subtitle: str | None = None) -> None:
    fig.text(x, y, title, color=TEXT, fontsize=17, fontweight="bold", va="top")
    if subtitle:
        fig.text(x, y - 0.034, subtitle, color=MUTED, fontsize=12.5, va="top")


def _annotate_ends(ax: plt.Axes, xs: list[float], ys: list[float], color: str,
                  *, decimals: int = 2, above: bool = True) -> None:
    for x, y in zip(xs, ys):
        ax.annotate(
            f"{y:.{decimals}f}",
            (x, y),
            xytext=(0, 10 if above else -12),
            textcoords="offset points",
            ha="center",
            va="bottom" if above else "top",
            color=color,
            fontsize=12.5,
            fontweight="bold",
        )


def plot_taxi_rmse(ax, story):
    budgets = set()
    for model in ("v4", "v3.5"):
        pts = story.series(model)
        if not pts:
            continue
        xs = [p.train_rows for p in pts]
        budgets.update(xs)
        ax.plot(xs, [p.rmse for p in pts], marker=MODEL_MARKER[model], color=MODEL_COLOR[model],
                lw=2.8, ms=8, label=MODEL_LABEL[model])
    if story.route:
        ax.axhline(story.route.rmse, color=MUTED, ls=":", label="Route mean")
    if max(budgets) / min(budgets) >= 8:
        ax.set_xscale("log")
    ax.set_xticks(sorted(budgets), [fmt_rows(x) for x in sorted(budgets)])
    ax.set_xlabel("Historical training trips")
    ax.set_ylabel("RMSE (minutes)")
    ax.margins(y=.20)
    ax.legend(frameon=False, fontsize=12, loc="best")
    style_axes(ax)


def plot_cover_accuracy(ax: plt.Axes, story: Story, *, compact: bool = False) -> None:
    series = {model: cover_series(story, model) for model in ("v3.5", "v4")}
    for model in ("v3.5", "v4"):
        points = series.get(model, [])
        if not points:
            continue
        xs = [point.train_rows for point in points]
        ys = [point.accuracy * 100 for point in points]
        ax.plot(xs, ys, color=MODEL_COLOR[model],
                linewidth=3.0 if model == "v4" else 2.2,
                linestyle="-" if model == "v4" else "--",
                marker=MODEL_MARKER[model], markersize=8,
                markeredgewidth=0, label=MODEL_LABEL[model])
        if not compact or model == "v4":
            _annotate_ends(ax, xs, ys, MODEL_COLOR[model], above=(model == "v4"))
    all_points = [point for points in series.values() for point in points]
    all_rows = [point.train_rows for point in all_points]
    all_acc = [point.accuracy * 100 for point in all_points]
    ax.set_xticks(sorted({point.train_rows for point in all_points}))
    ax.set_xticklabels([fmt_rows(rows) for rows in sorted({point.train_rows for point in all_points})])
    ax.set_xlabel("" if compact else "Training rows", labelpad=9)
    ax.set_ylabel("Accuracy (%)", labelpad=9)
    if all_acc:
        low, high = min(all_acc), max(all_acc)
        pad = max(0.12, (high - low) * 0.20)
        ax.set_ylim(low - pad, high + pad)
    legend = ax.legend(loc="lower right", frameon=False, fontsize=12.5,
                       handlelength=2.2)
    for label in legend.get_texts():
        label.set_color(TEXT)
    style_axes(ax)


def window(story):
    return f"{story.start:%b %d, %Y} – {story.end:%b %d, %Y}  |  {story.test_rows:,} held-out trips"


def board(section, title, subtitle, page):
    fig = new_figure()
    add_header(fig, section, title, subtitle, title_size=36, subtitle_size=16)
    add_footer(fig, page)
    return fig


def slide_title(s):
    fig = board("NYC Yellow Taxi", "How long until we get there?",
                "At pickup, the rider’s destination zone is already known.", 1)
    for x, label, value, note in [(.055, "At pickup", "Origin + time", "Where and when the trip starts"),
                                  (.36, "Rider supplies", "Destination zone", "Not the observed drop-off time"),
                                  (.665, "Estimate", "Trip minutes", "Compare with elapsed time after arrival")]:
        stat_card(fig, x, .44, .28, .20, label, value, note, color=CYAN, value_size=22)
    fig.text(.057, .29, "Learn from earlier trips. Score on later pickups.", fontsize=24, color=TEXT)
    fig.text(.057, .21, window(s), fontsize=16, color=MUTED)
    return fig


def slide_scale(s):
    fig = board("History size", "Does more history reduce ETA error?", window(s), 2)
    plot_taxi_rmse(fig.add_axes([.10,.20,.52,.45]), s)
    pts = s.series("v4")
    for y, p, label in [(.47, pts[0], "Smallest observed"), (.23, pts[-1], "Largest observed")]:
        stat_card(fig,.68,y,.26,.18,label,f"{p.rmse:.2f} min",f"{fmt_rows(p.train_rows)} rows · {p.sampling}",color=BLUE)
    fig.text(.10,.08,"Random subsets and full history only. Lower RMSE is better.", fontsize=15, color=MUTED)
    return fig


def pair_text(s):
    pair = s.recent_pair()
    if not pair:
        return "No matched recent subset", "Recent runs are excluded from the scale curve."
    a, b = pair
    return (f"{fmt_rows(a.train_rows)} trips each",
            f"Random: {a.rmse:.2f} min   /   Recent: {b.rmse:.2f} min RMSE")


def slide_selection(s):
    fig = board("History selection", "Which trips belong in the history?",
                "Compare random and most-recent trips at the same row count, with TabPFN-4 held fixed.", 3)
    title, text = pair_text(s)
    fig.text(.06,.61,title,fontsize=30,color=CYAN,weight="bold")
    fig.text(.06,.50,text,fontsize=23)
    p = s.series("v4")[-1]
    for x,label,value in [(.055,"Mean absolute error",f"{p.mae:.2f} min"),(.51,"ETAs off by over five minutes",fmt_pct(p.gt5_rate))]:
        stat_card(fig,x,.19,.43,.18,label,value,f"TabPFN-4 · {p.train_rows:,} {p.sampling} rows",color=ORANGE)
    return fig


def slide_cover(s):
    pts = cover_series(s,"v4")
    a,b = pts[0],pts[-1]
    fig = board("UCI Covertype", "A second test: classify forest cover.",
                f"Same {a.test_rows:,} held-out examples for both models. Higher accuracy is better.",4)
    plot_cover_accuracy(fig.add_axes([.095,.20,.50,.46]),s)
    stat_card(fig,.65,.47,.29,.17,"TabPFN-4 accuracy change",f"{(b.accuracy-a.accuracy)*100:+.2f} pp",
              f"{fmt_rows(a.train_rows)} to {fmt_rows(b.train_rows)} rows",color=GREEN)
    stat_card(fig,.65,.24,.29,.17,"Hosted run time",f"{a.seconds:.1f} → {b.seconds:.1f} s","Same two TabPFN-4 runs",color=MUTED,value_size=25)
    return fig


def model_comparison(s):
    by_id = {p.run_id: p for p in s.taxi}
    a, b = (by_id.get(k) for k in ("v4_1m", "v35_1m"))
    if (a and b and (a.model, b.model) == ("v4", "v3.5")
            and a.train_rows == b.train_rows == 1_000_000 and a.sampling == b.sampling == "random"
            and a.seconds is not None and b.seconds is not None
            and not (a.train_hash and b.train_hash and a.train_hash != b.train_hash)
            and not (a.test_hash and b.test_hash and a.test_hash != b.test_hash)):
        return (f"On the taxi test with {a.train_rows:,} random training trips per model, version four "
                f"scored {a.rmse:.2f} minutes RMSE in {a.seconds:.1f} seconds, versus "
                f"{b.rmse:.2f} minutes in {b.seconds:.1f} seconds for version three point five.",
                f"Taxi · {fmt_rows(a.train_rows)} random rows | RMSE / elapsed: "
                f"v4  {a.rmse:.2f} min / {a.seconds:.1f} s     v3.5  {b.rmse:.2f} min / {b.seconds:.1f} s")
    full = _read_json(COVER_METADATA_JSON)["full_train_rows"]
    a, b = (next(p for p in s.cover if p.model == model and p.train_rows == full)
            for model in ("v4", "v3.5"))
    return (f"On the full Covertype training set of {full:,} rows, version four took {a.seconds:.1f} "
            f"seconds for fitting and prediction, versus {b.seconds:.1f} seconds for version three point five.",
            f"Covertype · {full:,} rows | Fit + predict:  v4  {a.seconds:.1f} s     v3.5  {b.seconds:.1f} s")


def overview(s):
    fig = board("Results at a glance", "Estimating trip time at pickup",
                "NYC Yellow Taxi  /  Known destination zone  /  " + window(s),5)
    rounded_box(fig,.045,.18,.53,.54); rounded_box(fig,.595,.18,.36,.54)
    panel_label(fig,.065,.695,"Taxi: history size and ETA error", "Random subsets + full history; lower is better")
    plot_taxi_rmse(fig.add_axes([.115,.285,.425,.30]),s)
    p = s.series("v4")[-1]
    panel_label(fig,.62,.69,"TabPFN-4 at the largest budget",f"{p.train_rows:,} historical trips · {p.sampling}")
    fig.text(.62,.53,f"{p.mae:.2f} min",color=CYAN,fontsize=28,weight="bold")
    fig.text(.62,.48,"Average absolute error",fontsize=14,color=MUTED)
    fig.text(.62,.35,fmt_pct(p.gt5_rate),color=ORANGE,fontsize=28,weight="bold")
    fig.text(.62,.30,"ETAs off by over five minutes",fontsize=14,color=MUTED)
    fig.text(.055,.125,model_comparison(s)[1],fontsize=16)
    cover = cover_series(s, "v4")
    fig.text(.055,.075,f"Covertype · v4 accuracy: {fmt_pct(cover[0].accuracy,2)} → {fmt_pct(cover[-1].accuracy,2)}"
             f"   |   {fmt_rows(cover[0].train_rows)} → {fmt_rows(cover[-1].train_rows)} training rows", fontsize=14, color=MUTED)
    return fig


SLIDE_BUILDERS = (slide_title, slide_scale, slide_selection, slide_cover, overview)


def write_overview(story, path=OVERVIEW_PNG):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = overview(story)
    fig.savefig(path, dpi=OVERVIEW_DPI)
    plt.close(fig)
    return path


def build_narrations(s):
    pts = s.series("v4")
    first, last = pts[0], pts[-1]
    pair = s.recent_pair()
    selection = (f"Using {pair[0].train_rows:,} trips in each case, the random subset scored "
                 f"{pair[0].rmse:.2f} minutes RMSE. The most recent trips scored {pair[1].rmse:.2f}."
                 if pair else "There is no equal-sized random and recent pair to compare here.")
    cover = cover_series(s,"v4")
    a,b = cover[0],cover[-1]
    baseline = f" The historical route mean scored {s.route.rmse:.2f} minutes." if s.route else ""
    templates = _read_json(ROOT / "media" / "narration.json")
    return [line.format(comparison=model_comparison(s)[0], test_rows=s.test_rows, first=first, last=last, baseline=baseline,
                        selection=selection, tail=fmt_pct(last.gt5_rate), a=a, b=b,
                        acc_a=fmt_pct(a.accuracy,2), acc_b=fmt_pct(b.accuracy,2)) for line in templates]


def write_slides(story: Story, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, builder in enumerate(SLIDE_BUILDERS, start=1):
        fig = builder(story)
        path = out_dir / f"slide_{index:02d}.png"
        fig.savefig(path, dpi=SLIDE_DPI, facecolor=BG)
        plt.close(fig)
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# Narration. The text is generated from the same Story object as the frames.


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taxi-summary", type=Path, default=TAXI_SUMMARY_JSON)
    parser.add_argument("--overview", type=Path, default=OVERVIEW_PNG)
    parser.add_argument("--slides-dir", type=Path, default=None,
                        help="optional directory for preview slide PNGs")
    parser.add_argument("--print-narration", action="store_true")
    args = parser.parse_args()

    story = load_story(args.taxi_summary)
    write_overview(story, args.overview)
    if args.slides_dir is not None:
        write_slides(story, args.slides_dir)
    if args.print_narration:
        for index, narration in enumerate(build_narrations(story), start=1):
            print(f"[{index}] {narration}\n")
    print(f"wrote {args.overview}")


if __name__ == "__main__":
    main()

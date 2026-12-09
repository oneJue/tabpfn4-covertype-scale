"""Offline, row-paired slices of NYC taxi travel-time predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import DEFAULT_RESULTS

CORE = ["v4_100k", "v4_1m", "v4_full", "route_mean"]
OPTIONAL = ["v35_1m", "v4_recent100k"]
META = [
    "row_id",
    "day",
    "actual_min",
    "pickup_zone",
    "dropoff_zone",
    "train_route_count",
]
BANDS = ["0", "1–9", "10–99", "100+"]
PAIRS = [
    ("v4_full", "v4_100k"),
    ("v4_1m", "v4_100k"),
    ("v4_full", "v4_1m"),
    ("v4_full", "route_mean"),
    ("v4_1m", "v35_1m"),
    ("v4_100k", "v4_recent100k"),
    ("v4_full", "v4_recent100k"),
]


def load(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(
        path,
        float_precision="round_trip",
        dtype={
            key: "string"
            for key in ["row_id", "day", "pickup_zone", "dropoff_zone"]
        },
    )
    missing = set(META + CORE) - set(frame)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty or frame[META].isna().any().any() or not frame.row_id.is_unique:
        raise ValueError("Expected nonempty input, complete metadata and unique row_id")
    pd.to_datetime(frame.day, format="%Y-%m-%d", errors="raise")
    if not frame.day.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Expected day in YYYY-MM-DD format")
    count = frame.train_route_count
    if not np.isfinite(frame.actual_min).all() or not (
        np.isfinite(count) & (count >= 0) & (count % 1 == 0)
    ).all():
        raise ValueError(
            "Expected finite durations and nonnegative integer route counts"
        )
    if frame.groupby(["pickup_zone", "dropoff_zone"]).train_route_count.nunique().max() > 1:
        raise ValueError("Inconsistent history counts within a directed route")

    frame["band"] = pd.cut(count, [-1, 0, 9, 99, np.inf], labels=BANDS)
    models = CORE + [model for model in OPTIONAL if model in frame]
    errors = frame[models].apply(pd.to_numeric).sub(frame.actual_min, axis=0).abs()
    return frame, errors.where(np.isfinite(errors))


def slices(frame: pd.DataFrame):
    yield "overall", "all", frame
    for day, group in frame.groupby("day", sort=True):
        yield "day", day, group
    for band, group in frame.groupby("band", observed=False):
        yield "route_count", band, group


def summarize(
    frame: pd.DataFrame, errors: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_rows, pair_rows = [], []
    for kind, label, group in slices(frame):
        scope = {
            "slice": kind,
            "label": label,
            "n_test": len(group),
            "n_routes": len(
                group[["pickup_zone", "dropoff_zone"]].drop_duplicates()
            ),
        }
        group_errors = errors.loc[group.index]
        for model in group_errors:
            valid = group_errors[model].dropna()
            row = dict(**scope, model=model, n_valid=len(valid), mae_min=valid.mean())
            for threshold in (1, 5):
                row[f"within_{threshold}m"] = (valid <= threshold).sum()
                row[f"over_{threshold}m"] = (valid > threshold).sum()
            model_rows.append(row)

        for candidate, reference in PAIRS:
            if candidate not in group_errors or reference not in group_errors:
                continue
            both = group_errors[[candidate, reference]].dropna()
            candidate_error = both[candidate]
            reference_error = both[reference]
            gain = reference_error - candidate_error
            row = dict(
                **scope,
                candidate=candidate,
                reference=reference,
                n_paired=len(gain),
                candidate_mae_min=candidate_error.mean(),
                reference_mae_min=reference_error.mean(),
                mae_gain_min=gain.mean(),
                better=(gain > 0).sum(),
                tied=(gain == 0).sum(),
                worse=(gain < 0).sum(),
            )
            for threshold in (1, 5):
                row.update(
                    {
                        f"improved_ge_{threshold}m": (gain >= threshold).sum(),
                        f"worsened_ge_{threshold}m": (gain <= -threshold).sum(),
                        f"entered_within_{threshold}m": (
                            (candidate_error <= threshold)
                            & (reference_error > threshold)
                        ).sum(),
                        f"left_within_{threshold}m": (
                            (reference_error <= threshold)
                            & (candidate_error > threshold)
                        ).sum(),
                    }
                )
            pair_rows.append(row)
    return pd.DataFrame(model_rows), pd.DataFrame(pair_rows)


def plot(pairs: pd.DataFrame, days: int, path: Path) -> None:
    main = pairs[(pairs.candidate == "v4_full") & (pairs.reference == "v4_100k")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, kind, title in zip(
        axes,
        ["day", "route_count"],
        ["Service date", "Full-history trips on directed route"],
    ):
        data = main[main.slice == kind]
        x = np.arange(len(data))
        ax.axhline(0, color="#53616a", linewidth=0.9)
        ax.bar(
            x,
            data.mae_gain_min,
            color=np.where(data.mae_gain_min >= 0, "#207870", "#b75435"),
            width=0.65,
        )
        labels = [str(key)[5:] if kind == "day" else str(key) for key in data.label]
        ax.set_xticks(
            x,
            [f"{label}\nn={count:,}" for label, count in zip(labels, data.n_paired)],
            fontsize=8,
        )
        ax.set_xlabel(title)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Paired MAE reduction (minutes)")
    fig.suptitle("v4_full compared with v4_100k on the same trips", fontweight="bold")
    fig.text(
        0.5,
        0.035,
        f"{days} sampled service days. Positive favors full. Descriptive counts "
        "apply to this city sample only.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="prediction CSV; defaults to RESULTS_DIR/predictions.csv.gz",
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args(argv)

    input_path = args.input or args.results_dir / "predictions.csv.gz"
    frame, errors = load(input_path)
    models, pairs = summarize(frame, errors)
    figures = args.results_dir / "figures"
    args.results_dir.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    models.to_csv(args.results_dir / "slices_models.csv", index=False)
    pairs.to_csv(args.results_dir / "slices_pairs.csv", index=False)

    days = frame.day.nunique()
    plot(pairs, days, figures / "taxi_slices.png")
    notes = f"""# Taxi trip duration error

Coverage: {len(frame):,} unique test trips across {days} observed service days ({frame.day.min()} through {frame.day.max()}). Geographic scope is the sampled city. Geographic transfer was not evaluated. Counts are observed sample trips, without expansion to citywide totals. Each trip has equal weight in pooled MAE. Service-day rows show descriptive variation. No row bootstrap or confidence interval is used.

Route bands use full training-history counts for each directed pickup/dropoff pair: 0 unseen, 1–9 rare, 10–99 intermediate, 100+ common. These counts describe full-history exposure for every model. n_routes counts distinct test routes before prediction filtering.

slices_models.csv: n_valid is the number of finite predictions. MAE is in minutes. within includes equality and over is strict.

slices_pairs.csv: each comparison retains row IDs with finite predictions from both models. Compare n_paired to n_test for coverage. Positive mae_gain_min means lower candidate MAE on these same rides. better/tied/worse compare absolute errors. improved_ge and worsened_ge count changes of at least the named minutes. entered_within and left_within count crossings of the inclusive absolute-error threshold. Empty slices have zero counts and undefined means.
"""
    (args.results_dir / "slices_notes.md").write_text(notes, encoding="utf-8")
    print(
        f"{len(frame):,} trips, {days} service days. "
        f"Tables in {args.results_dir}, figure in {figures}."
    )


if __name__ == "__main__":
    main()

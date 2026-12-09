"""Render the README's two-panel scale comparison from the published records."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from records import cover_series, load_story

PAPER, INK, MUTED, RULE = "#fffaf0", "#232a27", "#535d57", "#dcd9cc"


def panel(ax, *, title, metric, rows, values, label, color, sample):
    """Plot against actual row counts; each task has its own metric and units."""
    ax.set_facecolor(PAPER)
    ax.set_title(title, loc="left", fontsize=21, color=INK, fontweight="bold", pad=33)
    ax.text(0, 1.045, metric, transform=ax.transAxes, color=MUTED, fontsize=12)
    ax.plot(rows, values, lw=3, marker="o", markersize=8, color=color, zorder=3)
    for n, value in zip(rows, values, strict=True):
        ax.annotate(
            label(value),
            (n, value),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            color=color,
            fontsize=13,
            fontweight="bold",
        )
    ax.set_xticks(rows, [f"{n:,}" for n in rows])
    ax.set_xlabel("Training rows", fontsize=11, color=MUTED, labelpad=8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(axis="both", colors=MUTED, labelsize=10, length=0, pad=6)
    ax.grid(axis="y", color=RULE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.margins(x=0.15, y=0.28)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(0, -0.39, sample, transform=ax.transAxes, fontsize=11, color=INK)


def main():
    story = load_story()
    taxi, cover = story.series("v4"), cover_series(story, "v4")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.45), facecolor=PAPER)
    fig.subplots_adjust(left=0.062, right=0.973, top=0.71, bottom=0.26, wspace=0.28)
    fig.text(
        0.061,
        0.927,
        "TABPFN-4    /    TRAINING SET SIZE",
        color=MUTED,
        fontfamily="monospace",
        fontsize=10,
        fontweight="bold",
    )
    panel(
        axes[0],
        title="NYC Yellow Taxi",
        metric="Trip duration · RMSE in minutes ↓",
        rows=[p.train_rows for p in taxi],
        values=[p.rmse for p in taxi],
        label="{:.3f}".format,
        color="#9e3b26",
        sample=f"Test: {story.test_rows:,} trips from the following week",
    )
    panel(
        axes[1],
        title="UCI Covertype",
        metric="Forest cover · classification accuracy (%) ↑",
        rows=[p.train_rows for p in cover],
        values=[100 * p.accuracy for p in cover],
        label="{:.2f}%".format,
        color="#23634e",
        sample=f"Test: {cover[0].test_rows:,} plots in one stratified holdout",
    )
    output = Path(__file__).with_name("overview.png")
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()

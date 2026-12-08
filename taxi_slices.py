"""Offline, row-paired analysis of taxi travel-time predictions (minutes)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / 'results'
CORE = ['v4_100k', 'v4_1m', 'v4_full', 'route_mean']
OPTIONAL = ['v35_1m', 'v4_recent100k']
META = ['row_id', 'day', 'actual_min', 'pickup_zone', 'dropoff_zone', 'train_route_count']
BANDS = ['0', '1–9', '10–99', '100+']
PAIRS = [('v4_full', 'v4_100k'), ('v4_1m', 'v4_100k'), ('v4_full', 'v4_1m'),
         ('v4_full', 'route_mean'), ('v4_1m', 'v35_1m'), ('v4_100k', 'v4_recent100k'),
         ('v4_full', 'v4_recent100k')]


def load(path):
    df = pd.read_csv(path, float_precision='round_trip', dtype={k: 'string' for k in ['row_id', 'day', 'pickup_zone', 'dropoff_zone']})
    missing = set(META + CORE) - set(df)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if df.empty or df[META].isna().any().any() or not df.row_id.is_unique:
        raise ValueError('Expected nonempty input, complete metadata and unique row_id')
    pd.to_datetime(df.day, format='%Y-%m-%d', errors='raise')
    if not df.day.str.fullmatch(r'\d{4}-\d{2}-\d{2}').all():
        raise ValueError('Expected day in YYYY-MM-DD format')
    count = df.train_route_count
    if not np.isfinite(df.actual_min).all() or not (np.isfinite(count) & (count >= 0) & (count % 1 == 0)).all():
        raise ValueError('Expected finite durations and nonnegative integer route counts')
    if df.groupby(['pickup_zone', 'dropoff_zone']).train_route_count.nunique().max() > 1:
        raise ValueError('Inconsistent history counts within a directed route')
    df['band'] = pd.cut(count, [-1, 0, 9, 99, np.inf], labels=BANDS)
    models = CORE + [m for m in OPTIONAL if m in df]
    errors = df[models].apply(pd.to_numeric).sub(df.actual_min, axis=0).abs()
    return df, errors.where(np.isfinite(errors))


def slices(df):
    yield 'overall', 'all', df
    for day, group in df.groupby('day', sort=True):
        yield 'day', day, group
    for band, group in df.groupby('band', observed=False):
        yield 'route_count', band, group


def summarize(df, errors):
    models, pairs = [], []
    for kind, label, group in slices(df):
        scope = dict(slice=kind, label=label, n_test=len(group),
                     n_routes=len(group[['pickup_zone', 'dropoff_zone']].drop_duplicates()))
        e = errors.loc[group.index]
        for model in e:
            a = e[model].dropna()
            row = dict(**scope, model=model, n_valid=len(a), mae_min=a.mean())
            for t in (1, 5):
                row[f'within_{t}m'] = (a <= t).sum()
                row[f'over_{t}m'] = (a > t).sum()
            models.append(row)
        for candidate, reference in PAIRS:
            if candidate not in e or reference not in e:
                continue
            both = e[[candidate, reference]].dropna()
            a, b = both[candidate], both[reference]
            gain = b - a
            row = dict(**scope, candidate=candidate, reference=reference, n_paired=len(gain),
                       candidate_mae_min=a.mean(), reference_mae_min=b.mean(),
                       mae_gain_min=gain.mean(), better=(gain > 0).sum(), tied=(gain == 0).sum(),
                       worse=(gain < 0).sum())
            for t in (1, 5):
                row.update({f'improved_ge_{t}m': (gain >= t).sum(), f'worsened_ge_{t}m': (gain <= -t).sum(),
                            f'entered_within_{t}m': ((a <= t) & (b > t)).sum(),
                            f'left_within_{t}m': ((b <= t) & (a > t)).sum()})
            pairs.append(row)
    return pd.DataFrame(models), pd.DataFrame(pairs)


def plot(pairs, days, path):
    main = pairs[(pairs.candidate == 'v4_full') & (pairs.reference == 'v4_100k')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, kind, title in zip(axes, ['day', 'route_count'], ['Service date', 'Full-history trips on directed route']):
        data = main[main.slice == kind]
        x = np.arange(len(data))
        ax.axhline(0, color='#53616a', linewidth=0.9)
        ax.bar(x, data.mae_gain_min, color=np.where(data.mae_gain_min >= 0, '#207870', '#b75435'), width=0.65)
        labels = [str(k)[5:] if kind == 'day' else str(k) for k in data.label]
        ax.set_xticks(x, [f'{k}\nn={n:,}' for k, n in zip(labels, data.n_paired)], fontsize=8)
        ax.set_xlabel(title)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Paired MAE reduction (minutes)')
    fig.suptitle('v4_full compared with v4_100k on the same trips', fontweight='bold')
    fig.text(.5, .035, f'{days} sampled service days. Positive favors full. Descriptive counts apply to this city sample only.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=RESULTS / 'taxi/predictions.csv.gz')
    parser.add_argument('--results-dir', type=Path, default=RESULTS)
    args = parser.parse_args()
    df, errors = load(args.input)
    models, pairs = summarize(df, errors)
    taxi = args.results_dir / 'taxi'
    figures = args.results_dir / 'figures'
    taxi.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    models.to_csv(taxi / 'slices_models.csv', index=False)
    pairs.to_csv(taxi / 'slices_pairs.csv', index=False)
    days = df.day.nunique()
    plot(pairs, days, figures / 'taxi_slices.png')
    notes = f'''# Taxi trip duration error\n
Coverage: {len(df):,} unique test trips across {days} observed service days ({df.day.min()} through {df.day.max()}). Geographic scope is the sampled city. Geographic transfer was not evaluated. Counts are observed sample trips, without expansion to citywide totals. Each trip has equal weight in pooled MAE. Service-day rows show descriptive variation. No row bootstrap or confidence interval is used.\n
Route bands use full training-history counts for each directed pickup/dropoff pair: 0 unseen, 1–9 rare, 10–99 intermediate, 100+ common. These counts describe full-history exposure for every model. n_routes counts distinct test routes before prediction filtering.\n
slices_models.csv: n_valid is the number of finite predictions. MAE is in minutes. within includes equality and over is strict.\n
slices_pairs.csv: each comparison retains row IDs with finite predictions from both models. Compare n_paired to n_test for coverage. Positive mae_gain_min means lower candidate MAE on these same rides. better/tied/worse compare absolute errors. improved_ge and worsened_ge count changes of at least the named minutes. entered_within and left_within count crossings of the inclusive absolute-error threshold. Empty slices have zero counts and undefined means.\n'''
    (taxi / 'slices_notes.md').write_text(notes, encoding='utf-8')
    print(f'{len(df):,} trips, {days} service days. Tables in {taxi}, figure in {figures}.')


if __name__ == '__main__':
    main()

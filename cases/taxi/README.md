# NYC Yellow Taxi · predicting trip duration at pickup

TabPFN-4 learned from trips completed by January 24, 2024, then predicted the duration of 28,000 rides the following week. Using all 2,205,325 eligible training trips instead of a random 100,000 cut mean absolute error by **6.6 seconds** overall. The gain was **2.08 minutes** on rarely seen routes and **2.7 seconds** on common routes.

## Who benefited from more history?

A route is a directed pair of pickup and destination zones. Of the test rides, **507** followed routes seen 1–9 times in the full training history; their mean absolute error fell from **10.57 to 8.49 minutes**. Another **25,940** followed routes seen at least 100 times. The bands are 0 unseen, 1–9 rare, 10–99 intermediate, and 100+ common full-history trips; they use the same counts for every model and are not model inputs.

![Change in mean absolute ETA error by test day and historical route frequency](results/figures/taxi_slices.png)

From random 100k to full, **868** predictions moved inside the five-minute tolerance and **658** moved outside: **210 fewer misses** over the week. These are paired changes on the same sampled rides, not extrapolations to all NYC traffic; each ride has equal weight and no confidence interval is claimed. [Paired counts](results/slices_pairs.csv) · [Per-model counts](results/slices_models.csv)

<details>
<summary>How to read the slice CSVs</summary>

- **Coverage:** `n_routes` counts distinct directed routes before filtering. `n_valid` counts rides with a finite prediction; `n_paired` counts rides with finite predictions from both models. Empty groups have zero counts and no mean.
- **Error:** MAE is in minutes. Positive `mae_gain_min` means lower error for the candidate. `better`, `tied` and `worse` compare absolute errors on the same rides; `improved_ge_Nm` and `worsened_ge_Nm` count changes of at least N minutes.
- **Five-minute tolerance:** `within_5m` includes exactly five minutes; `over_5m` does not. `entered_within_5m` and `left_within_5m` count rides that crossed the threshold in either direction.

</details>

## Training budget and baselines

| Model · training trips | RMSE (min) ↓ | MAE (min) ↓ | Misses >5 min ↓ | Batch time | Tokens used |
|---|---:|---:|---:|---:|---:|
| Route mean · full | 6.380 | 3.989 | 6,891 | Not timed | 0 |
| v4 · most recent 100k | 6.032 | 3.968 | 7,200 | 14.1 s | 19,049 |
| v4 · random 100k | 5.375 | 3.353 | 5,127 | 13.2 s | 19,049 |
| v4 · random 1M | 5.191 | 3.260 | 4,932 | 34.8 s | 1,033,224 |
| v4 · full 2.21M | **5.127** | **3.242** | **4,917** | 71.3 s | 1,033,224 |
| v3.5 · same 1M as v4 | 5.234 | 3.280 | 5,032 | 407.0 s | 516,612 |

At 100k training rows, the random sample beat the most recent trips: both runs used 19,049 tokens. At 1M, v4 was 11.7× faster than v3.5 on identical rows with two estimators each, at twice the tokens. Going from 1M to full took another 36.5 seconds for just 15 fewer five-minute misses. Times are for one `fit` + batch `predict`, not one rider’s response time. Tokens are measured account-counter changes, not price estimates. [Run settings, cohort hashes and usage](results/summary.json)

## How the test was built

At pickup, the inputs are the pickup zone, stated destination zone (proxied by the recorded drop-off zone), weekday, and sine/cosine of the pickup minute. Zones and weekday are categorical. Neither distance, fare nor drop-off time is a feature. We use drop-off time only for the duration label and to exclude trips still underway at the training cutoff. Unknown or changed destinations are outside this scenario.

| Step | Rows / rule |
|---|---:|
| Original January file | 2,964,624 |
| Both zones in 1–263 and recorded duration in [1, 120] minutes | 2,898,443 |
| Eligible pickups Jan 1–24 | 2,205,923 |
| Exclude journeys unfinished at midnight starting Jan 25 | 598 |
| Full usable training history | **2,205,325** |
| Test pickups Jan 25–31 | 4,000 without replacement per day = **28,000** |

A seed-42 permutation gives nested random training samples. The recent-only alternative takes the last 100,000 pickups with stable tie-breaking. The route-mean baseline uses all completed training trips and falls back to the citywide training mean for unseen pairs. Test sampling is independent, uses the stored local dates and weights days equally, not by citywide volume. The duration filter defines the evaluation population; it is not known at pickup. This one-week test is not evidence of transfer to other cities or periods.

Source: [NYC TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) · [January 2024 Parquet](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet). The original data is not bundled. `row_id` is a zero-based position in the file with SHA-256 `c4d59da7bbc8abaeeeb1727947ee93d9891a71acb42854bd80db1571b2030510`, not a passenger identifier. Source data terms still apply.

## Reproduce and inspect

From the repository root, after [installing the pinned environment](../../README.md#reproduce-either-case):

```bash
./run_all.sh report taxi
```

This verifies the saved predictions and rebuilds the slice tables and figure. For **new, paid predictions** instead, use `./run_all.sh paid taxi`.

**Code path:** [data and cohort construction](data.py) → [prediction, checkpoints and metering](predict.py) → [score verification](report.py) → [route/day slices](slices.py). The [case CLI](experiment.py) connects the steps. To verify just the [saved trip-level predictions](results/predictions.csv.gz), run `.venv/bin/python -m cases.taxi.experiment report`.

# Scaling TabPFN-4: taxi ETAs and forest cover

How much does TabPFN-4 gain from more training data? We varied the number of training rows for two tasks: estimating a taxi ride’s duration at pickup and classifying forest cover from terrain features. Each case uses the same test rows at every training size.

| Case | Test set | What changed from 100k training rows to the full set? |
|---|---|---|
| [NYC Yellow Taxi · regression](cases/taxi/README.md) | 28,000 rides from the following week | With 2,205,325 training trips, mean absolute ETA error fell by **2.08 minutes** on routes seen 1–9 times in the full history, but by just **2.7 seconds** on routes seen at least 100 times. |
| [UCI Covertype · seven-class classification](cases/covertype/README.md) | 116,203 plots in one stratified holdout | With 464,809 training plots, accuracy rose from **96.33% to 98.27%**: **2,261 fewer errors**. At full size, v4 led v3.5 on overall accuracy, but v3.5 led on balanced accuracy (96.75% vs. 96.47%). |

**[Download the narrated film (MP4 · 1:43)](https://raw.githubusercontent.com/oneJue/tabpfn4-covertype-scale/main/media/day1.mp4)** · [English subtitles](media/day1.srt) · [Advent of TabPFN-4, Day 1](https://platform.priorlabs.ai/advent/day/1) · Track: *Get the most out of it*

![TabPFN-4 at three training sizes: taxi RMSE falls from 5.375 to 5.127 minutes; forest cover accuracy rises from 96.33% to 98.27%.](media/overview.png)

## Reproduce either case

From the repository root, install the dependencies once. The reports then run **offline, without an API key or a raw dataset download**.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
./run_all.sh                 # both cases and the overview figure
```

| Command | What you can verify |
|---|---|
| `./run_all.sh report taxi` | Recompute errors and five-minute threshold crossings from the [trip-level predictions](cases/taxi/results/predictions.csv.gz). |
| `./run_all.sh report covertype` | Rebuild the [six-row model comparison](cases/covertype/results/summary.csv) from saved run records. The [protocol audit](cases/covertype/results/protocol_audit.md) distinguishes recorded scores from reconstructed split identities; per-plot predictions were not saved. |

## What did scaling cost?

On the **same one million training trips**, v4 took **34.8 s** versus **407.0 s** for v3.5, using twice the tokens. Moving v4 from one million trips to the full history took another **36.5 s** at the same token charge, for just **15 fewer** predictions off by more than five minutes. These are single `fit` + batch prediction measurements, not per-rider latency. [Taxi run records](cases/taxi/results/summary.json)

The 11 hosted runs used **4,279,379 tokens**: 2,621,158 for Taxi and 1,658,221 for Covertype. These are measured account-counter changes, excluding a separate smoke test. Row counts describe what the client supplied; the service did not expose its accelerator configuration. The client ran on Apple Silicon with Python 3.12.13 and `tabpfn-client 0.11.4`.

<details>
<summary>Run new hosted predictions (optional, paid)</summary>

Set `TABPFN_TOKEN` in your environment. Run `./run_all.sh paid taxi`, `./run_all.sh paid covertype` or `./run_all.sh paid all`. The runner stores code, records and checkpoints under a new `reruns/` directory, separate from the published evidence, and prints the command to resume. `./run_all.sh --help` lists the options.

</details>

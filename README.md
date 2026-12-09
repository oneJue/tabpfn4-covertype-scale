# When does a taxi ETA need two million trips?

[Advent of TabPFN-4 · Day 1: Go Big with TabPFN-4](https://platform.priorlabs.ai/advent/day/1) · Track: **Get the most out of it**

A rider gives their destination at pickup. How much trip history helps estimate their arrival time? On 28,000 later NYC Yellow Taxi rides, increasing TabPFN-4’s training history from 100,000 to 2,205,325 trips reduced RMSE from **5.375 to 5.127 minutes**. The average absolute miss fell by only **6.6 seconds** overall, but by **2.08 minutes** on the 507 test rides whose routes appeared just 1–9 times in the full training history.

[Download the narrated film (MP4 · 1:43)](https://raw.githubusercontent.com/oneJue/tabpfn4-covertype-scale/b1a50950e7b55602289743527aa69d381a2717d0/tabpfn4_covertype_story.mp4) · [Preview the seven scenes](media/storyboard.jpg) · [English subtitles](tabpfn4_covertype_story.srt)

[Taxi regression](#what-changes-for-a-rider) · [Forest classification](#does-scale-help-on-a-different-task) · [Reproduce the results](#reproduce) · [Data protocol](DATA.md) · [Paired predictions](results/taxi/predictions.csv.gz)

![Taxi error by history size with the main results from forest cover classification](results/figures/day1_overview.png)

## What changes for a rider?

The model uses pickup time, pickup zone and the rider’s destination zone. Training uses completed trips through January 24, 2024. All models see the same 4,000 test rides from each of the following seven days. A simple baseline returns the historical mean for that directed route, falling back to the citywide training mean on unseen routes.

| Model and history | Training trips | RMSE, min ↓ | MAE, min ↓ | Miss >5 min ↓ | Fit + predict | Measured tokens |
|---|---:|---:|---:|---:|---:|---:|
| Historical route mean | 2,205,325 | 6.380 | 3.989 | 24.61% | unmeasured | 0 |
| TabPFN-4 · random | 100,000 | 5.375 | 3.353 | 18.31% | 13.2 s | 19,049 |
| TabPFN-4 · random | 1,000,000 | 5.191 | 3.260 | 17.61% | 34.8 s | 1,033,224 |
| TabPFN-4 · full | 2,205,325 | **5.127** | **3.242** | **17.56%** | 71.3 s | 1,033,224 |
| TabPFN-3.5 · same random rows | 1,000,000 | 5.234 | 3.280 | 17.97% | 407.0 s | 516,612 |
| TabPFN-4 · most recent | 100,000 | 6.032 | 3.968 | 25.71% | 14.1 s | 19,049 |

**Count the passengers on both sides of the average.** Compared with random 100k, full history brought **868** rides inside a five-minute error margin and moved **658** outside it. That leaves **210 fewer misses** across 28,000 rides. For the 507 test rides on routes seen 1–9 times in the full history, MAE fell by **2.08 minutes**. For the 25,940 rides on routes seen at least 100 times, the reduction was **2.7 seconds**. These are observations from this particular week. [Paired counts by day and route](results/taxi/slices_pairs.csv) · [Per-model counts and denominators](results/taxi/slices_models.csv)

![MAE improvement by service day and the amount of route history](results/figures/taxi_slices.png)

**Choose the training rows as well as the budget.** The random 100k sample spanned the training window. Selecting only the latest 100k at identical token cost increased RMSE by **0.657 minutes**. With a million identical training rows and two estimators per version, v4 finished the batch in **34.8 s** against **407.0 s** for v3.5 (**11.7×**), used twice as many tokens, and improved RMSE by **0.043 minutes**. From 1M to full, v4 took another 36.5 s for just 15 fewer five-minute misses, at the same measured charge. Those batch times matter for evaluating a fleet of rides. A live single-rider response time would require its own measurement. [Run settings, timings and usage counters](results/taxi/summary.json)

## Does scale help on a different task?

UCI Covertype predicts one of seven forest cover types from 54 terrain features. Both versions used a fixed stratified 116,203-row holdout and four estimators. The random split measures performance within this dataset. [Classification protocol and reconstructed sample hashes](results/protocol_audit.md)

| Training rows | v4 accuracy | v3.5 accuracy | v4 test errors | v4 / v3.5 batch time | v4 / v3.5 tokens |
|---:|---:|---:|---:|---:|---:|
| 100,000 | 96.33% | 96.20% | 4,269 | 22.1 / 68.5 s | 111,418 / 55,709 |
| 250,000 | 97.62% | 97.52% | 2,767 | 31.3 / 139.5 s | 291,744 / 145,872 |
| 464,809 (full) | **98.27%** | 98.16% | **2,008** | 53.5 / 353.4 s | 702,319 / 351,159 |

From 100k to full, v4 made **2,261 fewer errors**. At full size, v4 finished **6.6×** faster than v3.5 and gained **0.11 percentage points** in overall accuracy. Full-data balanced accuracy favored v3.5, **96.75% vs 96.47%**. The six historical runs retained aggregate scores only. The published code and seed reconstruct nested samples, while the original records support net error differences only. [All classification metrics](results/results_table.md) · [Version comparison](results/model_comparison.csv)

## Reproduce

From a clone of this repository, install the pinned Python 3.12 environment once. The default command uses the published predictions and run records to verify taxi metrics and rebuild tables and figures offline.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
./run_all.sh
```

For new hosted predictions, set `TABPFN_TOKEN` in your environment and run `./run_all.sh paid all`. Use `paid taxi` or `paid cover` to run one task. An optional `--data /path/to/yellow_tripdata_2024-01.parquet` supplies an already downloaded taxi file. The command writes a fresh `reruns/` directory and prints the resume command. To request a taxi quote before inference, run `.venv/bin/python taxi.py quote`. [Data download, filters, split and feature definitions](DATA.md)

**Cost and timing.** The five hosted taxi runs consumed **2,621,158 tokens** and the six classification runs **1,658,221**, totaling **4,279,379**. The prior smoke test used another 40,324. Each run’s usage is the account-counter change around the request. Taxi v4 1M and full received identical quotes and charges. Logged row counts describe what the client supplied. The hosted service controls the internal computation. Data processing ran on Apple Silicon with Python 3.12.13 and `tabpfn-client 0.11.4`. The hosted accelerator model and count were unavailable. Times cover `fit()` through the end of batch prediction, including transport and service overhead, with one observation per configuration. [Taxi records](results/taxi/summary.json) · [Covertype v4](results/runs_main.json) · [Covertype v3.5](results/runs_baseline35.json)

**Video rebuild.** Run `.venv/bin/python build_video.py` to render the film and its English subtitles from the published data. Use system ffmpeg, or install `requirements-video.txt` for the bundled encoder. The seven lossless voice tracks and their cue times are in [`media/voiceover`](media/voiceover). Rebuilding the film uses those tracks offline: no system voice, model download or service account is needed. `--no-sfx` also removes the quiet paper sound at scene changes.

**Narration.** Each scene was voiced as one continuous English take with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), using its `af_heart` voice. The timestamps of the first and last spoken words locate each scripted beat; the captions and number reveals follow those beats. To record a revised script, edit [`media/narration.json`](media/narration.json), run `uv run --script generate_voiceover.py` (downloads the pinned public model on first use), then rebuild the film. For your own recordings, pass `--audio-dir` with `01.wav` through `07.wav`; include a matching `alignment.json` for exact beat timing.

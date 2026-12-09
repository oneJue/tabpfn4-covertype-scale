# When does a taxi ETA need two million trips?

On rarely seen routes, the extra history mattered. We gave TabPFN-4 **2,205,325** past NYC taxi trips instead of a random **100,000**, then compared its predictions on the same 28,000 rides the following week. The average absolute ETA error fell by **2.08 minutes** on routes seen only 1–9 times in the full history, but by just **2.7 seconds** on routes seen at least 100 times. Across all rides, the gain was **6.6 seconds**.

**[Download the 1:43 narrated film (MP4)](https://raw.githubusercontent.com/oneJue/tabpfn4-covertype-scale/b1a50950e7b55602289743527aa69d381a2717d0/tabpfn4_covertype_story.mp4)** · [Storyboard](media/storyboard.jpg) · [English subtitles](tabpfn4_covertype_story.srt) · [Reproduce without an API key](#reproduce-the-results)

[Advent of TabPFN-4 · Day 1](https://platform.priorlabs.ai/advent/day/1) · Track: *Get the most out of it*

![Taxi ETA error at three training sizes, with full-history results and a comparison on forest cover classification](results/figures/day1_overview.png)

## Which trips got better ETAs?

At pickup, the model knows the time, pickup zone and stated destination zone (using the recorded drop-off zone as a proxy). It sees neither distance traveled nor fare. We trained on trips completed before January 25, 2024, then tested on 4,000 rides per day from January 25–31. A route is a pickup–destination zone pair; the reverse direction counts separately.

Only **507** test rides took the rarely seen routes. Their mean absolute error fell from **10.57 to 8.49 minutes**: the estimates improved, but these rides were still hard to predict. Common routes accounted for **25,940** rides, which helps explain why the overall average barely moved. [See every route group and service day.](results/figures/taxi_slices.png)

With full history instead of 100k, **868** predictions moved within five minutes of the actual trip time, while **658** moved outside that margin. That left **210 fewer misses** across the week. [Paired counts](results/taxi/slices_pairs.csv) · [Trip-level predictions](results/taxi/predictions.csv.gz) · [Data and split](DATA.md)

## What did the extra history cost?

All rows below use the same 28,000 test rides. The route-mean baseline uses all historical trips and falls back to the citywide mean for unseen routes. Times are for one complete `fit` + batch `predict`, not for serving a single ETA.

| Model · training trips | RMSE (min) ↓ | Misses >5 min ↓ | Batch time | Tokens used |
|---|---:|---:|---:|---:|
| Route mean · full | 6.380 | 6,891 | Not timed | 0 |
| v4 · most recent 100k | 6.032 | 7,200 | 14.1 s | 19,049 |
| v4 · random 100k | 5.375 | 5,127 | 13.2 s | 19,049 |
| v4 · random 1M | 5.191 | 4,932 | 34.8 s | 1,033,224 |
| v4 · full 2.21M | **5.127** | **4,917** | 71.3 s | 1,033,224 |
| v3.5 · same 1M as v4 | 5.234 | 5,032 | 407.0 s | 516,612 |

At **100k**, sampling across the training window beat taking only the latest trips at the same token cost. Moving from random 100k to **1M** cut the five-minute miss count by **195**. Moving from 1M to full cut it by just **15** more, took 36.5 seconds longer and used the same number of tokens. On identical 1M training rows, v4 ran the batch **11.7× faster** than v3.5 but used **twice the tokens**. [Run settings and usage counters](results/taxi/summary.json)

## Does the pattern hold for forest cover?

On **UCI Covertype**, the task is to identify one of seven forest cover types from 54 terrain features. On a fixed holdout of 116,203 plots, increasing v4’s training set from 100,000 to 464,809 raised accuracy from **96.33% to 98.27%**: **2,261 fewer errors** (4,269 → 2,008).

The choice of metric changes the comparison. With all training rows, v4 had higher overall accuracy than v3.5 (98.27% vs. 98.16%), but **v3.5 had higher balanced accuracy** (96.75% vs. 96.47%) when all seven classes counted equally. This was a random holdout, not a test in a new forest. The six runs retained aggregate scores, so we can count the net difference in errors, not identify which plots changed predictions. [All training sizes](results/model_comparison.csv) · [Split and evidence audit](results/protocol_audit.md)

## Reproduce the results

From a clone, install the pinned dependencies once. The final command then recomputes taxi metrics from the saved predictions and rebuilds the tables and figures. **No API key, raw trip download or paid inference is needed for the report.**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
./run_all.sh
```

<details>
<summary>Run new hosted predictions (paid)</summary>

Set `TABPFN_TOKEN` in your environment. To get a taxi token estimate before inference, run `.venv/bin/python taxi.py quote`. To rerun both tasks, use `./run_all.sh paid all`; use `paid taxi` or `paid cover` for just one. The script writes to a fresh `reruns/` directory and prints the command to resume it. For a local taxi Parquet file, pass `--data /path/to/yellow_tripdata_2024-01.parquet`.

The 11 hosted runs used **4,279,379 tokens** (2,621,158 taxi + 1,658,221 Covertype), excluding a separate 40,324-token smoke test. Usage is the change in the account counter around each request. Row counts describe what the client sent, not how the service processed it. Times include transport and service overhead; each configuration was timed once. The client ran on Apple Silicon with Python 3.12.13 and `tabpfn-client 0.11.4`; the service did not expose its accelerator type or count.

</details>

<details>
<summary>Rebuild the narrated film (offline)</summary>

Run `.venv/bin/python build_video.py` with system `ffmpeg` installed (or install `requirements-video.txt`). It uses the [seven saved voice tracks and cue times](media/voiceover) to render the film and subtitles offline. To record a new take, edit the [English script](media/narration.json), run `uv run --script generate_voiceover.py` (downloads the pinned Kokoro model on first use), then rebuild.

</details>

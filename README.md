# Scaling TabPFN-4: taxi ETAs and forest cover

What do you gain by giving a tabular model more training rows? We tested two predictions: **how long a taxi ride will take** (regression) and **which forest cover type grows on a plot** (seven-class classification). In each case we held the test rows fixed and changed the amount of training data. The two scores answer different questions; they are not a combined benchmark.

| Case | Evaluation | What changed with more training rows? |
|---|---|---|
| [01 · NYC Yellow Taxi](cases/taxi/README.md) | 28,000 rides from the following week | From 100k trips to 2.21M, mean absolute error fell **2.08 min** on rarely seen routes but only **2.7 s** on common routes. |
| [02 · UCI Covertype](cases/covertype/README.md) | 116,203 plots in one stratified holdout | From 100k plots to 464,809, accuracy rose from **96.33% to 98.27%**: **2,261 fewer errors** on the same holdout. |

![TabPFN-4 at three training sizes per case: taxi RMSE fell from 5.375 to 5.127 minutes; forest cover accuracy rose from 96.33% to 98.27%.](media/overview.png)

[Download the narrated film (MP4 · 1:43)](https://raw.githubusercontent.com/oneJue/tabpfn4-covertype-scale/b1a50950e7b55602289743527aa69d381a2717d0/tabpfn4_covertype_story.mp4) · [English subtitles](media/day1.srt) · [Day 1 challenge: *Get the most out of it*](https://platform.priorlabs.ai/advent/day/1)

## Read the evidence

**Taxi: where did more history pay off?** On the same one million training trips, v4 finished the batch in **34.8 s** versus **407.0 s** for v3.5, but used twice the tokens. Taking v4 from one million trips to the full history took another **36.5 s** for just **15 fewer** predictions off by more than five minutes. The [case walkthrough](cases/taxi/README.md) follows the timeline, the baseline and the threshold crossings; [trip-level predictions](cases/taxi/results/predictions.csv.gz) let you recompute the errors and threshold crossings.

**Covertype: which metric decides the winner?** At full training size, v4 led on overall accuracy, but **v3.5 led on balanced accuracy** (96.75% vs. 96.47%) when each class counted equally. The [case walkthrough](cases/covertype/README.md) explains the matched training sizes, and the [protocol audit](cases/covertype/results/protocol_audit.md) distinguishes recorded scores from reconstructed split identities. The original runs did not retain per-plot predictions.

## Reproduce either case

From the repository root, install the pinned environment once. After that, both reports run **offline** using the included evidence; no API key or raw dataset is needed.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
./run_all.sh                  # both reports + the overview above
```

| To reproduce only… | Run | Output |
|---|---|---|
| Taxi | `./run_all.sh report taxi` | [Trip-level metric checks, route and day summaries](cases/taxi/results/) |
| Covertype | `./run_all.sh report covertype` | [Scaling table, version comparison and protocol audit](cases/covertype/results/) |

Each case directory contains its protocol, Python modules and results. The [film, narration and rendering tools](media/README.md) are separate from both experiments.

<details>
<summary>New hosted runs and measured cost (optional, paid)</summary>

With `TABPFN_TOKEN` set in your environment, use `./run_all.sh paid taxi`, `./run_all.sh paid covertype` or `./run_all.sh paid all`. Outputs and a copy of the case code go into a new `reruns/` directory, not into the published results. To resume, use the command printed by the runner. `./run_all.sh --help` lists options, including reuse of a local taxi Parquet file.

| Published runs | Hosted configurations | Measured tokens |
|---|---:|---:|
| NYC Yellow Taxi | 5 | 2,621,158 |
| UCI Covertype | 6 | 1,658,221 |
| **Total** | **11** | **4,279,379** |

The total excludes a 40,324-token smoke test. Tokens are changes in the account counter, not a price quote. Each batch was timed once, from `fit` through prediction, including network and service overhead. Row counts describe the client input; the service did not expose its internal sampling or accelerator configuration. The client ran on Apple Silicon with Python 3.12.13 and `tabpfn-client 0.11.4`.

</details>

# What do the extra rows buy? A TabPFN-4 scale study on Covertype

**Advent of TabPFN-4 · Day 1**

TabPFN-4 can fit up to 10 million training rows in one context. This project asks a narrower, practical question: on a real tabular problem, **how much predictive quality does each additional block of rows buy, and what does it cost in latency and tokens?**

I ran TabPFN-4 on UCI Covertype with **100,000**, **250,000**, and **all 464,809** available training rows. Every condition uses the same 116,203-row holdout, the same 54 raw features, four estimators, and no hyperparameter tuning. A matched TabPFN-3.5 experiment repeats the exact same splits.

## Headline result

| Training rows | Accuracy | Balanced accuracy | Macro F1 | End-to-end time | Measured tokens |
|---:|---:|---:|---:|---:|---:|
| 100,000 | **96.33%** | 92.89% | 93.29% | 22.1 s | 111,418 |
| 250,000 | **97.62%** | 95.13% | 95.47% | 31.3 s | 291,744 |
| 464,809 | **98.27%** | 96.47% | 96.70% | 53.5 s | 702,319 |

![Scale curve](results/figures/scale_results.png)

The full training split improves accuracy by **+1.94 percentage points** over the 100k sample. The marginal return is already shrinking: the first extra 150k rows add **+1.29 points**, while the last 214,809 rows add **+0.65 points**. End-to-end time grows from 22.1 s to 53.5 s, and measured usage from 111k to 702k tokens.

## Matched TabPFN-3.5 baseline

| Training rows | TabPFN-4 accuracy | TabPFN-3.5 accuracy | Δ accuracy | v4 end-to-end | v3.5 end-to-end |
|---:|---:|---:|---:|---:|---:|
| 100,000 | 96.33% | 96.20% | +0.13 pp | 22.1 s | 68.5 s |
| 250,000 | 97.62% | 97.52% | +0.09 pp | 31.3 s | 139.5 s |
| 464,809 | 98.27% | 98.16% | +0.11 pp | 53.5 s | 353.4 s |

![Model comparison](results/figures/model_comparison.png)

At full data, TabPFN-4 is **6.6× faster end-to-end** than TabPFN-3.5 for a **+0.11-point** accuracy gain. The result is not one-sided: TabPFN-3.5 has slightly higher balanced accuracy at full data (96.75% vs 96.47%), while TabPFN-4 has slightly higher macro F1 (96.70% vs 96.67%). TabPFN-4 also uses about twice as many measured tokens on this workload. The clear TabPFN-4 advantage is **serving latency**, not a large accuracy jump on this saturated dataset.

## Why the protocol matters

- One stratified 20% holdout is created before any training-size condition.
- The 100k and 250k subsets are drawn from the 464,809 training rows with a fixed seed and class stratification.
- The full condition uses every remaining training row. The test set is never resampled or reused for model selection.
- No feature engineering or hyperparameter search is applied between conditions. The only deliberate change is the number of available training rows.
- Fit time and prediction time are recorded separately; “end-to-end” starts immediately before `fit()` and stops after `predict_proba()` returns.
- Token usage is measured from the account usage counter before and after each run, not inferred from row count.

## Takeaway

More rows are valuable on Covertype, but the curve is flattening. The full table is worth it when a one-point error reduction has real decision value and the additional latency is acceptable. For a 96–97% baseline, 100k–250k rows already capture most of the benefit at much lower cost. This is a measured case study on one dataset and one split, not a universal scaling law.

## Explainer video

[Watch the 2-minute narrated walkthrough](tabpfn4_covertype_story.mp4)

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export TABPFN_TOKEN="<your-key>"

python run_experiment.py --sizes 100000 250000 full --tag main
python run_experiment.py \
  --sizes 100000 250000 full \
  --model-path v3.5_default --api-model-version v3.5 --tag baseline35
python make_report.py
python make_comparison.py
python make_video.py
python build_video.py
```

The data is downloaded by `scikit-learn` on first run. Results are written after every fit, so an interrupted experiment can be resumed with the same command.

## Files

- `run_experiment.py` — fixed split, stratified samples, TabPFN fitting, metrics and token accounting.
- `make_report.py` — summary CSV, Markdown table and four-panel figure.
- `make_comparison.py` — matched TabPFN-4 / TabPFN-3.5 table and figure.
- `results/runs_main.json` and `results/runs_baseline35.json` — raw run records.
- `results/metadata.json` — dataset, split and environment details.
- `results/summary.csv` — main TabPFN-4 table.
- `results/model_comparison.md` — baseline comparison.
- `DATA.md` — dataset source and licence note.

## Environment and cost

- Dataset: UCI Covertype, 581,012 rows × 54 features, 7 classes.
- Hosted model: TabPFN-4 (`v4_default`) and TabPFN-3.5 (`v3.5_default`), four estimators.
- Client: `tabpfn-client 0.11.4`, Python 3.12.13, NumPy 2.5.5, scikit-learn 1.9.0.
- Local hardware: Apple Silicon macOS; model inference runs on the Prior Labs hosted API. The local machine prepares data and computes metrics.
- Reported TabPFN-4 and TabPFN-3.5 runs consumed **1,658,221 tokens**; the account counter, including a 1,000-row smoke test, ended at **1,698,545** of 5,000,000 monthly tokens.

## Caveat

The API returns multiclass probabilities that triggered scikit-learn’s “probabilities do not sum to one” warning. Accuracy, balanced accuracy and macro F1 are unaffected. Log loss is reported as a secondary diagnostic and should not be interpreted as a calibrated likelihood without an explicit calibration step.

## Citation

> Blackard, J. (1998). Covertype. UCI Machine Learning Repository. https://doi.org/10.24432/C50K5N

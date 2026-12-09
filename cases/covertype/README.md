# UCI Covertype · predicting forest cover from terrain

On the same 116,203 test plots, TabPFN-4 made **4,269 errors** with 100,000 training plots and **2,008** with all 464,809. More data helped both model versions. Which version did better depends on whether each plot or each cover class gets equal weight.

## What changed with more training plots?

| Training plots | v4 accuracy | v3.5 accuracy | v4 balanced accuracy | v3.5 balanced accuracy | v4 test errors |
|---:|---:|---:|---:|---:|---:|
| 100,000 | 96.33% | 96.20% | 92.89% | 93.27% | 4,269 |
| 250,000 | 97.62% | 97.52% | 95.13% | 95.24% | 2,767 |
| 464,809 | 98.27% | 98.16% | 96.47% | 96.75% | 2,008 |

The first increase, from 100k to 250k plots, accounted for **1,502 fewer v4 errors**; the remaining 214,809 training plots accounted for another **759**. At full size, v4 misclassified 126 fewer plots than v3.5, but v3.5 had higher *balanced accuracy* (recall averaged equally across the seven classes). The records contain aggregate scores, not per-plot predictions: they cannot tell us which plots switched from wrong to right or which classes explain the difference.

At full size, v4 took **53.5 s and 702,319 tokens**; v3.5 took **353.4 s and 351,159 tokens**. These are single hosted `fit` + batch prediction measurements. The [six-run CSV](results/summary.csv) includes macro F1, log loss, fit/predict times and measured token use for every size. Its net-error columns subtract the reference error count, so negative means fewer errors.

## How the test was built

[UCI Covertype](https://archive.ics.uci.edu/dataset/31/covertype) ([DOI](https://doi.org/10.24432/C50K5N)) has 581,012 plots, 54 cartographic features and seven forest-cover classes. A stratified seed-42 split held out 20% of the plots. Both models used four estimators at each training size. Reconstructing the sampling rule from seed 42 gives nested training sets: 100,000 ⊂ 250,000 ⊂ 464,809. The runs recorded the row counts but not the original row hashes.

This is one random split, not a test of transfer to a new forest. There are no repeat-split intervals. Without per-plot probabilities or captured warnings, log loss is a secondary diagnostic, not evidence of calibration.

**Evidence:** [v4 run records](results/runs_main.json) · [v3.5 run records](results/runs_baseline35.json) · [client environment](results/metadata.json) · [reconstructed split and sample hashes](results/covertype_protocol.json) · [protocol and token audit](results/protocol_audit.md)

## Reproduce and inspect

From the repository root, after [installing the pinned environment](../../README.md#reproduce-either-case):

```bash
./run_all.sh report covertype
```

This rebuilds the CSV and audit offline from the saved records. To check the split hashes independently against an existing scikit-learn Covertype cache, set `COVERTYPE_DATA_DIR` (default: `.data/`) and run `.venv/bin/python -m cases.covertype.experiment --audit-only --verify-snapshot`. This check does not download data.

For **new, paid predictions**, use `./run_all.sh paid covertype`; fresh runs are saved under `reruns/`, not mixed with the published records. [Experiment and sampling](experiment.py) · [fingerprint checks](evidence.py) · [offline report](report.py)

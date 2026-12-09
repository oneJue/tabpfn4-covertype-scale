# UCI Covertype: scaling TabPFN-4 training rows

This case measures how TabPFN-4 changes on a fixed Covertype holdout as training data grows, then compares matched sizes with TabPFN-3.5. It is a random within-dataset scale test, not evidence of transfer to a new forest.

Source: [UCI Covertype](https://archive.ics.uci.edu/dataset/31/covertype) · [DOI](https://doi.org/10.24432/C50K5N). The dataset has 581,012 observations, 54 cartographic features and seven forest-cover classes. Raw records are not redistributed. `sklearn.datasets.fetch_covtype()` loads the source data; the default cache is `.data/` at the repository root, changeable with `COVERTYPE_DATA_DIR` or `--data-dir`.

## Protocol

A stratified seed-42 split fixes 116,203 test rows and 464,809 training rows. The published conditions use 100,000, 250,000 and all 464,809 training rows. Each subset uses the same seed and stratification and is sorted before hashing. The reconstruction is nested: 100,000 ⊂ 250,000 ⊂ 464,809.

The six hosted runs cover TabPFN-4 (`v4_default`) and TabPFN-3.5 (`v3.5_default`) at each size, with four estimators and seed 42. Accuracy is the correct fraction of test rows; balanced accuracy is mean per-class recall; macro F1 averages the seven class F1 scores. Log loss is a secondary diagnostic, not a calibrated-likelihood claim.

## Results

| Training rows | Accuracy | Balanced accuracy | Macro F1 | Log loss | Test errors | Tokens | End-to-end time |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 96.33% | 92.89% | 93.29% | 0.0935 | 4,269 | 111,418 | 22.1 s |
| 250,000 | 97.62% | 95.13% | 95.47% | 0.0576 | 2,767 | 291,744 | 31.3 s |
| 464,809 | 98.27% | 96.47% | 96.70% | 0.0418 | 2,008 | 702,319 | 53.5 s |

For TabPFN-4, moving from 100,000 to all 464,809 rows raised accuracy by 1.94 percentage points and reduced aggregate test errors from 4,269 to 2,008: 2,261 fewer errors. The 100,000 → 250,000 step accounted for 1,502 fewer errors; 250,000 → full accounted for the remaining 759.

**Counterexample:** the model ranking depends on the metric. TabPFN-3.5 has lower overall accuracy at every size (96.20%, 97.52%, 98.16% versus 96.33%, 97.62%, 98.27%), yet higher balanced accuracy (93.27%, 95.24%, 96.75% versus 92.89%, 95.13%, 96.47%). At full training, v4 wins on accuracy, while v3.5 wins on balanced accuracy. The legacy records contain only aggregates and no per-row predictions, so we cannot identify which rare-class cases caused this split, or count errors fixed versus introduced.

## Boundaries

One random split and one seed are available: there are no repeat-split confidence intervals or paired significance tests. The historical records have no per-row probabilities or captured warnings. Split and sample fingerprints were reconstructed from the published seed, not taken from the original runs. Times are single end-to-end hosted observations; token counts are client-observed counter changes. The account snapshot covers Covertype plus taxi work. See [`results/protocol_audit.md`](results/protocol_audit.md) for the full audit.

## Run and artifacts

From the repository root, the official entry points are:

```bash
./run_all.sh report covertype
./run_all.sh paid covertype
```

[`run_all.sh`](../../run_all.sh) is the canonical orchestrator. `report covertype` is an offline publication-evidence report over the frozen run records and protocol snapshot. `paid covertype` writes fresh hosted output to an isolated rerun directory; fresh hosted directories do not contain `covertype_protocol.json`.

Do not point the publication report or comparison at an arbitrary paid directory: they depend on the frozen snapshot and legacy records. They may validate a copied publication-evidence bundle containing those files. Their source is [`report.py`](report.py) and [`comparison.py`](comparison.py); [`experiment.py`](experiment.py) performs hosted inference and [`evidence.py`](evidence.py) holds fingerprint checks.

The read-only snapshot audit is:

```bash
python -m cases.covertype.experiment --audit-only --verify-snapshot
```

Review [`results/results_table.md`](results/results_table.md), [`results/model_comparison.md`](results/model_comparison.md) and [`results/protocol_audit.md`](results/protocol_audit.md). Main raw inputs are [`results/runs_main.json`](results/runs_main.json), [`results/runs_baseline35.json`](results/runs_baseline35.json) and [`results/covertype_protocol.json`](results/covertype_protocol.json).

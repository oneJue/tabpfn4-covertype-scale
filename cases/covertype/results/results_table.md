| Training rows | Share of full train | Accuracy | Balanced accuracy | Macro F1 | Log loss (diagnostic) | Test errors | Net errors vs 100k | Tokens | Fit (s) | Predict (s) | End-to-end (s) | Evidence |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100,000 | 21.51% | 96.33% | 92.89% | 93.29% | 0.0935 | 4,269 | 0 | 111,418 | 5.6 | 16.5 | 22.1 | legacy: no sample hash |
| 250,000 | 53.79% | 97.62% | 95.13% | 95.47% | 0.0576 | 2,767 | -1,502 | 291,744 | 9.3 | 22.0 | 31.3 | legacy: no sample hash |
| 464,809 | 100.00% | 98.27% | 96.47% | 96.70% | 0.0418 | 2,008 | -2,261 | 702,319 | 14.8 | 38.7 | 53.5 | legacy: no sample hash |

**Evidence boundary.** The three run records are legacy JSON: they contain no sample hash, protocol fingerprint, probability row sums or captured log-loss warning. The fixed split and nested samples above were reconstructed from the published seed and checked locally; see `cases/covertype/results/protocol_audit.md` for hashes, sample relations, count checks and net-error counts. One seed and one holdout; no repeat uncertainty or paired significance estimate. Log loss is a secondary diagnostic, not a calibrated likelihood.

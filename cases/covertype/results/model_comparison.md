| Training rows | TabPFN-4 accuracy | TabPFN-3.5 accuracy | Δ accuracy (v4 − v3.5) | v4 test errors | v3.5 test errors | Net errors (v4 − v3.5) | v4 log loss | v3.5 log loss |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 96.33% | 96.20% | +0.13 pp | 4,269 | 4,421 | -152 | 0.0935 | 0.0939 |
| 250,000 | 97.62% | 97.52% | +0.09 pp | 2,767 | 2,877 | -110 | 0.0576 | 0.0589 |
| 464,809 | 98.27% | 98.16% | +0.11 pp | 2,008 | 2,134 | -126 | 0.0418 | 0.0433 |

**Evidence boundary.** The paired records share the same test-row and training-row counts, and the published seed reconstructs one identical sample hash per size for both models. The legacy JSON does not store that hash or per-row predictions, so the pairing is reconstructed rather than cryptographically proven. Net errors are aggregate accuracy counts, not a fixed/introduced error decomposition. Log loss is a secondary diagnostic: the historical probability row sums and warning payloads were not stored.

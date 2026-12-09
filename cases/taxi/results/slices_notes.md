# Taxi trip duration error

Coverage: 28,000 unique test trips across 7 observed service days (2024-01-25 through 2024-01-31). Geographic scope is the sampled city. Geographic transfer was not evaluated. Counts are observed sample trips, without expansion to citywide totals. Each trip has equal weight in pooled MAE. Service-day rows show descriptive variation. No row bootstrap or confidence interval is used.

Route bands use full training-history counts for each directed pickup/dropoff pair: 0 unseen, 1–9 rare, 10–99 intermediate, 100+ common. These counts describe full-history exposure for every model. n_routes counts distinct test routes before prediction filtering.

slices_models.csv: n_valid is the number of finite predictions. MAE is in minutes. within includes equality and over is strict.

slices_pairs.csv: each comparison retains row IDs with finite predictions from both models. Compare n_paired to n_test for coverage. Positive mae_gain_min means lower candidate MAE on these same rides. better/tied/worse compare absolute errors. improved_ge and worsened_ge count changes of at least the named minutes. entered_within and left_within count crossings of the inclusive absolute-error threshold. Empty slices have zero counts and undefined means.

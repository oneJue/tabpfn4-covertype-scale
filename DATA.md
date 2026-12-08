# Data and evaluation protocol

## NYC Yellow Taxi — at-pickup travel time

Source: [NYC Taxi & Limousine Commission trip records and data dictionaries](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), [January 2024 Yellow Taxi Parquet](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet). The original file is not bundled. Its SHA-256 is `c4d59da7bbc8abaeeeb1727947ee93d9891a71acb42854bd80db1571b2030510`. Row IDs are zero-based positions in this exact file; not passenger identifiers.

**Prediction contract.** When a passenger gives their destination zone at pickup, estimate ride duration in minutes. Inputs are pickup zone, stated destination zone (proxied by recorded drop-off zone), weekday, and sine/cosine of the pickup minute of day. Zone IDs and weekday are declared categorical. The drop-off timestamp is used only to construct the label and enforce the training cutoff. No drop-off time, recorded distance, payment, tip, fare, or test-window aggregate enters the model. The scenario does not cover unknown or changed destinations.

| Step | Rows / rule |
|---|---:|
| Original January file | 2,964,624 |
| Both zones in 1–263 and observed duration in [1, 120] minutes | 2,898,443 |
| Eligible pickups Jan 1–24 | 2,205,923 |
| Exclude journeys unfinished at midnight starting Jan 25 | 598 |
| Full usable training history | **2,205,325** |
| Test pickups Jan 25–31 | 4,000 without replacement per day = **28,000** |

Dates refer to the local service timestamps as stored. Test trips are assigned by pickup date; their labels are evaluated after completion. The duration filter restricts the *evaluation population*, not an eligibility rule a dispatcher can know at pickup. Metrics do not cover very long trips or invalid location records.

A seed-42 permutation of all historical row IDs supplies nested 100k and 1M prefixes. The recent-100k alternative takes the last 100,000 pickups before cutoff (stable original-order tie break). The test RNG is independent of training sampling; the seven service days contribute equally, **not in proportion to citywide trip volume**. Models are frozen over the test period. The route baseline averages duration by directed pickup→drop-off zone on all historical trips and falls back to the global training mean for unseen pairs. Full-history route counts are diagnostics, never model inputs.

[summary.json](results/taxi/summary.json) records filter counts, eligible daily test populations, hashes of ordered row IDs, model settings and timing. `taxi.py prepare` recreates cohort identities from the pinned file. [predictions.csv.gz](results/taxi/predictions.csv.gz) contains the test IDs, true duration, directed route, and actual model outputs so metrics and paired threshold crossings can be recomputed offline. Data-source terms remain applicable; the software license is not a relicensing of the source records.

## UCI Covertype — forest cover classification

[UCI dataset and original citation](https://archive.ics.uci.edu/dataset/31/covertype) · [DOI](https://doi.org/10.24432/C50K5N). 581,012 observations; 54 cartographic features; seven forest cover types. `sklearn.datasets.fetch_covtype()` fetches the data; the raw records are not redistributed. A stratified seed-42 holdout fixes 116,203 test rows. Both versions use the same 100,000, 250,000 and 464,809 training row memberships with four estimators. [Protocol audit](results/protocol_audit.md) distinguishes the **reconstructed** cohort fingerprints from fields actually logged in the original six hosted runs. This is a random within-dataset split, not geographical transfer to a new forest.

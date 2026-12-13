# A5 - Flexible load: classifier vs LEAR price-ranking rule

Same block, baseline, costs and years as run_shifting.py. LEAR rule: N lowest LEAR
point forecasts, gated by a forecast-saving threshold tau tuned on the preceding year
(grid incl. always and never). Values in EUR per MW of block per year. DM: HLN test
on daily loss (= -value); negative = classifier better.

|   test_year |   shift_cost |   days |   clf_threshold |   clf_days_acted |   clf_hours_changed |   clf_value |   lear_tau |   lear_days_acted |   lear_hours_changed |   lear_value |   clf_minus_lear |   DM_clf_vs_lear |   p_clf_vs_lear |
|------------:|-------------:|-------:|----------------:|-----------------:|--------------------:|------------:|-----------:|------------------:|---------------------:|-------------:|-----------------:|-----------------:|----------------:|
|        2022 |            0 |    363 |            0.05 |                8 |                  18 |     118.83  |       -inf |               291 |                  517 |    17242.8   |       -17124     |            7.098 |           0     |
|        2022 |            5 |    363 |            0.05 |                8 |                  18 |      28.83  |          0 |               265 |                  488 |    14703     |       -14674.2   |            6.369 |           0     |
|        2022 |           15 |    363 |            1.01 |                0 |                   0 |       0     |          5 |               158 |                  337 |    10976     |       -10976     |            5.361 |           0     |
|        2023 |            0 |    363 |            0.05 |               43 |                  48 |     407.76  |       -inf |               243 |                  484 |     6717.52  |        -6309.76  |            6.71  |           0     |
|        2023 |            5 |    363 |            0.05 |               43 |                  48 |     167.76  |       -inf |               243 |                  484 |     4297.52  |        -4129.76  |            4.912 |           0     |
|        2023 |           15 |    363 |            1.01 |                0 |                   0 |       0     |          5 |                65 |                  204 |     1969.56  |        -1969.56  |            2.717 |           0.007 |
|        2024 |            0 |    364 |            0.1  |               66 |                  58 |    1188.23  |       -inf |               239 |                  466 |     5962.18  |        -4773.95  |            5.384 |           0     |
|        2024 |            5 |    364 |            0.85 |               39 |                  39 |     762.12  |          5 |               134 |                  331 |     4083.97  |        -3321.85  |            3.974 |           0     |
|        2024 |           15 |    364 |            1.01 |                0 |                   0 |       0     |         20 |                37 |                  109 |     2182.05  |        -2182.05  |            2.789 |           0.006 |
|        2025 |            0 |    363 |            0.1  |              103 |                  50 |     221.018 |       -inf |               208 |                  359 |     3475.71  |        -3254.69  |            5.757 |           0     |
|        2025 |            5 |    363 |            1.01 |                0 |                   0 |       0     |          5 |               115 |                  248 |     2242.53  |        -2242.53  |            4.507 |           0     |
|        2025 |           15 |    363 |            1.01 |                0 |                   0 |       0     |         10 |                46 |                   92 |      811.338 |         -811.338 |            2.579 |           0.01  |


## Negative hours already inside the climatological baseline block (24-h days)

|   test_year |   neg_hours_24h_days |   neg_hours_in_baseline_block |   share_in_baseline_block |
|------------:|---------------------:|------------------------------:|--------------------------:|
|        2022 |                   69 |                            37 |                     0.536 |
|        2023 |                  293 |                           136 |                     0.464 |
|        2024 |                  457 |                           267 |                     0.584 |
|        2025 |                  558 |                           347 |                     0.622 |

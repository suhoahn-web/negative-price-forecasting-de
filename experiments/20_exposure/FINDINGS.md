# A2 - Exposure table (prices only)

Hourly Berlin day-ahead prices (hourly mean of quarter-hours after 1 Oct 2025); runs
taken on the continuous series, so they may cross midnight and year ends. Negative
hours are assigned to their own year, episodes to the year of their first hour.

**Ladder used (regime III):** 2023 >= 4 h, 2024 and 2025 >= 3 h, exactly as in
manuscript/v1/EEG_51_HISTORY.md (BGBl. 2022 I S. 2512, Art. 6 no. 7). This agrees with
the code comment in src/features.py (4 h in 2023, 3 h from 2024).

**Conservative choices.** Rules are applied to the year of the negative hour, not
of the episode start. Regime III is reported only for 2023-2025 and regime IV only
for 2025 (the years they are in force); regimes I and II are also shown for earlier
years as counterfactuals on the same price path (in_force = False).

## Share of negative hours in runs >= k

| group     |   1 |     2 |     3 |     4 |     5 |     6 |
|:----------|----:|------:|------:|------:|------:|------:|
| 2019      |   1 | 0.953 | 0.848 | 0.735 | 0.678 | 0.583 |
| 2019-2022 |   1 | 0.961 | 0.891 | 0.803 | 0.714 | 0.609 |
| 2020      |   1 | 0.943 | 0.903 | 0.822 | 0.728 | 0.644 |
| 2021      |   1 | 0.993 | 0.906 | 0.842 | 0.755 | 0.576 |
| 2022      |   1 | 1     | 0.942 | 0.855 | 0.681 | 0.609 |
| 2023      |   1 | 0.993 | 0.973 | 0.864 | 0.757 | 0.674 |
| 2023-2025 |   1 | 0.987 | 0.956 | 0.875 | 0.797 | 0.654 |
| 2024      |   1 | 0.978 | 0.93  | 0.851 | 0.799 | 0.613 |
| 2025      |   1 | 0.991 | 0.967 | 0.899 | 0.816 | 0.677 |


## Share of episodes with length >= k

| group     |   1 |     2 |     3 |     4 |     5 |     6 |
|:----------|----:|------:|------:|------:|------:|------:|
| 2019      |   1 | 0.796 | 0.571 | 0.408 | 0.347 | 0.265 |
| 2019-2022 |   1 | 0.812 | 0.644 | 0.503 | 0.396 | 0.295 |
| 2020      |   1 | 0.717 | 0.617 | 0.483 | 0.367 | 0.283 |
| 2021      |   1 | 0.962 | 0.731 | 0.615 | 0.5   | 0.308 |
| 2022      |   1 | 1     | 0.857 | 0.714 | 0.5   | 0.429 |
| 2023      |   1 | 0.959 | 0.898 | 0.673 | 0.51  | 0.408 |
| 2023-2025 |   1 | 0.93  | 0.844 | 0.695 | 0.588 | 0.432 |
| 2024      |   1 | 0.889 | 0.767 | 0.633 | 0.567 | 0.378 |
| 2025      |   1 | 0.952 | 0.885 | 0.76  | 0.644 | 0.49  |


## Share of negative hours on which support is suspended

|   year | rule                                    |   run_threshold_h | in_force   |   n_neg_hours |   suspended_hours |   share_suspended |
|-------:|:----------------------------------------|------------------:|:-----------|--------------:|------------------:|------------------:|
|   2019 | I: 2016-20 cohort, >=6h                 |              6    | True       |           211 |            123    |             0.583 |
|   2020 | I: 2016-20 cohort, >=6h                 |              6    | True       |           298 |            192    |             0.644 |
|   2021 | I: 2016-20 cohort, >=6h                 |              6    | True       |           139 |             80    |             0.576 |
|   2021 | II: 2021-22 cohort, >=4h                |              4    | True       |           139 |            117    |             0.842 |
|   2022 | I: 2016-20 cohort, >=6h                 |              6    | True       |            69 |             42    |             0.609 |
|   2022 | II: 2021-22 cohort, >=4h                |              4    | True       |            69 |             59    |             0.855 |
|   2023 | I: 2016-20 cohort, >=6h                 |              6    | True       |           301 |            203    |             0.674 |
|   2023 | II: 2021-22 cohort, >=4h                |              4    | True       |           301 |            260    |             0.864 |
|   2023 | III: 2023-24Feb2025 cohort, ladder      |              4    | True       |           301 |            260    |             0.864 |
|   2024 | I: 2016-20 cohort, >=6h                 |              6    | True       |           457 |            280    |             0.613 |
|   2024 | II: 2021-22 cohort, >=4h                |              4    | True       |           457 |            389    |             0.851 |
|   2024 | III: 2023-24Feb2025 cohort, ladder      |              3    | True       |           457 |            425    |             0.93  |
|   2025 | I: 2016-20 cohort, >=6h                 |              6    | True       |           576 |            390    |             0.677 |
|   2025 | II: 2021-22 cohort, >=4h                |              4    | True       |           576 |            518    |             0.899 |
|   2025 | III: 2023-24Feb2025 cohort, ladder      |              3    | True       |           576 |            557    |             0.967 |
|   2025 | IV: from 25Feb2025 cohort, any negative |              1    | True       |           576 |            576    |             1     |
|   2025 | IV at 15 min, from 2025-10-01           |              0.25 | True       |            51 |             49.75 |             0.975 |


## Quarter-hours from 2025-10-01

Price step in this window: 15 min. Negative quarter-hours: 199 (= 49.75 hours); hours with a negative hourly mean: 51; hours containing at least one negative quarter-hour: 63.
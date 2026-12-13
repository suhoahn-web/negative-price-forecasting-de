# A7 - Duration dependence by start time

Episode-hour panel from run_duration_test.episode_panel (Berlin hours, continuous series).
Day start = first negative hour in 08-16 Berlin (start hour 8..16 inclusive); night start
= all other start hours. Logit exit model, age categorical (1,2,3,4,5+; ref. age 1) vs
constant hazard. LR assumes independent rows; Wald is cluster-robust by episode.

## Conditional continuation probability c(k)

| age   |   all |   day start 08-16 |   night start |
|:------|------:|------------------:|--------------:|
| 1     | 0.885 |             0.926 |         0.78  |
| 2     | 0.867 |             0.859 |         0.894 |
| 3     | 0.811 |             0.782 |         0.895 |
| 4     | 0.828 |             0.807 |         0.882 |
| 5+    | 0.737 |             0.61  |         0.851 |


## Rows at risk

| age   |   all |   day start 08-16 |   night start |
|:------|------:|------------------:|--------------:|
| 1     |   392 |               283 |           109 |
| 2     |   347 |               262 |            85 |
| 3     |   301 |               225 |            76 |
| 4     |   244 |               176 |            68 |
| 5+    |   767 |               364 |           403 |


## Tests: categorical age vs constant hazard

| group           |   n_episodes |   n_obs |   LR_stat |   LR_p |   Wald_cluster_stat |   Wald_cluster_p |
|:----------------|-------------:|--------:|----------:|-------:|--------------------:|-----------------:|
| all             |          392 |    2051 |   49.5248 |  0     |             39.4768 |           0      |
| day start 08-16 |          283 |    1310 |  108.731  |  0     |            123.895  |           0      |
| night start     |          109 |     741 |    7.0547 |  0.133 |              7.046  |           0.1335 |

# A6 step 2 - Capacity-weighted exposure (MWh)

Assumption: within a technology, output is proportional to installed capacity (same
profile for every cohort); cohort shares are month-end MaStR capacity shares. Curtailment
is ignored (actual generation as published). Negative hour = hourly mean price < 0.
Regime IV (from 25 Feb 2025) suspends every negative hour and, from 2025-10-01, every
negative quarter-hour. Pre-2016 plants are never suspended.

## Share of cohort generation in suspended periods (solar on net capacity)

|                                      |     2019 |     2020 |     2021 |     2022 |     2023 |     2024 |   2025 |
|:-------------------------------------|---------:|---------:|---------:|---------:|---------:|---------:|-------:|
| ('solar', '2016-2020')               |   0.0138 |   0.0315 |   0.0175 |   0.0064 |   0.0466 |   0.1095 | 0.1487 |
| ('solar', '2021-2022')               | nan      | nan      |   0.0291 |   0.0102 |   0.0656 |   0.1509 | 0.2157 |
| ('solar', '2023-2025-02-24')         | nan      | nan      | nan      | nan      |   0.0702 |   0.1658 | 0.2353 |
| ('solar', 'from-2025-02-25')         | nan      | nan      | nan      | nan      | nan      | nan      | 0.2179 |
| ('solar', 'pre-2016')                |   0      |   0      |   0      |   0      |   0      |   0      | 0      |
| ('wind_offshore', '2016-2020')       |   0.0183 |   0.0259 |   0.0121 |   0.0063 |   0.0274 |   0.0256 | 0.0303 |
| ('wind_offshore', '2021-2022')       | nan      | nan      | nan      |   0.014  |   0.0355 |   0.0408 | 0.0398 |
| ('wind_offshore', '2023-2025-02-24') | nan      | nan      | nan      | nan      |   0.0417 |   0.0485 | 0.0432 |
| ('wind_offshore', 'from-2025-02-25') | nan      | nan      | nan      | nan      | nan      | nan      | 0      |
| ('wind_offshore', 'pre-2016')        |   0      |   0      |   0      |   0      |   0      |   0      | 0      |
| ('wind_onshore', '2016-2020')        |   0.0339 |   0.0524 |   0.0228 |   0.0105 |   0.0419 |   0.0377 | 0.0612 |
| ('wind_onshore', '2021-2022')        | nan      | nan      |   0.0246 |   0.0174 |   0.0515 |   0.0562 | 0.0707 |
| ('wind_onshore', '2023-2025-02-24')  | nan      | nan      | nan      | nan      |   0.074  |   0.0609 | 0.0744 |
| ('wind_onshore', 'from-2025-02-25')  | nan      | nan      | nan      | nan      | nan      | nan      | 0.0711 |
| ('wind_onshore', 'pre-2016')         |   0      |   0      |   0      |   0      |   0      |   0      | 0      |


## Suspended generation, GWh (solar on net capacity)

|                                      |   2019 |   2020 |   2021 |   2022 |   2023 |   2024 |   2025 |
|:-------------------------------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| ('solar', '2016-2020')               |  100.5 |  342.2 |  207.3 |   81.4 |  503.7 | 1080.6 | 1461.5 |
| ('solar', '2021-2022')               |  nan   |  nan   |   67.4 |   80.9 |  607.4 | 1276.1 | 1816.8 |
| ('solar', '2023-2025-02-24')         |  nan   |  nan   |  nan   |  nan   |  375.3 | 2543   | 5316.5 |
| ('solar', 'from-2025-02-25')         |  nan   |  nan   |  nan   |  nan   |  nan   |  nan   |  734.9 |
| ('solar', 'pre-2016')                |    0   |    0   |    0   |    0   |    0   |    0   |    0   |
| ('wind_offshore', '2016-2020')       |  232.5 |  396.3 |  165.8 |   88.1 |  344.9 |  334.6 |  382   |
| ('wind_offshore', '2021-2022')       |  nan   |  nan   |  nan   |    4.9 |   34   |   40.7 |   38.2 |
| ('wind_offshore', '2023-2025-02-24') |  nan   |  nan   |  nan   |  nan   |   22.4 |   85.6 |  121.1 |
| ('wind_offshore', 'from-2025-02-25') |  nan   |  nan   |  nan   |  nan   |  nan   |  nan   |    0   |
| ('wind_offshore', 'pre-2016')        |    0   |    0   |    0   |    0   |    0   |    0   |    0   |
| ('wind_onshore', '2016-2020')        |  820.5 | 1409.8 |  554.3 |  267.7 | 1211.2 |  995.6 | 1447.9 |
| ('wind_onshore', '2021-2022')        |  nan   |  nan   |   40.6 |   88.2 |  436   |  435   |  489.9 |
| ('wind_onshore', '2023-2025-02-24')  |  nan   |  nan   |  nan   |  nan   |  260   |  553   |  879.6 |
| ('wind_onshore', 'from-2025-02-25')  |  nan   |  nan   |  nan   |  nan   |  nan   |  nan   |  244.5 |
| ('wind_onshore', 'pre-2016')         |    0   |    0   |    0   |    0   |    0   |    0   |    0   |


## Same, applying the statutory size exemptions (units below the threshold keep support)

Thresholds: 2016-20 wind < 3 MW, others < 500 kW; 2021-22 < 500 kW; 2023 ladder < 400 kW;
2025 < 100 kW (smart-meter condition unobservable, treated as exempt). Solar tested on
Bruttoleistung, wind on Nettonennleistung; sec. 24 aggregation not modelled.

|                                      |     2019 |     2020 |     2021 |     2022 |     2023 |     2024 |   2025 |
|:-------------------------------------|---------:|---------:|---------:|---------:|---------:|---------:|-------:|
| ('solar', '2016-2020')               |   0.0063 |   0.0138 |   0.0077 |   0.0028 |   0.0206 |   0.0483 | 0.0656 |
| ('solar', '2021-2022')               | nan      | nan      |   0.013  |   0.0047 |   0.0292 |   0.0672 | 0.0961 |
| ('solar', '2023-2025-02-24')         | nan      | nan      | nan      | nan      |   0.0221 |   0.0607 | 0.0948 |
| ('solar', 'from-2025-02-25')         | nan      | nan      | nan      | nan      | nan      | nan      | 0.1229 |
| ('solar', 'pre-2016')                |   0      |   0      |   0      |   0      |   0      |   0      | 0      |
| ('wind_offshore', '2016-2020')       |   0.0183 |   0.0259 |   0.0121 |   0.0063 |   0.0274 |   0.0256 | 0.0303 |
| ('wind_offshore', '2021-2022')       | nan      | nan      | nan      |   0.014  |   0.0355 |   0.0408 | 0.0398 |
| ('wind_offshore', '2023-2025-02-24') | nan      | nan      | nan      | nan      |   0.0417 |   0.0485 | 0.0432 |
| ('wind_offshore', 'from-2025-02-25') | nan      | nan      | nan      | nan      | nan      | nan      | 0      |
| ('wind_offshore', 'pre-2016')        |   0      |   0      |   0      |   0      |   0      |   0      | 0      |
| ('wind_onshore', '2016-2020')        |   0.0251 |   0.0395 |   0.0174 |   0.008  |   0.0319 |   0.0287 | 0.0466 |
| ('wind_onshore', '2021-2022')        | nan      | nan      |   0.0246 |   0.0174 |   0.0515 |   0.0562 | 0.0706 |
| ('wind_onshore', '2023-2025-02-24')  | nan      | nan      | nan      | nan      |   0.074  |   0.0609 | 0.0744 |
| ('wind_onshore', 'from-2025-02-25')  | nan      | nan      | nan      | nan      | nan      | nan      | 0.0711 |
| ('wind_onshore', 'pre-2016')         |   0      |   0      |   0      |   0      |   0      |   0      | 0      |


## Share of cohort generation in negative hours

|                                      |     2019 |     2020 |     2021 |     2022 |     2023 |     2024 |   2025 |
|:-------------------------------------|---------:|---------:|---------:|---------:|---------:|---------:|-------:|
| ('solar', '2016-2020')               |   0.0314 |   0.0625 |   0.0422 |   0.0161 |   0.0827 |   0.1828 | 0.2435 |
| ('solar', '2021-2022')               | nan      | nan      |   0.0357 |   0.0146 |   0.0827 |   0.1828 | 0.2435 |
| ('solar', '2023-2025-02-24')         | nan      | nan      | nan      | nan      |   0.0856 |   0.183  | 0.2437 |
| ('solar', 'from-2025-02-25')         | nan      | nan      | nan      | nan      | nan      | nan      | 0.218  |
| ('solar', 'pre-2016')                |   0.0318 |   0.0651 |   0.0422 |   0.0161 |   0.0827 |   0.1828 | 0.2435 |
| ('wind_offshore', '2016-2020')       |   0.0343 |   0.0441 |   0.0227 |   0.0114 |   0.0405 |   0.0461 | 0.0448 |
| ('wind_offshore', '2021-2022')       | nan      | nan      | nan      |   0.014  |   0.0405 |   0.0461 | 0.0448 |
| ('wind_offshore', '2023-2025-02-24') | nan      | nan      | nan      | nan      |   0.0477 |   0.0512 | 0.0448 |
| ('wind_offshore', 'from-2025-02-25') | nan      | nan      | nan      | nan      | nan      | nan      | 0      |
| ('wind_offshore', 'pre-2016')        |   0.035  |   0.0442 |   0.0227 |   0.0114 |   0.0405 |   0.0461 | 0.0448 |
| ('wind_onshore', '2016-2020')        |   0.0567 |   0.0748 |   0.0374 |   0.0165 |   0.0572 |   0.0629 | 0.0767 |
| ('wind_onshore', '2021-2022')        | nan      | nan      |   0.0302 |   0.0189 |   0.0572 |   0.0629 | 0.0767 |
| ('wind_onshore', '2023-2025-02-24')  | nan      | nan      | nan      | nan      |   0.081  |   0.0637 | 0.0769 |
| ('wind_onshore', 'from-2025-02-25')  | nan      | nan      | nan      | nan      | nan      | nan      | 0.0718 |
| ('wind_onshore', 'pre-2016')         |   0.0569 |   0.0752 |   0.0374 |   0.0164 |   0.057  |   0.0628 | 0.0767 |


## Solar suspended GWh: gross vs net capacity shares

|                           |   gross |    net |
|:--------------------------|--------:|-------:|
| ('2016-2020', 2019)       |   103   |  100.5 |
| ('2016-2020', 2020)       |   350.4 |  342.2 |
| ('2016-2020', 2021)       |   211.7 |  207.3 |
| ('2016-2020', 2022)       |    82.9 |   81.4 |
| ('2016-2020', 2023)       |   510   |  503.7 |
| ('2016-2020', 2024)       |  1086.3 | 1080.6 |
| ('2016-2020', 2025)       |  1461   | 1461.5 |
| ('2021-2022', 2021)       |    69.5 |   67.4 |
| ('2021-2022', 2022)       |    83.3 |   80.9 |
| ('2021-2022', 2023)       |   623.9 |  607.4 |
| ('2021-2022', 2024)       |  1301.4 | 1276.1 |
| ('2021-2022', 2025)       |  1842.6 | 1816.8 |
| ('2023-2025-02-24', 2023) |   384.8 |  375.3 |
| ('2023-2025-02-24', 2024) |  2618.3 | 2543   |
| ('2023-2025-02-24', 2025) |  5448.4 | 5316.5 |
| ('from-2025-02-25', 2025) |   765.9 |  734.9 |
| ('pre-2016', 2019)        |     0   |    0   |
| ('pre-2016', 2020)        |     0   |    0   |
| ('pre-2016', 2021)        |     0   |    0   |
| ('pre-2016', 2022)        |     0   |    0   |
| ('pre-2016', 2023)        |     0   |    0   |
| ('pre-2016', 2024)        |     0   |    0   |
| ('pre-2016', 2025)        |     0   |    0   |

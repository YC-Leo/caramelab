# Speed and memory benchmarks (0.1.0)

CPU only, measured on one laptop. Each measurement ran in a fresh Python process; times are wall-clock.

## Findings

* **Crepe is cheap:** about 4 ms to fit and 7 ms to forecast 48 h for one series with 2 years of history; 10,000 such series in 29 s on 9 worker processes.
* **Affogato costs about 1.1 s per series** (2 years of history, 7-day forecast, one performance core), split about evenly between fit (0.5 s) and predict (0.6 s). Below about 150 days of history it returns only the fallback, so its short-history timings are not model cost. 10,000 series took 32 min on 9 worker processes (about 4.8 core-hours, as 6 of the 10 cores are slower efficiency cores). Time grows roughly linearly with history: 1 year of history halves it.
* **Memory per series is small:** a fitted model adds 3 to 21 MB to its process; a worker process peaks at about 330 MB (Affogato) or 260 MB (Crepe), mostly numpy, pandas and scikit-learn themselves.
* **The main process holds the whole long table:** for 1,000 series of 2 years, `forecast_many` peaks at 2.8 GB; passing the series in chunks of 250 cuts that to 1.1 GB at the same speed. For 10,000 series, use chunks (4.4 GB peak with chunks of 1,000) or one Spark group per series.
* **Incremental use is fast:** `update()` with one new day takes 5 to 9 ms; Affogato refits its regressions only on its schedule (every 3 months), not on every update. A saved model is 7 to 73 KB.
* **Fallbacks in the batch runs come from the data,** not the models: 58 of the 465 real zones have no activity at all and 189 average under 1 trip per hour; those get the 7-day-average fallback (12 to 19 % of forecast hours from 1,000 series up). With 100 series (the busiest zones) every hour came from the models.
* **Parallel speed-up is about 4.6x on 9 workers** for Affogato (performance + efficiency cores). Process start-up makes parallel runs slower than serial below roughly 50 series for Crepe.

## Setup

* **cpu:** Apple M5
* **cores:** 10 (4 performance + 6 efficiency)
* **memory:** 32 GB
* **os:** macOS 26.7.3
* **python:** 3.13.5
* **libs:** numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0
* **Threads:** one BLAS/OpenMP thread per process (`OMP_NUM_THREADS=1` and equivalents). Parallel runs use `forecast_many(n_jobs=9)`, i.e. that many worker processes.
* **Data:** real hourly NYC Citi Bike (200 zones) and taxi (265 zones) counts, 2024 to 2025. Runs with more than 465 series reuse the real series, each copy scaled by a factor between 0.9 and 1.1. Runtime depends on the history length and gaps, not the values, so this measures cost, not accuracy.
* **Single-series timings** are the median of 5 calls for `predict`; `fit`, `update`, `save` and `load` are one call each. Memory is the peak resident set size of the process; "model memory" is that peak minus the peak after the data was loaded.

## Import

| model    |   numpy + pandas (+ scikit-learn) import, s |   package import, s |   process memory after import, MB |
|:---------|--------------------------------------------:|--------------------:|----------------------------------:|
| Affogato |                                        0.62 |               0.001 |                               181 |
| Crepe    |                                        0.16 |               0.003 |                               101 |

## One series

| model    |   history_days |   fit_s |   update_s |   save_s |   load_s |   state_kb |   model_mb |   peak_rss_mb |   predict_24h_s | ok_24h   |   predict_48h_s | ok_48h   |   predict_72h_s | ok_72h   |   predict_168h_s | ok_168h   |
|:---------|---------------:|--------:|-----------:|---------:|---------:|-----------:|-----------:|--------------:|----------------:|:---------|----------------:|:---------|----------------:|:---------|-----------------:|:----------|
| Affogato |             60 |   0.009 |      0.004 |    0.001 |    0.007 |          7 |        4.5 |           195 |           0.007 | 0/24     |           0.007 | 0/48     |           0.008 | 0/72     |            0.011 | 0/168     |
| Affogato |            120 |   0.035 |      0.005 |    0.003 |    0.034 |         13 |        5.3 |           196 |           0.01  | 0/24     |           0.015 | 0/48     |           0.019 | 0/72     |            0.037 | 0/168     |
| Affogato |            180 |   0.077 |      0.005 |    0.002 |    0.073 |         19 |        5.1 |           195 |           0.016 | 24/24    |           0.025 | 48/48    |           0.035 | 72/72    |            0.073 | 168/168   |
| Affogato |            365 |   0.215 |      0.006 |    0.005 |    0.216 |         37 |        7.7 |           198 |           0.038 | 24/24    |           0.071 | 48/48    |           0.102 | 72/72    |            0.231 | 168/168   |
| Affogato |            730 |   0.509 |      0.009 |    0.009 |    0.509 |         73 |       16.6 |           206 |           0.087 | 24/24    |           0.169 | 48/48    |           0.248 | 72/72    |            0.573 | 168/168   |
| Crepe    |             60 |   0.003 |      0.002 |    0.001 |    0.002 |          7 |        2.7 |           114 |           0.003 | 24/24    |           0.003 | 48/48    |                 | nan      |                  | nan       |
| Crepe    |            120 |   0.003 |      0.003 |    0.002 |    0.002 |         13 |        4   |           114 |           0.003 | 24/24    |           0.003 | 48/48    |                 | nan      |                  | nan       |
| Crepe    |            180 |   0.003 |      0.003 |    0.002 |    0.002 |         19 |        3.6 |           115 |           0.003 | 24/24    |           0.004 | 48/48    |                 | nan      |                  | nan       |
| Crepe    |            365 |   0.004 |      0.004 |    0.005 |    0.003 |         37 |        8   |           119 |           0.005 | 24/24    |           0.005 | 48/48    |                 | nan      |                  | nan       |
| Crepe    |            730 |   0.004 |      0.005 |    0.009 |    0.003 |         73 |       21   |           132 |           0.007 | 24/24    |           0.007 | 48/48    |                 | nan      |                  | nan       |

`ok_<h>h`: hours of the forecast produced by the model itself; the rest are the 7-day-average fallback (not enough history yet). `state_kb`: size of the saved model directory (JSON + compressed arrays, no pickle). Loading a Affogato model refits it from the saved history, so `load_s` is about one `fit_s`.

## Many series

| model    |     n |   days |   horizon |   n_jobs |   chunk |          rows |   load_prepare_s |   forecast_s |   series_per_s |   ms_per_series_core |   rss_after_data_mb |   rss_mb |   rss_children_max_mb |   errors |   ok_share |   fallback_share |
|:---------|------:|-------:|----------:|---------:|--------:|--------------:|-----------------:|-------------:|---------------:|---------------------:|--------------------:|---------:|----------------------:|---------:|-----------:|-----------------:|
| Crepe    |     1 |    730 |        48 |        1 |       1 | 17520         |              0   |          0   |           84   |                   12 |                 111 |      118 |                     0 |        0 |      1     |            0     |
| Crepe    |   100 |    730 |        48 |        1 |     100 |     1.752e+06 |              0.1 |          1   |           96.3 |                   10 |                 147 |      374 |                     0 |        0 |      1     |            0     |
| Crepe    |   100 |    730 |        48 |        9 |     100 |     1.752e+06 |              0.1 |          0.6 |          154.9 |                   58 |                 153 |      396 |                   161 |        0 |      1     |            0     |
| Crepe    |  1000 |    730 |        48 |        9 |    1000 |     1.752e+07 |              0.3 |          3   |          334.4 |                   27 |                 360 |     2683 |                   254 |        0 |      0.884 |            0.116 |
| Crepe    |  1000 |    730 |        48 |        9 |     250 |     1.752e+07 |              0.3 |          4.1 |          245.9 |                   37 |                 348 |     1066 |                   182 |        0 |      0.884 |            0.116 |
| Crepe    | 10000 |    730 |        48 |        9 |    1000 |     1.752e+08 |              2.1 |         29.2 |          342.2 |                   26 |                1628 |     4254 |                   257 |        0 |      0.878 |            0.122 |
| Crepe    |  1000 |    365 |        48 |        9 |    1000 |     8.76e+06  |              0.2 |          2.2 |          454.3 |                   20 |                 248 |     1559 |                   194 |        0 |      0.882 |            0.118 |
| Affogato |     1 |    730 |       168 |        1 |       1 | 17520         |              0   |          1.1 |            0.9 |                 1127 |                 189 |      200 |                     0 |        0 |      1     |            0     |
| Affogato |   100 |    730 |       168 |        1 |     100 |     1.752e+06 |              0.1 |        114.2 |            0.9 |                 1142 |                 232 |      462 |                     0 |        0 |      1     |            0     |
| Affogato |   100 |    730 |       168 |        9 |     100 |     1.752e+06 |              0.1 |         22.8 |            4.4 |                 2051 |                 232 |      466 |                   225 |        0 |      1     |            0     |
| Affogato |  1000 |    730 |       168 |        9 |    1000 |     1.752e+07 |              0.3 |        191.8 |            5.2 |                 1726 |                 417 |     2808 |                   328 |        0 |      0.818 |            0.182 |
| Affogato |  1000 |    730 |       168 |        9 |     250 |     1.752e+07 |              0.4 |        182.9 |            5.5 |                 1646 |                 433 |     1148 |                   248 |        0 |      0.818 |            0.182 |
| Affogato | 10000 |    730 |       168 |        9 |    1000 |     1.752e+08 |              2.2 |       1906.8 |            5.2 |                 1716 |                1691 |     4379 |                   333 |        0 |      0.809 |            0.191 |
| Affogato |  1000 |    365 |       168 |        9 |    1000 |     8.76e+06  |              0.4 |         82.5 |           12.1 |                  743 |                 320 |     1622 |                   278 |        0 |      0.818 |            0.182 |

`forecast_s` is fit + forecast of every series (`forecast_many`), excluding data loading and building the long table (`load_prepare_s`). `ms_per_series_core`: forecast_s x workers / series. `rss_mb`: peak memory of the main process; `rss_children_max_mb`: the largest worker. `chunk`: series passed to one `forecast_many` call. `fallback_share`: share of forecast hours from the fallback (series too short or too sparse).

![benchmarks](benchmarks.png)

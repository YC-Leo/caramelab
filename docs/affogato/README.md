# Affogato

**Factorised magnitude–shape forecasting for non-negative hourly series, 1 to 7 days ahead.**

Affogato splits each future day into two questions and answers them separately:

1. **How much in total?** A ridge regression per lead day, fitted on the series' own recent history.
2. **How is that total spread over the 24 hours?** An average of the most similar past days.

It then corrects each lead with the errors it made recently at that same lead. It runs on a CPU, has no neural
network and no pretrained model, and each series is learned on its own.

> **Status: 0.1.0 beta.** The interface may still change before 1.0.

## When to use it

- Hourly counts or volumes that are **non-negative and add up meaningfully over a day**: trips, arrivals, visits,
  requests, sensor counts.
- Forecasts **1 to 7 days ahead**, issued once a day for whole days.
- You want a **fast, explainable** model per series, and at least a few months of history.

It is not designed for: sub-hourly or daily-only data (only hourly data is supported in 0.1.0), series that can be
negative, or intra-day re-forecasting.

## Installation

```bash
pip install caramelab
```

Requires Python 3.10 or newer, NumPy ≥ 1.24.4, pandas ≥ 1.5 and scikit-learn ≥ 1.2. No GPU, no compiled extensions.

## Quick start

```python
import pandas as pd
from caramelab.affogato import Affogato

# y: a pandas Series of hourly values with a DatetimeIndex (naive or time-zone aware)
model = Affogato()                     # preset="default"
model.fit(y)                             # estimates the regression coefficients, stores the history

fc = model.predict(horizon=168)          # the next 7 whole days, one row per hour
fc.head(2)
#                      forecast  lead_day issue_date status
# timestamp
# 2025-10-13 00:00:00      12.4         1 2025-10-12     ok
# 2025-10-13 01:00:00       7.9         1 2025-10-12     ok

q = model.predict_quantiles(horizon=72)  # 10 / 50 / 90 % values, per day-part
pk = model.predict_peak(horizon=168)     # the hour of the daily maximum of each forecast day

model.update(y_new)                      # add newly observed hours; refits on schedule
model.save("my_model")                   # JSON + NumPy files, no pickle
model = Affogato.load("my_model")
```

Many independent series in one long table:

```python
from caramelab.affogato import forecast_many
fc = forecast_many(df, horizon=168, id_col="zone", time_col="timestamp", value_col="trips")
```

## Forecast horizons and history

| | Value |
|---|---|
| Supported horizons | 24, 48, …, 168 hours (whole days, issued after the last complete day) |
| Resolution | hourly only |
| Daylight saving | with time-zone-aware input, 23 rows on the day clocks go forward; on the day they go back the repeated hour is one row holding the sum of both |
| Minimum history | about 150 days before the model serves leads 1–4 and about 180 days for all 7 (`short_history`: about 120 days); earlier days are served by the fallback |
| Recommended history | 1 year or more (each refit uses the last 365 days) |
| Refit schedule | every 3 months of new data (`refit_months`) |

Days the model cannot forecast (too little history, missing recent days) are filled by a simple persistence
ensemble (the average of the last 7 days at the same hour) and marked `status="fallback"`, so you always know
which rows came from the model.

## Presets

Presets are named for what they do. Every setting can also be overridden individually
(`Affogato(preset="default", n_analogues=10)`).

| Preset | What it does | Evidence on the tested NYC data |
|---|---|---|
| `default` | Error correction kept for all 7 days; shape from similar past days only; no annual terms; residual half-life 14 days. | Best overall: lowest daily-total error at days 3 to 7 on both NYC Citi Bike and NYC taxi, and the recommended setting for any horizon. |
| `smooth_profile` | Corrected regression for days 1–2, then a smoothed recent profile for days 3–7; annual terms on. | Slightly better than `default` 1–2 days ahead on Citi Bike; clearly worse from day 3 on both datasets. Use only for 1–2 day forecasts of slowly changing series. |
| `short_history` | `default` with monthly refits and a minimum of 20 training days. | **Experimental.** For series with about 3 months of history. It has not been shown to beat simple persistence reliably. |

## How well does it work?

Evaluated on the public **NYC Citi Bike** (140 zones) and **NYC yellow taxi** (165 zones) hourly demand data from
Traffic-Demand-Bench, issuing a forecast every day from July to December 2025, using only data available at the issue
time. Error is the absolute error of the daily total, divided by the zone's largest hourly value before 1 July 2024,
averaged over days and then over zones (lower is better). The table comes from a separate evaluation harness; the row
marked *released 0.1.0* re-runs the released package with the same protocol.

| Daily-total error | 1 day ahead | 2 days | 3 days | 7 days |
|---|---|---|---|---|
| **Citi Bike — Affogato `default`** | **0.542** | **0.604** | **0.636** | **0.646** |
| Citi Bike — persistence ensemble (last 7 days) | 0.686 | 0.713 | 0.732 | 0.776 |
| Citi Bike — same day last week | 0.752 | 0.752 | 0.752 | 0.752 |
| **Taxi — Affogato `default`** | **0.888** | **1.010** | **1.058** | **1.106** |
| Taxi — persistence ensemble | 1.293 | 1.340 | 1.373 | 1.457 |
| Taxi — same day last week | 1.226 | 1.226 | 1.226 | 1.226 |
| Taxi — Affogato `default`, *released 0.1.0* | 0.889 | 1.018 | 1.061 | 1.086 |

Affogato beat both baselines at every lead from 1 to 7 days on both datasets (paired zone bootstrap, 95 %
intervals excluding zero), and its 7-day error stayed within 1.3× its 1-day error.

Caveats: these periods were also inspected during development, so they are not an untouched test; and the
baselines here are simple ones, not published state-of-the-art models.

**How these numbers were produced.**

- **Data:** Traffic-Demand-Bench monthly arrays, channel 0, taxi half-hours summed to hours (as in
  [`nyc_helper.py`](https://github.com/YC-Leo/caramelab/blob/main/docs/crepe/nyc_helper.py)), from 2021-01-01. The
  source has no taxi data for September 2023; those days stay missing.
- **Zones:** every zone whose mean hourly value from July to December 2025 is at least 1: 165 taxi zones and 140
  Citi Bike zones. This rule looks at the test period itself.
- **Forecasts:** each zone is fitted with default settings on all data before 2025-07-01. Then, for every day from
  2025-07-01 to 2025-12-31, a 7-day forecast is issued from the data through the previous day, and that day is
  revealed with `update()`.
- **Error:** |forecast daily total − actual daily total| divided by the zone's largest hourly value on
  complete days before 2024-07-01, averaged over forecast days, then over zones. Intervals come from a paired
  bootstrap over zones.
- **Scored days:** every forecast is scored on all 7 of its days; the forecasts issued at the end of December are
  scored against actual data through 6 January 2026. A forecast day is left out only if any of its 24 actual hours
  is missing.
- **Code:** the tables and the other figures on this page were computed with a separate evaluation
  harness that is not part of the package. The *released 0.1.0* rows come from a second run of the same protocol
  on all 165 taxi zones, with code whose forecasts the 0.1.0 package reproduces bit for bit (checked on 21 zones,
  18 of them sampled at random from the other 162). Citi Bike was not re-run.

<details>
<summary>Zone ids (array index in the source data)</summary>

Taxi (165): 3, 6, 9, 11, 12, 13, 16, 17, 21, 23, 24, 25, 27, 32, 33, 34, 35, 36, 38, 39, 40, 41, 42, 44, 46, 47, 48, 49, 50, 51, 54, 55, 60, 61, 62, 64, 65, 67, 68, 69, 70, 71, 73, 74, 75, 76, 77, 78, 79, 81, 82, 84, 85, 86, 87, 88, 89, 90, 91, 92, 94, 96, 99, 105, 106, 111, 112, 113, 115, 116, 118, 124, 126, 128, 129, 131, 132, 133, 136, 137, 139, 140, 141, 142, 143, 144, 145, 147, 150, 151, 154, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 176, 178, 180, 181, 185, 187, 188, 190, 192, 194, 195, 196, 197, 204, 208, 209, 210, 211, 212, 214, 215, 216, 217, 218, 219, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 240, 242, 243, 245, 246, 247, 248, 249, 253, 254, 255, 257, 259, 260, 261, 262, 263

Citi Bike (140): 0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 51, 52, 53, 54, 56, 57, 59, 61, 62, 63, 64, 65, 66, 67, 68, 69, 71, 72, 73, 74, 75, 77, 78, 79, 81, 82, 83, 84, 85, 86, 87, 88, 89, 91, 92, 93, 94, 95, 96, 98, 99, 102, 103, 104, 105, 106, 107, 108, 109, 113, 114, 115, 116, 117, 118, 119, 123, 124, 125, 126, 127, 128, 129, 134, 135, 137, 138, 144, 145, 146, 147, 148, 149, 155, 156, 157, 158, 159, 165, 166, 167, 168, 169, 176, 177, 178, 179, 186, 187, 188, 189, 197, 198, 199

</details>

## External inputs (optional)

Weather forecasts, holidays and other external variables can enter the daily-total regression. Without them the
model is unchanged.

```python
model = Affogato().fit(
    y,
    holidays=holiday_dates,                         # past and future dates; adds a calendar block
    exog=weather_observed,                          # hourly, indexed by timestamp, one column per variable
    exog_forecasts=weather_forecasts,               # columns issued_at, timestamp, one per variable
    exog_variables=["temperature_2m", "relative_humidity_2m", "precipitation"],
)
forecast = model.predict(168)                       # status 'ok_exog_missing' where an input was not available
model.predict(168, exog_forecasts=todays_issue)     # latest issued forecasts, for this call only
model.exog_diagnostics(168)                         # per lead day and input: relevance, used, effect (coefficient size)
```

- **How:** the inputs form a separate block in the daily ridge regression, with its own penalty (`exog_alpha`,
  default 200). A continuous variable is left out of a refit when its day-to-day changes do not track the daily
  total's (absolute Spearman correlation below `exog_min_rho` = 0.1). Days and hours are reconciled exactly as without
  inputs.
- **No look-ahead:** a forecast issued at the end of day d uses observations up to day d. It also uses only the
  forecasts with `issued_at` on or before d, taking the latest issue for each hour. Future observations are never
  used.
- **Missing inputs:** a day without an eligible forecast uses the training mean (neutral) and is flagged
  `ok_exog_missing`. With fewer than `min_train_rows` training days that have inputs, the refit uses native
  features only.
- **Variable types:** `continuous` (level, change and piecewise-linear terms), `binary`, `categorical` and
  `cyclical`. Variables known exactly in advance can be declared `source="known"`. Only continuous weather variables
  and the holiday calendar were validated on real data.
- **NYC Citi Bike and taxi zones (168 series)**, with weather forecasts as they were issued:

  | Lead day | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
  |---|---|---|---|---|---|---|---|
  | Daily-total error reduction | 10.8 % | 15.0 % | 14.0 % | 12.1 % | 10.8 % | 9.4 % | 6.5 % |

  - The intervals from a block bootstrap over time were above zero at every lead, and 93–100 % of zones improved.
  - Hourly RMSE improved by 3–5 %, and peak timing was unchanged.
  - The test period had been examined once before, so treat these numbers as indicative.
- **Weekly variation:** gains are an average. Inputs made the day-ahead error worse in 7 of 38 test weeks (by up to
  13 %).
- **Robustness:** with doubled forecast errors the gain was still 4–13 %. With 30 % of forecast days missing it was
  1–6 %. Adding an irrelevant variable cost 0.0–0.3 % on the test period and up to 1.2 % on validation, so supply
  only variables you expect to matter, and check `exog_diagnostics()`.
- **Cost:** fit plus first forecast is about 1.4 times slower.

## Target resolution (optional)

Count data (trips, arrivals) and counters that record fixed increments can get forecasts on that grid. This is not
rounding of each hour: rounding a flat 0.6 per hour gives 24 instead of 14.4 per day (+67 %), and anything below 0.5
per hour disappears.

```python
model = Affogato(target_resolution=1).fit(y)     # or 0.1, 0.001, ... or "auto" (from the last 7 days)
forecast = model.predict(168)
forecast["forecast"]             # whole units, float64 by default
forecast["forecast_continuous"]  # the unconstrained forecast (the expected value), unchanged
Affogato(target_resolution=1, output_dtype="Int64")   # integer column, only for integer increments
Affogato(target_resolution=1, upper_bound=40)         # hard bounds on every hourly value (lower_bound=0 default)
```

- **How:** each day's whole-unit total comes from rounding the running total over the forecast days
  (`resolution_reconcile="horizon"`, default), so rounding errors never accumulate and the first days are the same
  whatever horizon you request. The day's units are then allocated to its hours with the smallest squared distortion
  of the magnitude x shape profile, within the bounds. Day-part totals, quantiles (on the grid, in order) and peak
  times are recomputed from the allocated hours.
- **`"auto"`** looks only at the most recent week of observations, at `fit` and again at every `update`: values such
  as 1.0, 2.0, 11.0 give whole units even when stored as floats. A quiet week (fewer than 10 non-zero values) keeps
  the increment found before; at `fit` it leaves the forecast continuous.
- **Priority when not everything can hold:** grid and bounds first, then the day total (clipped to what the bounds
  allow), then the running total.
- **NYC Citi Bike and taxi zones**, test period:
  - Day totals stay within one unit of the continuous forecast; rounding each hour misses by up to 6.2 trips a day.
  - Daily-total error +0.0 % (rounding each hour: +0.1 % bike, +0.7 % taxi). Hourly MAE 0.3-1.5 % lower, hourly RMSE
    0.2-1.3 % higher (the continuous forecast is the squared-error optimum). Peak hour unchanged.
  - Quiet hours become zeros: the share of zero hours predicted correctly (F1) rises from 0.03-0.05 to 0.23-0.29.
- **Off by default.** Without `target_resolution` the output and its columns are unchanged.

## Annual memory (optional, off by default)

`annual_memory='auto'` lets the model use the same time last year, but only where that has helped this series.
At each full refit the model replays the last 365 days with and without two separate year-ago components and keeps
a component only when it passes fixed gates; otherwise the native model serves, unchanged.

| Component | What it does | Gate to be used |
|---|---|---|
| Shape template | blends the hourly profile with the same weekday ±2 weeks one and two years ago | hourly MAE better by ≥ 1%, daily total no worse than 0.5%, peak hit no worse than 2 points, better in ≥ 3 of 4 quarters |
| Magnitude | blends the daily total with the year-ago level, scaled by this year's growth | daily-total error better by ≥ 3%, same guards |

Weights come from a small grid (0.15, 0.3, 0.5), per lead group (days 1-2 and 3-7), halved when only 3 of 4
quarters improve. Forecast days without enough year-ago data are served by the native model exactly, including its
error correction and intervals. `annual_report()` shows every candidate tried and why it was kept or rejected;
the choice is stored with `save()` and re-checked after `annual_reestablish_months` (12). `'force'` uses fixed
weights that you choose (`annual_magnitude_weight`, `annual_shape_weight`). Cannot be combined with `use_season`.

Evidence (60 NYC zones, rolling daily forecasts through 2025, weights chosen on 2024 only): the shape template
improved hourly MAE by 0.3% (days 1-2) and 1.0% (days 3-7) and the peak-hour hit by 0.3 and 0.6 points, with no
change in daily totals. That is below the bar set in advance for a default change (a daily-total gain), so the
option stays off by default. The magnitude component did not help NYC zones: forced at 0.15 it made days 1-2 about
2% worse, and the selection rarely accepted it. Fitting with `'auto'` adds about 10 to 20 s per series and refit (the replay; 2 to 4 years of hourly history).
The selection compares the models without external inputs; with inputs, the chosen weights are applied to the
input-aware model.

## Series summary and forecast diagnostics (optional)

`describe_series(as_of=None, horizon=None, entity_id=None, run_id=None)` returns one row describing the series and
the fitted model: data quality, level and trend, daily shape and its recurrence at 1, 7, 28 and 364-366 days, peak
timing, weekly and yearly patterns, simple predictability measures, the error a same-weekday-last-week or
same-day-last-year forecast would have made, the regression state, the annual-memory choice and, with a horizon,
a summary of the forecast. `forecast_diagnostics(horizon)` gives, per forecast day, the regression total, the
residual correction, the hourly shape (peak hour, peak share, entropy), whether the annual engine served it and the
interval width. Both are read-only: forecasts are identical with or without them.

`predict_bundle(horizon, ...)` returns the forecast, the per-day diagnostics and the summary row from one forecast
computation, as a named tuple `ForecastBundle(forecast, diagnostics, summary)`: the same results as calling
`predict`, `forecast_diagnostics` and `describe_series(horizon=...)` separately (it accepts the same external inputs
and the keywords `entity_id`, `run_id`, `additive`).

`forecast_many(..., enable_entity_summary=True)` returns `(forecasts, summary)`, one row per series including
failed ones (status and reason). `affogato.summary.data_dictionary()` explains every column; `ddl()` and
`to_json()` give a typed schema and JSON records for distributed jobs. Only history before `as_of` is used. In the
2025 NYC test, shape-based columns (`shape_variability_90`, `pred_shape_volatility_7`, `shape_recur_lag7`) ranked
which zones would have large errors much better than the variability of daily totals. They are descriptive, not
probabilities (`error_risk_probability` stays empty).

## Known limitations

- Hourly data only. Day boundaries follow the local calendar of the timestamps.
- External inputs are optional (see above). Only continuous weather variables and holidays were validated on real
  data. An irrelevant variable can cost a little accuracy, so check `exog_diagnostics()`.
- Quantiles are empirical errors of recent forecasts per day-part. They aim for, but are not guaranteed to reach,
  their nominal coverage, especially after abrupt changes.
- Abrupt level changes are absorbed over a few weeks through the error correction and the next refit.

## Documentation

[`guide.md`](guide.md) explains how Affogato works and how to get the best forecasts from it. [`guide.ipynb`](https://github.com/YC-Leo/caramelab/blob/main/docs/affogato/guide.ipynb) is the same guide as an executed notebook, with worked examples on public NYC Citi Bike and taxi data (downloaded by [`nyc_helper.py`](https://github.com/YC-Leo/caramelab/blob/main/docs/affogato/nyc_helper.py)).

## License and citation

Apache License 2.0. Affogato is provided as is, without warranty; see the [disclaimer](https://github.com/YC-Leo/caramelab#disclaimer) before relying on its forecasts. If you use Affogato in published work, please cite it using [`CITATION.cff`](https://github.com/YC-Leo/caramelab/blob/main/CITATION.cff).

# Crepe

**Multiresolution continuation retrieval for non-negative hourly series, 1 to 7 days ahead.**

Crepe forecasts tomorrow by asking: *when did the recent past look like this before, and what happened
next?* It describes the last days at more than one time scale, finds the past days whose lead-up was most
similar, and averages what followed them. A separate vote among similar days predicts the hour of the daily peak.

There is no regression to fit and no neural network. "Fitting" builds the library of past days the model searches.
Each series is handled on its own, on a CPU.

> **Status: 0.1.0 beta.** The interface may still change before 1.0.

## When to use it

- Hourly series with **strong, recurring daily and weekly patterns**: traffic, trips, footfall, visits.
- Forecasts **1 to 7 days ahead**, where the shape of the day and the timing of its peak matter.
- You want forecasts you can explain by pointing at the past days they came from.

For noisy series with a weak weekly pattern, the companion model
[Affogato](https://github.com/YC-Leo/caramelab/blob/main/docs/affogato/README.md) is usually the better choice.

## Installation

```bash
pip install caramelab
```

Requires Python 3.10 or newer, NumPy ≥ 1.24.4, pandas ≥ 1.5 and scikit-learn ≥ 1.2. No GPU, no compiled extensions.

## Quick start

```python
from caramelab.crepe import Crepe

# y: a pandas Series of hourly values with a DatetimeIndex (naive or time-zone aware)
model = Crepe()                    # preset="default"
model.fit(y)                             # builds the library of past days; nothing is estimated

fc = model.predict(horizon=48)           # the next 2 whole days, one row per hour
fc.head(2)
#                      forecast  lead_day issue_date status
# timestamp
# 2025-10-13 00:00:00      12.1         1 2025-10-12     ok
# 2025-10-13 01:00:00       7.4         1 2025-10-12     ok

sc = model.predict_scenarios(horizon=24) # adds scenario_low / scenario_high (see below)
pk = model.predict_peak(horizon=48)      # peak hour of each day and the vote share behind it

model.update(y_new)                      # add newly observed hours to the library
model.save("my_model")                   # JSON + NumPy files, no pickle
model = Crepe.load("my_model")
```

Many independent series in one long table:

```python
from caramelab.crepe import forecast_many
fc = forecast_many(df, horizon=24, id_col="zone", time_col="timestamp", value_col="trips")
```

## Forecast horizons and history

| | Value |
|---|---|
| Supported horizons | 24 to 168 hours (1-7 whole days, issued after the last complete day); default 24 |
| Resolution | hourly only |
| Daylight saving | with time-zone-aware input, 23 rows on the day clocks go forward; on the day they go back the repeated hour is one row holding the sum of both |
| Minimum history | about 35 complete days |
| Recommended history | 1 year or more (more past days to retrieve from, including the same season last year) |
| Library refresh | `update()` adds new days at once; features are re-normalised every 3 months (`refit_months`) |

**Days 3-7.** Every lead day is built the same way: the same retrieved past situations, read further ahead
(day *g* of the forecast is what followed each match *g* days later), with calendar matching on the target day. The
first days of a longer forecast are identical to a shorter one (`predict(168)` starts with `predict(48)`). With
external inputs, days 1-6 each get their own level correction and day 7 uses the issued forecasts in the retrieval
only (see External inputs).

NYC taxi, 165 zones, forecasts issued daily from July to December 2025 (months also looked at during development;
protocol under How well does it work?).
Daily-total error divided by each zone's largest hourly value; lower is better. Zones are grouped by how
predictable they were in the 8 weeks before the test period (error of the same hour one week earlier).

| Group | Day | Crepe | Affogato | Same day last week | Zones where Crepe beats last week |
|---|---|---|---|---|---|
| Easy | 1 / 4 / 7 | 0.52 / 0.74 / 0.80 | 0.51 / 0.75 / 0.78 | 0.86 / 0.86 / 0.85 | 98% / 98% / 78% |
| Medium | 1 / 4 / 7 | 0.84 / 1.03 / 1.04 | 0.83 / 1.02 / 1.06 | 1.15 / 1.16 / 1.15 | 98% / 89% / 86% |
| Hard | 1 / 4 / 7 | 1.25 / 1.45 / 1.44 | 1.28 / 1.44 / 1.40 | 1.59 / 1.60 / 1.58 | 100% / 91% / 95% |

Error grows with the lead day, as for any forecaster, but Crepe beats the simple forecasts on average at every lead
day in every group, and stays within 3 % of Affogato. Its margin over last week's pattern is smallest on very regular
series far ahead (easy zones, day 7), so check days 5-7 against a weekly-naive forecast on your own data.

Days the model cannot forecast (too little history, missing recent days) are filled by a persistence ensemble (the average of the last 7 days at the same hour) and marked
`status="fallback"`.

## Scenario range — not a prediction interval

`scenario_low` and `scenario_high` are the lowest and highest of the retrieved continuations at each hour. They show
how differently similar past situations unfolded. **They are not a calibrated prediction interval**, and their
coverage of the actual values is not controlled.

`scenario_coverage` (between 0 and 1, optional) narrows the range to the central weighted quantiles of the same
continuations, with the same similarity weights as the point forecast; for example `predict_scenarios(48,
scenario_coverage=0.8)` gives the 10 % and 90 % weighted quantiles. Not set (or 1) gives the full range; the point forecast never changes. This is still a description of similar past days, not a calibrated
interval: 0.8 does not mean that 80 % of future values fall inside. Because the point forecast is the weighted mean, a
narrow range need not contain it (with a target resolution the range is widened to contain the constrained point).
With only a few retrieved continuations (10 by default) a coverage of 0.95 usually equals the full range.

## Presets

Every setting can also be overridden individually (`Crepe(preset="default", n_analogues=20)`).

| Preset | What it does | Evidence on the tested NYC data |
|---|---|---|
| `default` | 7-day and 1-day context, 10 retrieved days, matched on calendar type (weekday / Saturday / Sunday or holiday); continuations averaged as they were. | Validated on NYC taxi and Citi Bike: beats simple forecasts at 1-7 days ahead (see Days 3-7). |
| `level_shift` | `default`, plus each retrieved continuation is shifted part of the way towards the current level (more when the retrieved days agree). | Slightly better than `default` 1 day ahead (Citi Bike 0.571 vs 0.586, taxi 0.866 vs 0.881), but its error grows faster with the lead (taxi 2 days ahead: 1.018 vs 0.991). Use it for day-ahead forecasts of series whose level drifts. |

## How well does it work?

Evaluated on the public **NYC Citi Bike** (140 zones) and **NYC yellow taxi** (165 zones) hourly demand data from
Traffic-Demand-Bench, issuing a forecast every day from July to December 2025, using only data available at the issue
time. Daily-total error is the absolute error of the day's total divided by the zone's largest hourly value before 1
July 2024, averaged over days and then zones (lower is better). The table comes from a separate evaluation harness;
the row marked *released 0.1.0* re-runs the released package with the same protocol. Peak within ±2 h is the share of
days whose forecast peak hour is within two hours of the actual one (higher is better).

| | Daily-total error, 1 day ahead | 2 days | Peak within ±2 h, 1 day ahead |
|---|---|---|---|
| **Citi Bike — Crepe `default`** | **0.586** | **0.656** | **70.1 %** |
| Citi Bike — persistence ensemble (last 7 days) | 0.686 | 0.713 | 63.3 % |
| Citi Bike — same day last week | 0.752 | 0.752 | 65.8 % |
| **Taxi — Crepe `default`** | **0.881** | **0.991** | **66.5 %** |
| Taxi — persistence ensemble | 1.293 | 1.340 | 55.3 % |
| Taxi — same day last week | 1.226 | 1.226 | 56.8 % |
| Taxi — Crepe `default`, *released 0.1.0* | 0.882 | 0.997 | 65.5 % |

Crepe beat both baselines on daily totals at 1 and 2 days ahead on both datasets (paired zone bootstrap,
95 % intervals excluding zero).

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

Weather forecasts, holidays and other external variables can take part in retrieval and correct the day's level.
Without them the model is unchanged.

```python
model = Crepe().fit(
    y,
    holidays=holiday_dates,                         # also used by calendar matching
    exog=weather_observed,                          # hourly, indexed by timestamp, one column per variable
    exog_forecasts=weather_forecasts,               # columns issued_at, timestamp, one per variable
    exog_variables=["temperature_2m", "relative_humidity_2m", "precipitation"],
    retrieval_variables=["temperature_2m"],         # compared in retrieval (default: all continuous variables;
                                                    # binary / categorical / cyclical ones only when named here)
)
forecast = model.predict(48)                        # status 'ok_exog_missing' where an input was not available
model.exog_diagnostics(48)                          # per lead day: retrieval weights, then the level correction
```

- **Retrieval:** the distance of each past moment adds `exog_weight` (0.25) times a comparison between the target
  day's forecast profile and what the weather actually was on the candidate continuation day. Each variable is
  weighted by how its daily mean tracks the daily total (weight 0 below `exog_min_rho` = 0.1). Candidates are then
  chosen, averaged and used for the peak and the scenario range exactly as without inputs.
- **Level correction:** at fit time the model forecasts its own past `exog_backtest_days` (365). A ridge regression
  on the external daily features then predicts the log ratio of actual to forecast daily total. This prediction is
  clipped to the range seen in training. It is applied only when it lowered the error over the last 56 days
  (adaptive gate). Each lead day has its own backtest, regression and gate: days 1-2 always, days 3-6 when more
  than 48 hours is requested (`exog_correction_leads`, default 6). Day 7 is not corrected: on NYC that made it
  slightly worse (-0.7 %).
- **No look-ahead:** a forecast issued at the end of day d uses observations up to day d. It also uses only the
  forecasts with `issued_at` on or before d, taking the latest issue for each hour.
- **NYC Citi Bike and taxi zones (168 series)**, with weather forecasts as they were issued:

  | Lead day | 1 | 2 |
  |---|---|---|
  | Daily-total error reduction | 10.9 % | 15.0 % |

  - The intervals from a block bootstrap over time were above zero, and 83–85 % of zones improved.
  - Hourly RMSE improved by 5–7 %, and peak hits rose by 0.4–0.7 points.
  - Retrieval alone gave about 5–8 % and the correction alone about 9–11 %.
  - The test period had been examined once before, so treat these numbers as indicative.
- **Days 3-7 (`predict(168)`), NYC test period, issued weather forecasts:** daily-total error 4.3 % lower than
  with `exog_correction_leads=2` at days 3-6 (+6.6, +4.7, +4.2, +1.7 % at days 3, 4, 5, 6; 80 % of zones improved) and 13.2 % lower than
  without inputs. The interval over zones is above zero; the interval over 28-day blocks of time reaches -0.3 %, so
  the gain is consistent across zones but not yet across every season. Peak timing is unchanged (a level
  correction keeps the profile). **On the hottest 10 % of days it was 7.6 % worse than with `exog_correction_leads=2`** (28 days): with
  long-range heat forecasts, check those days or set `exog_correction_leads=2`.
- **Opt-in, off by default:** `exog_runup_weight` (e.g. 0.25) also compares the issued daily inputs over the days
  before the target day with those before each candidate day (sustained conditions such as a heat wave); and
  binary, categorical or cyclical variables (holidays, events, promotions, schedules) may be named in
  `retrieval_variables`, compared by mismatch or circular distance and weighted by their effect on the daily total
  (`exog_category_weight`, 0.25; an unrelated variable gets weight 0). Neither helped on NYC on top of temperature
  (run-up -0.6 %, calendar variables +0.3 % at days 3-6), so validate them on your own data first.
- **Weekly variation:** gains are an average. Inputs made the day-ahead error worse in 9 of 38 test weeks (by up to
  25 %).
- **Use one or two clearly relevant variables.** On NYC an irrelevant variable cost 0.3–0.8 %. Check `exog_diagnostics()`.
- **Cost:** fit takes about 0.4 s per series instead of milliseconds, because of the past-year backtest. Later
  forecasts after `update()` reuse that work. The first forecast beyond 48 hours builds the corrections for days
  3-6 as well: about 2-3x the time of a 48-hour forecast with inputs (single thread, our machine).

## Target resolution (optional)

Count data (trips, arrivals) and counters that record fixed increments can get forecasts on that grid. This is not
rounding of each hour: rounding a flat 0.6 per hour gives 24 instead of 14.4 per day (+67 %), and anything below 0.5
per hour disappears.

```python
model = Crepe(target_resolution=1).fit(y)     # or 0.1, 0.001, ... or "auto" (from the last 7 days)
forecast = model.predict(48)
forecast["forecast"]             # whole units, float64 by default
forecast["forecast_continuous"]  # the unconstrained forecast (the expected value), unchanged
Crepe(target_resolution=1, output_dtype="Int64")   # integer column, only for integer increments
Crepe(target_resolution=1, upper_bound=40)         # hard bounds on every hourly value (lower_bound=0 default)
```

- **How:** each day's whole-unit total comes from rounding the running total over the forecast days
  (`resolution_reconcile="horizon"`, default), so rounding errors never accumulate and the first days are the same
  whatever horizon you request. The day's units are then allocated to its hours with the smallest squared distortion
  of the reconstructed continuation, within the bounds. The scenario range is put on the grid outward (low down, high
  up) and still contains the forecast.
- **Alternative allocation:** `resolution_allocation="analogue"` places the units the way the matched past days had
  them (a weighted median of their hourly counts). It keeps their quiet hours (zero-hour F1 0.32-0.37 on NYC instead
  of 0.26-0.27) but costs 0.4-0.9 % hourly MAE and 1.7-3.6 % hourly RMSE there, so it is not the default.
- **`"auto"`** looks only at the most recent week of observations, at `fit` and again at every `update`: values such
  as 1.0, 2.0, 11.0 give whole units even when stored as floats. A quiet week (fewer than 10 non-zero values) keeps
  the increment found before; at `fit` it leaves the forecast continuous.
- **Priority when not everything can hold:** grid and bounds first, then the day total (clipped to what the bounds
  allow), then the running total.
- **NYC Citi Bike and taxi zones**, test period:
  - Day totals stay within one unit of the continuous forecast; rounding each hour misses by up to 5.7 trips a day.
  - Daily-total error -0.0 % (rounding each hour: +0.3 % bike, +0.5 % taxi). Hourly MAE 0.4-1.5 % lower, hourly RMSE
    0.2-1.3 % higher (the continuous forecast is the squared-error optimum). Peak hour unchanged.
  - Quiet hours become zeros: the share of zero hours predicted correctly (F1) rises from 0.05 to 0.26-0.27.
- **Off by default.** Without `target_resolution` the output and its columns are unchanged.

## Annual memory (optional, off by default)

`annual_memory='auto'` adds a second retrieval expert: past situations whose continuation falls within
`annual_radius` days (28) of the same date one or two years ago, ranked by the same similarity as the native
search. Their continuations are rescaled to this year's level (7-day ratio, clipped to [0.5, 2]) and blended with
the native forecast at a small weight. The native ranking is not changed and old candidates are not penalised for
age. At each fit the model replays the last 365 days and keeps a weight (0.15, 0.3 or 0.5, per lead group 1-2
and 3-7) only when daily-total error improves by ≥ 3%, hourly MAE is no more than 1% worse and ≥ 3 of 4 quarters
improve. Days with fewer than `annual_min_candidates` (5) year-ago candidates use the native forecast exactly,
including the external-input correction. The peak branch is not changed. `annual_report()` lists every candidate
weight and the reason it was kept or rejected. Fitting with `'auto'` adds about 3 to 6 s per series.

Evidence (60 NYC zones, rolling daily forecasts through 2025, weights chosen on 2024 only): the selected weights
did not transfer: days 1-2 were 1.2% worse on daily totals (zones where it was switched on: 3.8% worse), days 3-7
unchanged. Annual memory therefore stays off by default: turn it on with `'auto'` and check `annual_report()`
to see which series kept it. In the same
test, limiting the retrieval memory to the last 400 days improved NYC daily totals by 2.7% (days 1-2) and 3.6%
(days 3-7): when a series' level shifts between years, a long memory hurts. This is noted for a future revision.

## Series summary and forecast diagnostics (optional)

`describe_series(as_of=None, horizon=None, entity_id=None, run_id=None)` returns one row describing the series and
the fitted model: data quality, level and trend, daily shape and its recurrence at 1, 7, 28 and 364-366 days, peak
timing, weekly and yearly patterns, simple predictability measures, the error a same-weekday-last-week or
same-day-last-year forecast would have made, the retrieval memory size, the annual-memory choice and, with a
horizon, a summary of the forecast. `forecast_diagnostics(horizon)` gives, per forecast day, the number and
effective number of continuations, their spread, the match distance (overall and per resolution), confidence,
the peak branch's hour and vote share, whether year-ago candidates were used and the external-input correction.
Both are read-only: forecasts are identical with or without them.

`predict_bundle(horizon, ...)` returns the forecast, the per-day diagnostics and the summary row from one forecast
computation, as a named tuple `ForecastBundle(forecast, diagnostics, summary)`: the same results as calling
`predict`, `forecast_diagnostics` and `describe_series(horizon=...)` separately. It takes the same arguments as
`predict` (external inputs, `scenarios`, `scenario_coverage`) and the keywords `entity_id`, `run_id`, `additive`.

`forecast_many(..., enable_entity_summary=True)` returns `(forecasts, summary)`, one row per series including
failed ones (status and reason). `crepe.summary.data_dictionary()` explains every column; `ddl()` and
`to_json()` give a typed schema and JSON records for distributed jobs. Only history before `as_of` is used. In the
2025 NYC test, shape-based columns (`shape_variability_90`, `pred_shape_volatility_7`, `shape_recur_lag7`) ranked
which zones would have large errors much better than the variability of daily totals. They are descriptive, not
probabilities (`error_risk_probability` stays empty).

## Known limitations

- Hourly data only; horizons of 1 to 7 whole days (24 to 168 hours).
- External inputs are optional (see above). Without them, unusual days that have no similar past day (a first-time
  event, a new holiday) are forecast from the closest ordinary days. With them, an irrelevant variable can cost a little
  accuracy, and fitting is slower.
- A series needs about 35 complete days before the model serves forecasts; with less, the fallback is used.
- The scenario range is not a prediction interval.

## Documentation

[`guide.md`](guide.md) explains how Crepe works and how to get the best forecasts from it. [`guide.ipynb`](https://github.com/YC-Leo/caramelab/blob/main/docs/crepe/guide.ipynb) is the same guide as an executed notebook, with worked examples on public NYC Citi Bike and taxi data (downloaded by [`nyc_helper.py`](https://github.com/YC-Leo/caramelab/blob/main/docs/crepe/nyc_helper.py)).

## License and citation

Apache License 2.0. Crepe is provided as is, without warranty; see the [disclaimer](https://github.com/YC-Leo/caramelab#disclaimer) before relying on its forecasts. If you use Crepe in published work, please cite it using [`CITATION.cff`](https://github.com/YC-Leo/caramelab/blob/main/CITATION.cff).

# Affogato: working theory and practical guide

*Version 0.1.0 · Yadong Chiang · Apache License 2.0*

Affogato forecasts the next 1 to 7 days of an hourly series by answering two questions separately: **how much in
total** will each day bring, and **how will that total spread over the hours**. This guide explains how it works,
what it assumes, and how to get the best forecasts from it. The examples use public NYC Citi Bike and NYC taxi
demand data and run as written.

---

## 1. The idea in one paragraph

The total of a day and its hourly shape behave differently. Totals move with the weekday, the season and recent
momentum, and are well described by a small regression. Shapes are about rhythm (when the morning rise starts, when
the evening peak falls) and are best copied from similar past days. Affogato therefore forecasts the **magnitude**
with a ridge regression and the **shape** from similar days, multiplies them, and finally **corrects each lead with
the errors it recently made at that same lead**. Every piece is fitted on the series' own history only.

## 2. When forecasts are made, and what they may use

```
observed history           │ forecast window
 ...   day j-1    day j    │  day j+1   day j+2   ...   day j+7
                           │  lead 1    lead 2    ...   lead 7
                  issue ───┘  (not yet observed)
```

- A forecast is **issued after the last complete day** *j* and covers whole days: 24 to 168 hours, i.e. leads 1 to 7.
- Every lead is forecast **directly** from day *j*: there is a separate regression per lead, and no forecast is fed
  back in as if it were data.
- Everything the forecast for day *j* + *L* uses (features, similar days, past errors) comes from days up to *j*.
  A past error is used only if its target day is already observed.

## 3. How a forecast is built

Throughout, *L* is the lead (1–7), *i* = *j* + *L* the target day, *y*<sub>d,h</sub> the value of day *d* at hour
*h*, and *E*<sub>d</sub> = Σ<sub>h</sub> *y*<sub>d,h</sub> the daily total.

### Step 1: the daily total (magnitude)

For each lead *L* a ridge regression predicts the target day's total *E*<sub>i</sub> from features known at the end
of day *j*:

| Group | Features | Default |
|---|---|---|
| Weekday | 7 indicators for the target day's day of week | on |
| History | log(1 + *E*<sub>j</sub>); log(1 + mean total) over the last 3, 7, 14, 28 and 56 days; log(1 + standard deviation of the last 7 totals); the six 4-hour block totals of day *j*; level (*E*<sub>j</sub> − 7-day mean); trend (7-day mean − 28-day mean) | on (15 features) |
| Season | sine and cosine of the target day of year | off |
| Holiday | 1 if the target day is a holiday (you supply the dates) | off |

Features are standardised and the model is

  *Ê*<sub>i</sub> = max(0, *β*<sub>L</sub> · *x*<sub>i</sub>(*L*) + *b*<sub>L</sub>),  fitted by ridge regression with
  penalty *α* = 20

on the last 365 days before the refit date (at least 60 usable days). Block, level and trend features are divided
by the series' largest hourly value, so the coefficients do not depend on the units. The regression is refitted every
3 months of new data (`refit_months`).

### Step 2: the hourly shape

The shape *s*<sub>i</sub> is a vector of 24 hourly shares that sum to one. Affogato looks for past days *a*
(within the last 365 days) whose situation *L* days earlier resembled today:

  dist(*a*) = 24 · Σ<sub>h</sub> (*ŝ*<sub>a−L,h</sub> − *ŝ*<sub>j,h</sub>)² + 0.1 · (log *E*<sub>a−L</sub>/*E*<sub>j</sub>)² + 0.15 · [weekday(*a*) ≠ weekday(*i*)]

where *ŝ*<sub>d</sub> is the observed hourly share of day *d*. The 20 closest days are averaged with weights
1 / (0.02 + dist), giving *s*<sub>i</sub>. Optionally (`shape_ewma_weight` > 0) this is blended with an
exponentially weighted recent profile (half-life 7 days).

### Step 3: combine

  *f*<sub>i,h</sub> = *Ê*<sub>i</sub> · *s*<sub>i,h</sub>

### Step 4: correct with recent errors at the same lead

The model's own completed errors at lead *L*, *r*<sub>a,h</sub> = *y*<sub>a,h</sub> − *f*<sub>a,h</sub>, are known
for every past target day *a* ≤ *j*. Their exponentially weighted mean over the last 112 days (half-life 14 days,
at least 7 errors) is added hour by hour:

  *ŷ*<sub>i,h</sub> = max(0, *f*<sub>i,h</sub> + Σ<sub>a</sub> *ω*<sub>a</sub> *r*<sub>a,h</sub>),  *ω*<sub>a</sub> proportional to 2<sup>−(j−a)/14</sup>

This removes persistent bias (a level shift, a changed rhythm) within a few weeks, without waiting for the next refit.

### Step 5: uncertainty by day-part

For each of four day-parts (00–06, 06–12, 12–18, 18–24) the forecast total is combined with the empirical 10 %, 50 %
and 90 % quantiles of the model's own day-part errors at the same lead over the last 112 days (at least 28):

  *q*<sub>τ</sub> = max(0, *F*<sub>i,part</sub> + Quantile<sub>τ</sub>(past errors))

These are calibrated on past errors only. They aim for, but cannot guarantee, 80 % coverage on new data.

### Step 6: fallback

Days the model cannot serve (too little history, the issue day or the same weekday a week earlier missing) are filled
with the average of the last 7 days at the same hour and marked `status = "fallback"`. Rows are never dropped.

### What "fitting" means here

`fit()` estimates the regression coefficients for leads 1–7 on the history available, and stores the history used for
features, similar days and past errors. `update()` appends new hours; the error corrections and features use them
at once, and the regressions are refitted when `refit_months` have passed (or when you pass `refit=True`).
`predict()` never changes the model.

## 4. Getting data in

```python
import sys, warnings
sys.path.insert(0, '.')   # nyc_helper.py (in docs/) downloads the public data
warnings.filterwarnings('ignore', category=FutureWarning)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from nyc_helper import load_zone
from caramelab.affogato import Affogato, forecast_many

def one_day(y, day):
    """The 24 hours of one calendar day (empty if not observed)."""
    day = pd.Timestamp(day).normalize()
    return y[day: day + pd.Timedelta(hours=23)]

bike = load_zone('citibike', 53)   # busiest Citi Bike zone: hourly trip starts
taxi = load_zone('taxi', 236)      # busy Manhattan taxi zone: hourly pickups
print(bike.head(3))
print(f'{len(bike) / 24:.0f} days of Citi Bike, {len(taxi) / 24:.0f} of taxi')
print('(taxi 2023-09 is missing at the source and stays missing)')
```

What the model expects:

- **Hourly values**, one per hour, non-negative. Sub-hourly or daily data is rejected with an explanation.
- **A DatetimeIndex** in the series' local time (naive or time-zone aware). On daylight-saving days the missing hour
  is treated as 0 and the repeated hour is summed, so every day has 24 slots. In the forecast table the skipped
  hour has no row and the repeated hour appears once, holding the sum of both.
- **Missing hours stay missing** (NaN, or simply absent). Do not fill them with zeros: incomplete days are left out
  of training rather than learned as quiet days.

## 5. A first 7-day forecast

Fit on everything up to Sunday 12 October 2025 and forecast the next week.

```python
issue = '2025-10-12'
model = Affogato().fit(bike[:issue])
fc = model.predict(horizon=168)
fc.head()
```

```python
actual = bike['2025-10-06':'2025-10-19']
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(actual.index, actual.values, color='#222222', lw=1.5, label='actual')
ax.plot(fc.index, fc.forecast, color='#2a6fdb', lw=1.8,
        label='forecast (one issue, 7 days)')
start = pd.Timestamp(issue) + pd.Timedelta(days=1)
ax.axvline(start, color='#888888', ls='--', lw=1)
ax.set_title('Citi Bike zone 53: 7-day forecast issued after 12 Oct 2025')
ax.set_ylabel('trips per hour'); ax.grid(alpha=.25)
ax.legend(loc='upper left', frameon=False)
plt.tight_layout(); plt.show()
```

Monday 13 October was Columbus Day; without a holiday calendar the model expects an ordinary Monday (section 7 shows
how to add holidays). The rest of the week follows the actual pattern closely, although it was forecast up to seven
days in advance.

**Day-part intervals.** `predict_quantiles` returns, for each day-part, the point total and the 10/50/90 % values:

```python
q = model.predict_quantiles(horizon=168)
truth = bike['2025-10-13':'2025-10-19']
parts = truth.groupby([truth.index.normalize(), truth.index.hour // 6]).sum()
q['actual'] = parts.values
q['inside 80 %'] = (q.actual >= q.q10) & (q.actual <= q.q90)
share = q['inside 80 %'].mean()
rest = q[q.date != '2025-10-13']['inside 80 %'].mean()
print(f'inside the 80 % band: {share:.0%} of all 28 day-parts, '
      f'{rest:.0%} without Columbus Day')
q.head(8).round({'forecast': 1, 'q10': 1, 'q50': 1, 'q90': 1})
```

All four day-parts of Columbus Day fall far below the band, because the model expected an ordinary Monday. One
week is too short to judge coverage; check it over a long rolling backtest, as in section 6.

**Peak hour.** The predicted peak is the hour with the highest point forecast:

```python
pk = model.predict_peak(horizon=168)
pk['actual_peak'] = [int(one_day(bike, t).values.argmax()) for t in pk.peak_time]
pk['forecast_peak'] = pk.peak_time.dt.hour
pk[['lead_day', 'peak_time', 'forecast_peak', 'actual_peak', 'status']]
```

## 6. Measuring it honestly: a rolling backtest

Issue a forecast every day using only the data available then, wait for the truth, add it with `update()`, repeat.
Here the persistence ensemble (average of the 7 days up to the issue day) and the same weekday last week serve as
reference points.

```python
def backtest(y, start, end, horizon=168, **params):
    """Forecast each day from start to end using only earlier data.
    Returns one row per (target day, lead), and the hourly forecasts."""
    days = pd.date_range(start, end, freq='D')
    first = y[:days[0] - pd.Timedelta(hours=1)]
    model = Affogato(**params).fit(first)
    scale = first.max()        # training-period maximum, scales the errors
    rows, hourly = [], []
    for d in days:
        fc = model.predict(horizon)
        hourly.append(fc.assign(issue=d - pd.Timedelta(days=1)))
        for lead, g in fc.groupby('lead_day'):
            day = g.index[0].normalize()
            truth = one_day(y, day)
            if len(truth) < 24 or truth.isna().any():
                continue
            issued = day - pd.Timedelta(days=lead)       # last day known at issue
            past = y[issued - pd.Timedelta(days=6):
                     issued + pd.Timedelta(hours=23)]
            pe = past.groupby(past.index.hour).mean()     # persistence ensemble
            snw = one_day(y, day - pd.Timedelta(days=7))  # same weekday last week
            rows.append(dict(
                day=day, lead=lead, status=g.status.iloc[0],
                err=abs(g.forecast.sum() - truth.sum()) / scale,
                err_pe=abs(pe.sum() - truth.sum()) / scale,
                err_snw=(abs(snw.sum() - truth.sum()) / scale
                         if len(snw) == 24 else np.nan),
                peak_hit=abs(int(g.forecast.values.argmax())
                             - int(truth.values.argmax())) <= 2))
        model.update(one_day(y, d))
    return pd.DataFrame(rows), pd.concat(hourly)

runs = {name: backtest(y, '2025-10-01', '2025-12-31')
        for name, y in [('Citi Bike 53', bike), ('Taxi 236', taxi)]}
cols = ['err', 'err_pe', 'err_snw', 'peak_hit']
summary = pd.concat({k: r.groupby('lead')[cols].mean() for k, (r, _) in runs.items()})
summary.columns = ['Affogato', 'persistence', 'same weekday',
                   'peak within ±2 h']
summary.round(3)
```

The error is the absolute error of the day's total divided by the largest hourly value seen in training; lower is
better. Affogato's error grows with the lead, as every forecast's does, but on these two zones it stays below
both references at every lead:

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=False)
for ax, (name, (r, _)) in zip(axes, runs.items()):
    m = r.groupby('lead')[['err', 'err_pe', 'err_snw']].mean()
    ax.plot(m.index, m.err, 'o-', color='#2a6fdb', label='Affogato')
    ax.plot(m.index, m.err_pe, 's--', color='#888888', label='persistence')
    ax.plot(m.index, m.err_snw, '^:', color='#e07b00', label='same weekday')
    ax.set_title(name); ax.set_xlabel('lead (days ahead)'); ax.grid(alpha=.25)
axes[0].set_ylabel('daily-total error')
axes[0].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.show()
```

**How the lead changes the forecast.** For one week, here are the forecasts of the same days made 1, 3 and 7 days
in advance, against what happened:

```python
_, hourly = runs['Taxi 236']
hourly = hourly.assign(lead=hourly.lead_day)
span = slice(pd.Timestamp('2025-11-03'), pd.Timestamp('2025-11-09 23:00'))
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(taxi[span].index, taxi[span].values, color='#222222', lw=1.6,
        label='actual')
for lead, colour in [(1, '#2a6fdb'), (3, '#2a9d5c'), (7, '#e07b00')]:
    f = hourly[hourly.lead == lead].forecast[span]
    ax.plot(f.index, f.values, color=colour, lw=1.2, label=f'{lead} day(s) ahead')
ax.set_ylim(0, taxi[span].max() * 1.3)
ax.set_title('Taxi zone 236, 3-9 Nov 2025: the same days forecast at three leads')
ax.set_ylabel('pickups per hour'); ax.grid(alpha=.25)
ax.legend(loc='upper left', frameon=False, ncol=4)
plt.tight_layout(); plt.show()
```

**Validation across many zones.** On all 140 active Citi Bike zones and 165 active taxi zones, issuing every day from
July to December 2025:

| Daily-total error | 1 day ahead | 2 days | 3 days | 7 days |
|---|---|---|---|---|
| Citi Bike — Affogato `default` | **0.542** | **0.604** | **0.636** | **0.646** |
| Citi Bike — persistence ensemble | 0.686 | 0.713 | 0.732 | 0.776 |
| Citi Bike — same weekday last week | 0.752 | 0.752 | 0.752 | 0.752 |
| Taxi — Affogato `default` | **0.888** | **1.010** | **1.058** | **1.106** |
| Taxi — persistence ensemble | 1.293 | 1.340 | 1.373 | 1.457 |
| Taxi — same weekday last week | 1.226 | 1.226 | 1.226 | 1.226 |
| Taxi — Affogato `default`, *released 0.1.0* | 0.889 | 1.018 | 1.061 | 1.086 |

Affogato beat both baselines at every lead from 1 to 7 on both datasets (paired zone-bootstrap 95 % intervals
excluding zero), and its 7-day error stayed within 1.3 times its 1-day error. These months were also looked at during
development, so treat them as strong evidence rather than an untouched test. The figures come from a separate
evaluation harness; the *released 0.1.0* row re-runs the released package on the taxi zones (Citi Bike was not
re-run). The protocol, including how the error is scaled, is in the README under "How these numbers were produced".

## 7. Getting the best forecasts

**History.** The model starts serving leads 1–4 after about 150 days and all 7 leads after about 180 days; before
that, rows come from the fallback. With a year or more, the regression sees a full seasonal cycle and the similar-day
search can reach last year's season. The `short_history` preset (monthly refits, 20 training days) starts after about
120 days but is experimental: it has not been shown to beat simple persistence reliably.

**Keep it current.** Call `update()` with each new day before forecasting the next. The error correction then adapts
within days; the regression is refreshed every 3 months. After a known structural change (a new service pattern,
a relocation), call `update(..., refit=True)` once enough new data exists, or refit from the change onwards.

**Holidays.** Pass holiday dates (past and future) to `fit` and set `use_holidays=True`; the regression then learns
a holiday effect on the daily total. This is optional and not part of the validated default, so check it on your own
data:

```python
from pandas.tseries.holiday import USFederalHolidayCalendar
hol = USFederalHolidayCalendar().holidays('2023-01-01', '2026-12-31')
m_hol = Affogato(use_holidays=True).fit(bike[:'2025-10-12'], holidays=hol)
comp = pd.Series({'actual': one_day(bike, '2025-10-13').sum(),
                  'no holidays': model.predict(24).forecast.sum(),
                  'with holidays': m_hol.predict(24).forecast.sum()})
print(comp.round(0).rename('Columbus Day total'))
```

**Choosing a preset.**

| Situation | Preset |
|---|---|
| Forecasts 1–7 days ahead; clear weekly pattern (most demand and count series) | `default` |
| Mostly 1–2 days ahead; slowly changing series where a smooth recent profile is enough later on | `smooth_profile` |
| Only about 3–6 months of history (experimental) | `short_history` |

On NYC data `smooth_profile` was marginally better than `default` one and two days ahead on Citi Bike, but clearly
worse from day 3 on both datasets. Compare them on your own data:

```python
sp, _ = backtest(bike, '2025-10-01', '2025-12-31', preset='smooth_profile')
pd.DataFrame({'default': runs['Citi Bike 53'][0].groupby('lead').err.mean(),
              'smooth_profile': sp.groupby('lead').err.mean()}).round(3).T
```

**Settings worth tuning** (always with a rolling backtest, never on a single day):

| Setting | Default | Try | Effect |
|---|---|---|---|
| `alpha` | 20 | 5–100 | stronger = smoother, less reactive daily totals |
| `n_analogues` | 20 | 10–40 | more = smoother hourly shape |
| `resid_halflife` | 14 | 7–28 | shorter = faster bias correction, more noise |
| `use_season` | False | True | add an annual cycle to the totals (needs over a year of history) |
| `train_window_days` | 365 | 180–730 | how much history each refit uses |
| `refit_months` | 3 | 1–6 | how often the regression is refreshed |

**Read the `status` column.** `ok` rows come from the model, `fallback` rows from the 7-day average.

**What it cannot do.** Without external inputs (as in the examples above) it sees only the series itself. A one-off event (a storm, a closure) is not foreseen,
and it biases the error correction for a couple of weeks afterwards. Quantiles are empirical, not guaranteed.

## 8. Many series at once

`forecast_many` fits one independent model per series from a long table. `n_jobs > 1` uses worker processes; keep
the default `n_jobs=1` inside environments that manage parallelism themselves.

```python
parts = []
for name, s in [('bike_53', bike), ('taxi_236', taxi)]:
    h = s[:'2025-10-12']
    parts.append(pd.DataFrame({'zone': name, 'timestamp': h.index,
                               'trips': h.values}))
long = pd.concat(parts)
many = forecast_many(long, horizon=168, id_col='zone', time_col='timestamp',
                     value_col='trips')
many.groupby(['zone', 'lead_day']).forecast.sum().unstack().round(0)
```

## 9. Saving and restoring

Models are saved as a folder of JSON and NumPy files; no pickle is used, so loading cannot execute code. Loading
refits the regressions on the stored history up to the saved refit date, which reproduces the saved model exactly.

```python
import tempfile, os
path = os.path.join(tempfile.mkdtemp(), 'bike53')
model.save(path)
again = Affogato.load(path)
same = np.allclose(again.predict(168).forecast, model.predict(168).forecast)
print(sorted(os.listdir(path)), 'identical forecasts:', same)
```

## 10. Summary

| | |
|---|---|
| Learns | one ridge regression per lead for the daily total; shapes from similar past days; recent errors per lead |
| Forecasts | 24 to 168 hours (1–7 days), whole days, after the last complete day |
| Needs | hourly non-negative data; about 6 months to serve all leads, a year or more to do well |
| Best for | demand and count series with weekly patterns, 1–7 days ahead; noisy series |
| Extras | day-part 10/50/90 % intervals; peak hour; holiday effect (optional) |
| Not for | sub-hourly or daily-only data; series driven mainly by external factors; negative values |

# Crepe: working theory and practical guide

*Version 0.1.0 · Yadong Chiang · Apache License 2.0*

Crepe forecasts the next 1 to 7 days of an hourly series by **retrieving what happened after similar
moments in the series' own past**. This guide explains how it works, what it assumes, and how to get the best
forecasts from it. The examples use public NYC Citi Bike and NYC taxi demand data and run as written.

---

## 1. The idea in one paragraph

Many hourly series repeat themselves: a Tuesday that started like last Tuesday usually ends like last Tuesday did.
Crepe turns that into a forecasting rule. At the end of each day it describes "how things look right now" at
two time scales (the last day, and the last week), searches the series' history for past days whose lead-up looked
the same, and averages **what came next** after those days. It fits no regression and has no trainable weights;
its knowledge is the history itself, which is why every forecast can be traced back to the past days it came from.

## 2. When forecasts are made, and what they may use

```
observed history           │ forecast window
 ...   day j-1    day j    │  day j+1    day j+2
                           │  lead 1     lead 2
                  issue ───┘  (not yet observed)
```
- A forecast is **issued after the last complete day** *j* and covers whole days: 24 hours (lead 1),
  48 hours (leads 1 and 2), up to 168 hours (leads 1-7).
- It may use **only hours up to the end of day *j***. A past day *c* can serve as an example only if the day that
  followed it is already observed by then. No value inside the forecast window is ever seen.
- Up to 168 hours (leads 1-7) can be requested; every lead day is built the same way (see section 6).

## 3. How a forecast is built

Throughout, *i* = *j* + 1 is the first forecast day, *g* = 0 for lead 1 and *g* = 1 for lead 2, and *y<sub>d</sub>*
is the vector of 24 hourly values of day *d*.

### Step 1: describe the present at two time scales

For every day *d*, Crepe builds a **context**: a summary of the days just before *d*. It is built at three
resolutions, of which the default uses two:

| Resolution | What it summarises | Default weight |
|---|---|---|
| 1 day | day *d* − 1, hour by hour | 0.5 |
| 7 days | the average day of the last week, plus how the week moved | 0.5 |
| 28 days | four weekly blocks of the last four weeks | 0 (off) |

Each resolution is described by four feature groups, so that two contexts can be similar in different ways:

- **raw**: the hourly values themselves, divided by the series' largest hourly value in the training period;
- **statistics**: level, peak, variability, hour-to-hour ramp, and their change across the window;
- **shape**: the hourly values divided by their mean, so a quiet and a busy day with the same rhythm look alike;
- **day-parts**: for five parts of the day (00–06, 06–12, 12–17, 17–22, 22–24), the mean, the maximum, where the
  maximum falls and the spread.

All groups except *raw* are standardised with the median and inter-quartile range of the training contexts, and
clipped at ±12, so no single feature dominates.

### Step 2: measure how similar each past moment is

For the current context (day *i*) and each candidate past origin *c*, the distance at one resolution is the average
of the four groups' mean absolute differences, each divided by its median over all candidates (so the groups are on
the same footing). The total distance combines the resolutions:

  *d*<sub>c</sub> = 0.5 · *d*<sub>c</sub><sup>(1 day)</sup> + 0.5 · *d*<sub>c</sub><sup>(7 days)</sup>

Candidates are past origins with a usable context (at most 3 missing days in their 28-day lead-up, and the day just
before them complete) and an **observed, complete continuation day** *c* + *g* that lies before day *i*.

### Step 3: respect the calendar

A Saturday rarely continues like a Wednesday. Each day gets a calendar type: weekday, Saturday, or Sunday/holiday.
If a candidate's continuation day has a different type from the day being forecast, its score is multiplied by 6:

  *r*<sub>c</sub> = (0.01 + *d*<sub>c</sub>) × (1 + 5 · [type(*c* + *g*) ≠ type(*i* + *g*)])

### Step 4: retrieve and average the continuations

The 10 candidates with the smallest *r*<sub>c</sub> are kept, with weights *w*<sub>c</sub> proportional to
1 / *r*<sub>c</sub> and summing to one. The forecast for day *i* + *g* is the weighted average of what followed them:

  *ŷ*<sub>i+g</sub> = Σ<sub>c</sub> *w*<sub>c</sub> · max(0, *y*<sub>c+g</sub> + *α* · (*m*<sub>i−1</sub> − *m*<sub>c−1</sub>))

where *m*<sub>d</sub> is the mean hourly value of day *d*.

- **`default` preset:** *α* = 0. Continuations are averaged exactly as they happened.
- **`level_shift` preset:** each continuation is moved part of the way towards today's level, with
  *α* = 0.5 + 0.5 × *confidence*. Confidence is the average of five scores between 0 and 1: how close the retrieved
  contexts are, how much their continuations agree, how many effectively contribute, how stable the last week was,
  and how many different weeks they come from.

Lead 2 uses the same retrieval, but takes the day after the continuation (*c* + 1) and requires it to be observed.

### Step 5: forecast the peak hour separately

The hour of the daily maximum is often what matters most, and averaging ten profiles blurs it. A separate branch
predicts it:

1. For each candidate, compare the **previous day's** day-part shares of the daily total and relative day-part maxima (four
   six-hour parts) with those of day *i* − 1.
2. Rank by (0.05 + distance), divided by a recency weight 2<sup>−age/45 days</sup>, and multiplied by penalties for
   a different weekday (+0.15) and a weekday/weekend mismatch (+0.5).
3. The 40 best candidates vote for the peak hour of their continuation day, with weights proportional to 1 / rank score. This
   gives a probability for each hour.
4. The predicted peak is the hour *h* whose window *h* ± 2 hours holds the most probability. That probability is
   reported as `peak_confidence`.

### Step 6: scenario range

`scenario_low` and `scenario_high` are the lowest and highest of the ten retrieved continuations at each hour. They
show how differently similar past situations unfolded. **They are not a calibrated prediction interval.**

### Step 7: fallback

If the model cannot forecast a day (fewer than about 35 complete days of history, or no usable candidate), the day is
filled with the average of the last 7 days at the same hour and marked `status = "fallback"`. Rows are never dropped.

### What "fitting" means here

`fit()` stores the history, computes the scaling (largest hourly value and the feature medians and spreads) from the
data available at that time, and builds the context of every day. `update()` adds new days to the library at once;
the scaling is refreshed every 3 months of new data (`refit_months`). `predict()` never changes the model.

## 4. Getting data in

```python
import sys, warnings
sys.path.insert(0, '.')   # nyc_helper.py (in docs/) downloads the public data
warnings.filterwarnings('ignore', category=FutureWarning)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from nyc_helper import load_zone
from caramelab.crepe import Crepe, forecast_many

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
- **Missing hours stay missing** (NaN, or simply absent). Do not fill them with zeros: a day with a gap is left out
  of the library rather than learned as a quiet day.

## 5. A first forecast

Fit on everything up to Sunday 12 October 2025, then forecast the next two days.

```python
issue = '2025-10-12'
model = Crepe().fit(bike[:issue])
fc = model.predict(horizon=48, scenarios=True)
fc.head()
```

```python
actual = bike['2025-10-06':'2025-10-14']
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(actual.index, actual.values, color='#222222', lw=1.6, label='actual')
ax.plot(fc.index, fc.forecast, color='#2a6fdb', lw=2, label='forecast')
ax.fill_between(fc.index, fc.scenario_low, fc.scenario_high, color='#2a6fdb',
                alpha=.15, label='scenario range (not an interval)')
start = pd.Timestamp(issue) + pd.Timedelta(days=1)
ax.axvline(start, color='#888888', ls='--', lw=1)
ax.set_title('Citi Bike zone 53: 48-hour forecast issued after 12 Oct 2025')
ax.set_ylabel('trips per hour'); ax.grid(alpha=.25)
ax.legend(loc='upper left', frameon=False)
plt.tight_layout(); plt.show()
```

Monday 13 October 2025 was Columbus Day. Without a holiday calendar the model retrieves ordinary Mondays; section 7
shows how to pass holidays.

The peak branch gives its own answer, with the share of the vote that backs it:

```python
pk = model.predict_peak(horizon=48)
pk['actual_peak_hour'] = [int(one_day(bike, d).values.argmax()) for d in pk.date]
pk
```

## 6. Measuring it honestly: a rolling backtest

The only fair test is the one the model will face in use: issue a forecast every day using only the data available
then, wait for the truth, add it, and repeat. `update()` makes this cheap.

```python
def backtest(y, start, end, horizon=48, **params):
    """Forecast each day from start to end using only earlier data.
    Returns one row per (target day, lead)."""
    days = pd.date_range(start, end, freq='D')
    first = y[:days[0] - pd.Timedelta(hours=1)]
    model = Crepe(**params).fit(first)
    scale = first.max()        # training-period maximum, scales the errors
    rows = []
    for d in days:
        fc = model.predict(horizon)
        for lead, g in fc.groupby('lead_day'):
            day = g.index[0].normalize()
            truth = one_day(y, day)
            if len(truth) == 24 and truth.notna().all():
                # persistence ensemble: the 7 days up to the issue day
                issued = day - pd.Timedelta(days=lead)
                past = y[issued - pd.Timedelta(days=6):
                         issued + pd.Timedelta(hours=23)]
                pe = past.groupby(past.index.hour).mean()
                peak_f = g.forecast.values.argmax()
                peak_a = truth.values.argmax()
                rows.append(dict(day=day, lead=lead, status=g.status.iloc[0],
                                 err=abs(g.forecast.sum() - truth.sum()) / scale,
                                 err_pe=abs(pe.sum() - truth.sum()) / scale,
                                 peak_hit=abs(int(peak_f) - int(peak_a)) <= 2))
        new = one_day(y, d)
        if len(new):
            model.update(new)
    return pd.DataFrame(rows)

res = {name: backtest(y, '2025-10-01', '2025-12-31')
       for name, y in [('Citi Bike 53', bike), ('Taxi 236', taxi)]}
summary = pd.concat({k: v.groupby('lead')[['err', 'err_pe', 'peak_hit']].mean()
                     for k, v in res.items()})
summary.columns = ['daily-total error', 'persistence error',
                   'peak within ±2 h']
summary.round(3)
```

The daily-total error is the absolute error of the day's total divided by the largest hourly value seen in
training; lower is better. On these two busy zones Crepe's day-total error is well below the persistence
ensemble (the average of the last 7 days) at both leads.

The same rolling forecasts, drawn against what actually happened, show how the forecast changes with the lead.
For each day of one November week, the lead-1 curve was issued the evening before and the lead-2 curve two
evenings before:

```python
week = pd.date_range('2025-11-03', '2025-11-09', freq='D')
m = Crepe().fit(taxi[:week[0] - pd.Timedelta(days=1, hours=1)])
lead_fc = {1: [], 2: []}
for d in pd.date_range(week[0] - pd.Timedelta(days=1), week[-1], freq='D'):
    fc = m.predict(48)                  # issued at the end of day d - 1
    for lead, g in fc.groupby('lead_day'):
        lead_fc[lead].append(g.forecast)
    m.update(one_day(taxi, d))          # then day d is observed

span = slice(week[0], week[-1] + pd.Timedelta(hours=23))
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(taxi[span].index, taxi[span].values, color='#222222', lw=1.6,
        label='actual')
for lead, colour in [(1, '#2a6fdb'), (2, '#e07b00')]:
    f = pd.concat(lead_fc[lead])[span]
    ax.plot(f.index, f.values, color=colour, lw=1.4,
            label=f'forecast {lead} day{"s" if lead > 1 else ""} ahead')
ax.set_title('Taxi zone 236, 3-9 Nov 2025: rolling forecasts vs actual')
ax.set_ylim(0, taxi[span].max() * 1.3)
ax.set_ylabel('pickups per hour'); ax.grid(alpha=.25)
ax.legend(loc='upper left', frameon=False, ncol=3)
plt.tight_layout(); plt.show()
```

**Validation across many zones.** On all 140 active Citi Bike zones and 165 active taxi zones, issuing every day from
July to December 2025:

| Daily-total error | 1 day ahead | 2 days ahead | Peak within ±2 h, 1 day |
|---|---|---|---|
| Citi Bike — Crepe `default` | **0.586** | **0.656** | **70.1 %** |
| Citi Bike — persistence ensemble | 0.686 | 0.713 | 63.3 % |
| Citi Bike — same day last week | 0.752 | 0.752 | 65.8 % |
| Taxi — Crepe `default` | **0.881** | **0.991** | **66.5 %** |
| Taxi — persistence ensemble | 1.293 | 1.340 | 55.3 % |
| Taxi — same day last week | 1.226 | 1.226 | 56.8 % |
| Taxi — Crepe `default`, *released 0.1.0* | 0.882 | 0.997 | 65.5 % |

Both leads beat both baselines on both datasets, with paired zone-bootstrap 95 % intervals excluding zero. These
months were also looked at during development, so treat them as strong evidence rather than an untouched test. The
figures come from a separate evaluation harness; the *released 0.1.0* row re-runs the released package on the taxi
zones (Citi Bike was not re-run). The protocol, including how the error is scaled, is in the README under "How these
numbers were produced".

**Days 3-7.** Leads 3-7 use the same retrieval, read further ahead. On the 165 NYC taxi zones (July to December
2025, issued daily) Crepe beat the same-day-last-week forecast at every lead day, on average in each predictability
group and in 78-100 % of zones, and stayed within 3 % of Affogato (table in the README). A blend with a weekly profile
for leads 2-7 was tried and did not help.

**Days 3-7 with external inputs.** With weather forecasts (or other inputs) the picture changes: each lead day 1-6
gets its own level correction, fitted on the model's own out-of-sample forecasts at that lead over the past year and
switched on only while it has been helping (adaptive gate); day 7 keeps the retrieval term only. On the NYC test
period this lowered the daily-total error at days 3-6 by 4.3 % compared with correcting days 1-2 only, and by
13.2 % compared with no inputs. The exception was the hottest tenth of days, where it was 7.6 % worse: long-range
forecasts of extreme heat are less reliable, and the correction learnt in milder weather does not carry over.
Check those days on your own data, or correct days 1-2 only with `exog_correction_leads=2`.

## 7. Getting the best forecasts

**History.** The model needs about 35 complete days to start, but it improves with more: with a year or more, it can
retrieve the same season and the same holidays from last year. Give it everything you have.

**Keep it current.** Call `update()` with each new day before forecasting the next. The library and the "present"
both move forward; nothing else is needed. Gaps in the new data are fine: incomplete days are skipped.

**Holidays.** Pass known holidays (past and future) to `fit`; they are treated as Sundays when matching calendar
types. This is optional and was not part of the validated default, so check it in your own backtest:

```python
from pandas.tseries.holiday import USFederalHolidayCalendar
hol = USFederalHolidayCalendar().holidays('2023-01-01', '2026-12-31')
m_hol = Crepe().fit(bike[:'2025-10-12'], holidays=hol)
comp = pd.DataFrame({'actual': bike['2025-10-13'].values,
                     'no holidays': model.predict(24).forecast.values,
                     'with holidays': m_hol.predict(24).forecast.values})
print(comp.sum().round(0).rename('Columbus Day total'))
```

Here the holiday calendar moved the Columbus Day forecast much closer to what happened, because the model then
retrieved Sundays and earlier holidays instead of ordinary Mondays.

**Choosing a preset.**

| Situation | Preset |
|---|---|
| Strong daily and weekly rhythm, stable level (most traffic, trips, footfall) | `default` |
| Day-ahead only, and the level drifts (growth, seasonal ramp-up) | `level_shift` |

`level_shift` was slightly better one day ahead on NYC (Citi Bike 0.571 vs 0.586, taxi 0.866 vs 0.881) but its error
grows faster with the lead. Compare them on your own data:

```python
ls = backtest(bike, '2025-10-01', '2025-12-31', preset='level_shift')
pd.DataFrame({'default': res['Citi Bike 53'].groupby('lead').err.mean(),
              'level_shift': ls.groupby('lead').err.mean()}).round(3)
```

On this one zone and quarter `level_shift` was slightly worse at both leads, a reminder that the choice should be
made on your own data.

**Settings worth tuning** (always with a rolling backtest, never on a single day):

| Setting | Default | Try | Effect |
|---|---|---|---|
| `n_analogues` | 10 | 5–20 | fewer = sharper but noisier forecasts |
| `calendar_penalty` | 5 | 0–10 | how strongly day types must match |
| `calendar_match` | `'daytype'` | `'weekday'` | match the exact weekday instead of the type |
| `resolution_weights` | (0, 0.5, 0.5) | (0.2, 0.4, 0.4) | give the last 4 weeks a say |
| `max_missing_context_days` | 3 | 0–7 | tolerance for gaps in the lead-up |

**Read the `status` column.** `ok` rows come from the model, `fallback` rows from the 7-day average. A sudden rise in
fallback rows usually means missing data upstream.

**What it cannot do.** It cannot forecast something that has never happened in the series (a first-ever event, a
new regime) better than the closest ordinary day. Without external inputs (as in the examples above) it
uses no weather or other drivers. Its scenario range is not a
prediction interval.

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
many = forecast_many(long, horizon=24, id_col='zone', time_col='timestamp',
                     value_col='trips')
many.groupby('zone').forecast.sum().round(0)
```

## 9. Saving and restoring

Models are saved as a folder of JSON and NumPy files; no pickle is used, so loading cannot execute code. A loaded
model gives identical forecasts.

```python
import tempfile, os
path = os.path.join(tempfile.mkdtemp(), 'bike53')
model.save(path)
again = Crepe.load(path)
same = np.allclose(again.predict(48).forecast,
                   model.predict(48).forecast)
print(sorted(os.listdir(path)), 'identical forecasts:', same)
```

## 10. Summary

| | |
|---|---|
| Learns | nothing parametric: it stores and searches the series' own history |
| Forecasts | 24 to 168 hours (1-7 days, default 24), whole days, after the last complete day |
| Needs | hourly non-negative data; about 35 days to start, a year or more to do well |
| Best for | series with strong recurring daily and weekly patterns; peak timing |
| Extras | independent peak-hour forecast with confidence; scenario range (not an interval) |
| Not for | relying on days 3-7 without checking; series driven mainly by external factors; negative values |

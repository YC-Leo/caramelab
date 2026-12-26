"""Entity summary: one row per series, model, configuration and ``as_of`` (optional, off by default).

This file is identical in crepe and affogato. A summary row joins three parts:

* metadata (who, which model and configuration, which history, which run),
* the model-independent temporal profile of the history before ``as_of`` (``profile.series_profile``),
* model-specific fields: the fitted state and, when a horizon is given, an aggregate of ``forecast_diagnostics``.

Building a summary never changes the model or its forecasts. Every column is described in ``DATA_DICTIONARY``
(``data_dictionary()`` returns it as a table). Series that fail get a row too, with ``status='failed'`` and the reason.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .profile import SCHEMA_VERSION, series_profile

SUMMARY_SCHEMA_VERSION = '1.0'

# (column, group, description). Groups: metadata, quality, magnitude, shape, peak, seasonality, predictability,
# reference, model, annual, forecast.
_META = [
    ('summary_key', 'metadata', 'Idempotent key: hash of entity_id, model, version, config_fingerprint, as_of, horizon_hours and exog_mode (run_id excluded), so a re-run overwrites instead of duplicating.'),
    ('entity_id', 'metadata', 'Series identifier as given by the caller.'),
    ('run_id', 'metadata', 'Caller-supplied run label (free text); not part of summary_key.'),
    ('model', 'metadata', "'affogato' or 'crepe'."),
    ('model_version', 'metadata', 'Package version that produced the row.'),
    ('preset', 'metadata', 'Preset the configuration started from.'),
    ('config_fingerprint', 'metadata', 'First 16 hex digits of the SHA-256 of the full configuration (sorted JSON).'),
    ('summary_schema_version', 'metadata', 'Version of this summary layout.'),
    ('as_of', 'metadata', 'Summary time: only observations strictly before it are used. Default: the forecast issue boundary (day after the last complete day).'),
    ('history_start', 'metadata', 'First observation used.'),
    ('history_end', 'metadata', 'Last observation used (before as_of).'),
    ('n_observations', 'metadata', 'Finite hourly values used.'),
    ('horizon_hours', 'metadata', 'Forecast horizon the forecast fields describe (NaN when no horizon was given).'),
    ('exog_mode', 'metadata', "'none', 'observed' (history only) or 'observed+forecasts' (issued forecasts too)."),
    ('target_resolution', 'metadata', 'Increment the forecasts are put on (NaN = continuous).'),
    ('status', 'metadata', "'ok', 'partial' (model state does not match as_of, or the profile is invalid) or 'failed'."),
    ('reason', 'metadata', 'Why a row is failed or partial (empty when ok).'),
    ('model_fields_status', 'metadata', "'ok', or why the model-specific fields are NaN."),
]

_PROFILE = [
    ('profile_schema_version', 'metadata', 'Version of the profile layout.'),
    ('profile_status', 'metadata', "'ok' or 'invalid_input' (then every profile metric is NaN)."),
    ('profile_reason', 'metadata', 'Why the profile is invalid (empty when ok).'),
    ('hist_first', 'quality', 'First timestamp before as_of.'),
    ('hist_last', 'quality', 'Last timestamp before as_of.'),
    ('hist_last_complete_day', 'quality', 'Last local day with every hour present.'),
    ('span_days', 'quality', 'Local days from first to last observation.'),
    ('hours_expected', 'quality', 'Hours in the span (24 per day; DST days follow the input contract).'),
    ('hours_finite', 'quality', 'Finite hourly values in the span.'),
    ('finite_coverage', 'quality', 'hours_finite / hours_expected.'),
    ('days_complete', 'quality', 'Days with every hour present.'),
    ('complete_day_share', 'quality', 'days_complete / span_days.'),
    ('gap_count', 'quality', 'Runs of one or more incomplete days.'),
    ('longest_gap_days', 'quality', 'Longest run of incomplete days.'),
    ('recent7_complete_days', 'quality', 'Complete days among the last 7.'),
    ('recent28_complete_share', 'quality', 'Share of complete days among the last 28.'),
    ('timezone', 'quality', "Time zone of the timestamps, or 'naive'."),
    ('clock_policy', 'quality', 'How local days were formed (naive wall clock or zone-aware with DST).'),
    ('duplicates_found', 'quality', 'Duplicate timestamps were found (the input contract rejects them, so normally False).'),
    ('off_grid_found', 'quality', 'Timestamps off the hourly grid were found.'),
    ('invalid_values_found', 'quality', 'Negative or infinite values were found.'),
    ('annual_overlap_days', 'quality', 'Complete days in the last 365 whose day 364 earlier is also complete.'),
    ('annual_overlap_share', 'quality', 'annual_overlap_days / days in the last-365 window (NaN with under a year of history).'),
    ('zero_hour_share', 'quality', 'Share of finite hours equal to zero (whole history before as_of).'),
    ('zero_day_share', 'quality', 'Share of complete days with total zero (whole history before as_of).'),
    ('inferred_spike_days_365', 'quality', 'Days in the last 365 whose total exceeds 2.5x the trailing 28-day median (descriptive only).'),
    ('source_quality_flags', 'quality', 'Source-supplied quality flags (not part of the input contract).'),
    ('additive_target', 'quality', 'Caller says daily totals are meaningful (counts, volumes). Shown as given.'),
    ('level_daily_mean_28', 'magnitude', 'Mean daily total, last 28 complete days.'),
    ('level_daily_mean_365', 'magnitude', 'Mean daily total, last 365 days (complete days).'),
    ('level_daily_median_365', 'magnitude', 'Median daily total, last 365 days.'),
    ('level_daily_iqr_365', 'magnitude', 'Interquartile range of daily totals, last 365 days.'),
    ('level_robust_cv_365', 'magnitude', '1.4826 x median absolute deviation / median of daily totals, last 365 days.'),
    ('level_support_365', 'magnitude', 'Complete days behind the 365-day level metrics.'),
    ('trend_7v28', 'magnitude', 'Mean daily total of the last 7 days / last 28 days, minus 1.'),
    ('trend_28v_prev28', 'magnitude', 'Last 28 days / the 28 before, minus 1.'),
    ('trend_56v365', 'magnitude', 'Last 56 days / last 365 days, minus 1.'),
    ('yoy_level_ratio', 'magnitude', 'Last 28 days / the same 28 days 364 days earlier.'),
    ('yoy_support_days', 'magnitude', 'Day pairs behind yoy_level_ratio.'),
    ('adi_hours_28', 'magnitude', 'Average interval between non-zero hours, last 28 days (1 = never zero).'),
    ('shape_variability_90', 'shape', 'Mean L1 distance of each normalised daily profile to the 90-day mean profile.'),
    ('shape_weekday_weekend_l1', 'shape', 'L1 distance between the mean weekday and weekend normalised profiles (90 days).'),
    ('shape_support_90', 'shape', 'Days behind the 90-day shape metrics.'),
    ('shape_recur_lag1', 'shape', 'Mean correlation of the normalised profile with the profile 1 day earlier (last 90 days).'),
    ('shape_recur_lag1_support', 'shape', 'Day pairs behind shape_recur_lag1.'),
    ('shape_recur_lag7', 'shape', 'As lag1, 7 days earlier.'),
    ('shape_recur_lag7_support', 'shape', 'Day pairs behind shape_recur_lag7.'),
    ('shape_recur_lag28', 'shape', 'As lag1, 28 days earlier.'),
    ('shape_recur_lag28_support', 'shape', 'Day pairs behind shape_recur_lag28.'),
    ('shape_recur_lag364', 'shape', 'As lag1, 364 days earlier (same weekday a year before).'),
    ('shape_recur_lag364_support', 'shape', 'Day pairs behind shape_recur_lag364.'),
    ('shape_recur_lag365', 'shape', 'As lag1, 365 days earlier.'),
    ('shape_recur_lag365_support', 'shape', 'Day pairs behind shape_recur_lag365.'),
    ('shape_recur_lag366', 'shape', 'As lag1, 366 days earlier.'),
    ('shape_recur_lag366_support', 'shape', 'Day pairs behind shape_recur_lag366.'),
    ('shape_recur_short_same_weekday', 'shape', 'Mean of the lag-28, 35, 42, 49 and 56 recurrences (same weekday, recent weeks; reference for the annual excess).'),
    ('peak_hour_mode_56', 'peak', 'Most frequent peak hour, last 56 days.'),
    ('peak_concentration_56', 'peak', 'Share of days whose peak is within +/-2 h of peak_hour_mode_56.'),
    ('peak_hour_std_56', 'peak', 'Standard deviation of the peak hour (hours, not circular).'),
    ('peak_magnitude_cv_56', 'peak', 'Coefficient of variation of the daily maximum hour.'),
    ('peak_support_56', 'peak', 'Days behind the peak metrics.'),
    ('season_daily_strength_56', 'seasonality', '1 - squared error of (daily total x mean 56-day profile) / squared error of a flat day: how much a fixed daily profile explains the hours.'),
    ('season_weekly_strength_365', 'seasonality', 'Share of variance of detrended daily totals (divided by a centred 29-day mean) explained by weekday means, last 365 days.'),
    ('season_annual_mag_r', 'seasonality', 'Correlation of log weekly totals (last 52 complete weeks) with the same weeks 52 weeks earlier (no sine/cosine fit).'),
    ('season_annual_mag_support_weeks', 'seasonality', 'Week pairs behind season_annual_mag_r.'),
    ('season_short_mag_r', 'seasonality', 'Mean correlation of log weekly totals with the weeks 4 to 8 weeks earlier (short-memory reference).'),
    ('season_annual_mag_excess', 'seasonality', 'season_annual_mag_r - season_short_mag_r: how much the year-ago level adds beyond last week.'),
    ('season_annual_shape_excess', 'seasonality', 'shape_recur_lag364 - shape_recur_short_same_weekday.'),
    ('pred_mag_volatility_7', 'predictability', 'Coefficient of variation of daily totals, last 7 days (descriptive proxy).'),
    ('pred_mag_volatility_28', 'predictability', 'Coefficient of variation of daily totals, last 28 days.'),
    ('pred_shape_volatility_7', 'predictability', 'Mean L1 change of the normalised profile day to day, last 7 days.'),
    ('pred_transition_rate_28', 'predictability', 'Share of the last 28 days whose total moved more than 50% from the day before.'),
    ('pred_familiarity_nearest', 'predictability', 'L1 distance of the latest 7-day mean profile to its nearest 7-day mean profile 28-365 days back / median distance (low = familiar situation).'),
    ('ref_week_naive_daily_mae_56', 'reference', 'Skill reference, not a proxy: daily-total MAE of same-weekday-last-week over the last 56 days / mean daily total.'),
    ('ref_week_naive_nmae_56', 'reference', 'Hourly MAE of same-weekday-last-week / maximum hourly value (last 365 days).'),
    ('ref_week_naive_peak_hit_56', 'reference', 'Share of days the week-naive peak hour is within +/-2 h.'),
    ('ref_week_naive_support', 'reference', 'Days behind the week-naive references.'),
    ('ref_year_naive_daily_mae_56', 'reference', 'Daily-total MAE of the day 364 days earlier, last 56 days / mean daily total.'),
    ('ref_year_naive_support', 'reference', 'Days behind ref_year_naive_daily_mae_56.'),
    ('error_risk_probability', 'predictability', 'Always NaN: no calibrated error-risk model exists; the proxies above are descriptive.'),
    ('error_risk_method', 'predictability', 'Why error_risk_probability is empty.'),
    ('profile_notes', 'metadata', 'Why some profile values are NaN (short history, too few days, ...).'),
]

_MODEL = {
    'affogato': [
        ('affogato_fit_end', 'model', 'Last day of the history the serving regression was fitted on.'),
        ('affogato_refit_months', 'model', 'Months between scheduled regression refits.'),
        ('affogato_train_rows_l1', 'model', 'Training days of the lead-1 daily regression now serving.'),
        ('affogato_alpha', 'model', 'Ridge penalty of the daily regression.'),
        ('affogato_switch_lead', 'model', 'First lead day served by the smoothed recent profile (8 = never).'),
        ('fd_ok_share', 'forecast', 'Share of forecast days with status ok or ok_exog_missing.'),
        ('fd_l1_daily_total', 'forecast', 'Lead-1 forecast daily total.'),
        ('fd_l1_residual_correction_rel', 'forecast', 'Lead-1 residual correction / lead-1 continuous daily total.'),
        ('fd_l1_shape_entropy', 'forecast', 'Lead-1 hourly shape entropy / log 24 (1 = flat day).'),
        ('fd_l1_interval_width_rel', 'forecast', 'Lead-1 sum of day-part interval widths / daily total.'),
        ('fd_mean_interval_width_rel', 'forecast', 'Mean of interval_width_rel over the horizon.'),
        ('fd_annual_active_leads', 'annual', 'Forecast days served by the annual engine.'),
    ],
    'crepe': [
        ('crepe_cut', 'model', 'Normalisation cut: first day of the forecast period the retrieval state was built for.'),
        ('crepe_library_days', 'model', 'Complete days available as retrieval memory.'),
        ('crepe_n_analogues', 'model', 'Continuations averaged per forecast.'),
        ('fd_ok_share', 'forecast', 'Share of forecast days with status ok or ok_exog_missing.'),
        ('fd_l1_daily_total', 'forecast', 'Lead-1 forecast daily total.'),
        ('fd_l1_ess', 'forecast', 'Lead-1 effective number of continuations (1 / sum of squared weights).'),
        ('fd_l1_dispersion', 'forecast', 'Lead-1 spread of the retrieved continuations.'),
        ('fd_l1_match_distance', 'forecast', 'Lead-1 weighted distance of the matches to today (lower = closer matches).'),
        ('fd_l1_confidence', 'forecast', 'Lead-1 retrieval confidence (0-1).'),
        ('fd_l1_peak_prob', 'forecast', 'Lead-1 peak-branch vote share within +/- peak_tolerance hours.'),
        ('fd_l1_exog_correction', 'forecast', 'Lead-1 external-input level factor (NaN without external inputs).'),
        ('fd_mean_scenario_width_rel', 'forecast', 'Mean (scenario_high - scenario_low) summed over the day / daily total. Not a calibrated interval.'),
        ('fd_annual_active_leads', 'annual', 'Forecast days whose continuations include year-ago members.'),
    ],
}

_ANNUAL = [
    ('annual_mode', 'annual', "'off', 'auto' or 'force'."),
    ('annual_established_at', 'annual', 'Day the annual establishment was run (auto mode).'),
    ('annual_weight_l1', 'annual', 'Annual weight at lead 1 (Affogato: magnitude; Crepe: retrieval).'),
    ('annual_weight_l3', 'annual', 'Annual weight at leads 3-7.'),
    ('annual_shape_weight_l1', 'annual', 'Affogato annual shape weight at lead 1 (NaN for Crepe).'),
    ('annual_shape_weight_l3', 'annual', 'Affogato annual shape weight at leads 3-7 (NaN for Crepe).'),
    ('annual_accepted', 'annual', 'Accepted annual components (component:lead group:weight; empty = native only).'),
    ('annual_reasons', 'annual', 'Establishment outcome per component and lead group (why accepted or rejected).'),
]


def columns(model: str) -> list:
    """Summary columns for a model, in order."""
    return [c for c, _, _ in _META + _PROFILE + _ANNUAL + _MODEL[model]]


def data_dictionary(model: str | None = None) -> pd.DataFrame:
    """Every summary column with its group and meaning (both models when model is None)."""
    rows = [dict(column=c, group=g, description=d, models='both') for c, g, d in _META + _PROFILE + _ANNUAL]
    for m, spec in _MODEL.items():
        if model in (None, m):
            for c, g, d in spec:
                if not any(r['column'] == c for r in rows):
                    rows.append(dict(column=c, group=g, description=d, models=m))
                else:
                    for r in rows:
                        if r['column'] == c and r['models'] not in ('both', m):
                            r['models'] = 'both'
    return pd.DataFrame(rows)


def config_fingerprint(config_dict: dict) -> str:
    return hashlib.sha256(json.dumps(config_dict, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _key(*parts) -> str:
    return hashlib.sha256('|'.join('' if p is None else str(p) for p in parts).encode()).hexdigest()[:20]


def _meta(model_name, version, preset, cfg, entity_id, run_id, as_of, horizon, exog_mode, resolution):
    fp = config_fingerprint(cfg)
    as_of = None if as_of is None else pd.Timestamp(as_of)
    return dict(summary_key=_key(entity_id, model_name, version, fp, as_of, horizon, exog_mode),
                entity_id=entity_id, run_id=run_id, model=model_name, model_version=version, preset=preset,
                config_fingerprint=fp, summary_schema_version=SUMMARY_SCHEMA_VERSION, as_of=as_of,
                horizon_hours=np.nan if horizon is None else int(horizon), exog_mode=exog_mode,
                target_resolution=np.nan if resolution is None else float(resolution))


def failed_row(model_name, version, preset, cfg, entity_id, reason, run_id=None, as_of=None, horizon=None,
               exog_mode='none') -> dict:
    """Row for a series that could not be fitted or summarised: metadata, status 'failed', the reason, NaN elsewhere."""
    row = {c: np.nan for c in columns(model_name)}
    row.update(_meta(model_name, version, preset, cfg, entity_id, run_id, as_of, horizon, exog_mode, None))
    row.update(status='failed', reason=str(reason), model_fields_status='not computed: series failed',
               profile_status='not_computed', summary_schema_version=SUMMARY_SCHEMA_VERSION,
               profile_schema_version=SCHEMA_VERSION)
    return row


def build_row(model, entity_id=None, as_of=None, horizon=None, run_id=None, diag=None) -> dict:
    """Summary row of a fitted model (see the module docstring). ``model`` provides ``_summary_parts()``."""
    info = model._summary_parts()
    issue = info['issue']
    as_of = issue if as_of is None else pd.Timestamp(as_of)
    y = info['y']
    if as_of.tz is None and y.index.tz is not None:
        as_of = as_of.tz_localize(y.index.tz)
    row = {c: np.nan for c in columns(info['model'])}
    row.update(_meta(info['model'], info['version'], info['preset'], info['config'], entity_id, run_id, as_of,
                     horizon, info['exog_mode'], info['resolution']))
    used = y[y.index < as_of]
    used = used[np.isfinite(used.to_numpy(float))]
    row.update(history_start=used.index.min() if len(used) else pd.NaT,
               history_end=used.index.max() if len(used) else pd.NaT, n_observations=int(len(used)))
    prof = series_profile(y, as_of=as_of, additive=info['additive'])
    row.update(prof)
    status, reason = 'ok', ''
    if prof['profile_status'] != 'ok':
        status, reason = 'partial', f"profile: {prof['profile_reason']}"
    same = pd.Timestamp(as_of).tz_localize(None) == pd.Timestamp(issue).tz_localize(None)
    if same:
        row.update(info['state'])
        row.update(info['annual'])
        if diag is not None:
            row.update(model._summary_from_diag(diag))
            if not (row.get('fd_ok_share', 0) > 0):
                status = 'partial'
                reason = (reason + '; ' if reason else '') + 'no model forecast (fallback or insufficient history)'
        row['model_fields_status'] = 'ok' if horizon is not None else 'ok (state only: no horizon given)'
    else:
        row['model_fields_status'] = (f'not available: the model state is at {pd.Timestamp(issue).date()}, '
                                      f'not at as_of; refit on history before as_of for model fields')
        status = 'partial'
        reason = (reason + '; ' if reason else '') + 'model fields describe a different as_of'
    row.update(status=status, reason=reason)
    return {c: row.get(c, np.nan) for c in columns(info['model'])}


def annual_fields(st, has_shape: bool) -> dict:
    """Shared annual summary fields from an annual state dict (None = off)."""
    if not st:
        return dict(annual_mode='off', annual_established_at=pd.NaT, annual_weight_l1=0.0, annual_weight_l3=0.0,
                    annual_shape_weight_l1=0.0 if has_shape else np.nan,
                    annual_shape_weight_l3=0.0 if has_shape else np.nan, annual_accepted='', annual_reasons='')
    wm = st.get('wM', st.get('w'))
    ws = st.get('wS')
    rep = st.get('report') or []
    acc = [f"{r.get('component', 'retrieval')}:{r.get('lead_group')}:{r.get('applied_weight', r.get('weight'))}" for r in rep
           if r.get('accepted')]
    why = {}
    for r in rep:                                   # the selected (best) candidate of each component and lead group
        k = f"{r.get('component', 'retrieval')}:{r.get('lead_group')}"
        if r.get('selected') or r.get('accepted') or k not in why:
            why[k] = r.get('reason', '') or ('accepted' if r.get('accepted') else 'not selected')
    return dict(annual_mode=st.get('mode') or 'auto',
                annual_established_at=pd.NaT if not st.get('established_at') else pd.Timestamp(st['established_at']),
                annual_weight_l1=float(wm[0]), annual_weight_l3=float(wm[2]),
                annual_shape_weight_l1=float(ws[0]) if has_shape and ws is not None else np.nan,
                annual_shape_weight_l3=float(ws[2]) if has_shape and ws is not None else np.nan,
                annual_accepted='; '.join(acc), annual_reasons='; '.join(f'{k}={v}' for k, v in why.items()))


_TEXT = {'summary_key', 'entity_id', 'run_id', 'model', 'model_version', 'preset', 'config_fingerprint',
         'summary_schema_version', 'exog_mode', 'status', 'reason', 'model_fields_status', 'profile_schema_version',
         'profile_status', 'profile_reason', 'timezone', 'clock_policy', 'source_quality_flags', 'error_risk_method',
         'profile_notes', 'annual_mode', 'annual_accepted', 'annual_reasons'}
_TIME = {'as_of', 'history_start', 'history_end', 'hist_first', 'hist_last', 'hist_last_complete_day', 'affogato_fit_end',
         'crepe_cut', 'annual_established_at'}
_BOOL = {'duplicates_found', 'off_grid_found', 'invalid_values_found', 'additive_target'}


def column_types(model: str) -> dict:
    """Column -> 'string' | 'timestamp' | 'boolean' | 'double' (for typed storage, e.g. a Spark DDL schema)."""
    return {c: 'string' if c in _TEXT else 'timestamp' if c in _TIME else 'boolean' if c in _BOOL else 'double'
            for c in columns(model)}


def ddl(model: str) -> str:
    """Spark/SQL DDL schema string of the summary row (no Spark import needed)."""
    return ', '.join(f'`{c}` {t}' for c, t in column_types(model).items())


def to_json(row: dict) -> str:
    """One summary row as JSON: timestamps ISO 8601 (zone dropped), NaN -> null; parse with ddl(model)."""
    def conv(v):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return None
        if isinstance(v, pd.Timestamp):
            return None if pd.isna(v) else v.tz_localize(None).isoformat() if v.tz is not None else v.isoformat()
        if v is pd.NaT:
            return None
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v) if np.isfinite(v) else None
        if isinstance(v, (np.bool_,)):
            return bool(v)
        return v
    return json.dumps({k: conv(v) for k, v in row.items()})

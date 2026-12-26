"""Adaptive annual memory (AAM) for Affogato: offline establishment and serving rules.

The experts are in affogato._engine.annual (prior-year magnitude, prior-year shape template). This module decides,
per entity, whether they are used:

Establishment (fit with annual_memory='auto', repeated at refits every annual_reestablish_months): the model's own
engine forecasts the last ``annual_selection_days`` completed days (out of sample: every day is served by a refit cut
on or before its issue day) for the native configuration and for each candidate weight. Staged, per lead group
(lead days 1-2, 3-7):
  1. magnitude: the candidate with the lowest daily-total error is accepted when its gain >= annual_min_gain, hourly
     NMAE does not get worse by more than annual_max_nmae_loss, peak hits do not drop by more than
     annual_max_peak_loss, it wins (daily total) in >= annual_min_fold_wins of 4 chronological folds and the expert had
     support on >= annual_min_days validation days; winning 3 of 4 folds (not 4 of 4) halves the accepted weight;
  2. shape (with the chosen magnitude): the same, with hourly NMAE as the primary measure (gain >=
     annual_min_shape_gain) and the daily total allowed to get worse by at most 0.5%.
Anything that fails stays native: weight 0.

Serving: the native engine is always kept with its own residual correction and quantiles. A second engine carries the
accepted weights and its own residual / quantile history (errors of the forecasts it would have issued). For each
lead day, the annual engine's row is used only when an accepted component has support on that target day; otherwise
the forecast is the native engine's row, bit-identical to annual_memory='off'. Past days on which an annual
component had no support enter the annual engine's history with that component native (its errors are those of the
forecasts it would have issued). No sine/cosine terms, no penalty on old analogues.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._engine.annual import cached_proposals
from ._engine.base import _cuts_ending

LEAD_GROUPS = ((1, 2), (3, 7))
_ID = 'series'


def expand7(w):
    if isinstance(w, (int, float)):
        return (float(w),) * 7
    w = [float(x) for x in w]
    return tuple(w + [w[-1]] * (7 - len(w)))


def _corrector(engine_factory, c, wM, wS):
    eng = engine_factory(c, expand7(wM), expand7(wS))
    return eng.estimator.short_model            # ResidualBiasCorrector(DailyShapeRegressor(...))


def establish(model, engine_factory):
    """Run the establishment on a fitted model. Returns dict(wM, wS, report, established_at, n_days)."""
    c = model.config
    base = model._est
    M = base._arrays(model._panel, entity=_ID)
    end = base.train_end_
    cuts = _cuts_ending(end + pd.Timedelta(days=1))
    dt, y, valid = M['dt'], M['y'], M['valid']
    V = np.flatnonzero(valid & (dt > end - pd.Timedelta(days=c.annual_selection_days)) & (dt <= end))
    leads = [L for L in range(1, 8) if L < c.switch_lead]
    wM, wS = [0.] * 7, [0.] * 7
    report = []
    if len(V) < c.annual_min_days:
        report.append(dict(component='all', lead_group='1-7', weight=0., accepted=False,
                           reason=f'only {len(V)} complete validation days (< annual_min_days)'))
        return dict(wM=tuple(wM), wS=tuple(wS), report=report, established_at=end.isoformat(), n_days=int(len(V)))
    sd = y[V].sum(1).mean()
    sh = np.nanmax(y[V])
    fold_idx = np.zeros(len(V), int)
    for k, f in enumerate(np.array_split(np.arange(len(V)), 4)):
        fold_idx[f] = k
    shared = {}

    def run(L, a, b):
        cache = shared.setdefault(L, {})
        ctx = dict(cuts=cuts, strict_quarter=False, cache={}, base=dict(cuts=cuts, strict_quarter=False, cache=cache))
        F = _corrector(engine_factory, c, a, b)._entity_hourly(M, L, ctx)
        p = ctx['base']['parts']
        return F[V], p['useM'][V], p['useS'][V]

    native = {L: run(L, 0., 0.)[0] for L in leads}

    def score(F, Fn):
        ok = np.isfinite(F).all(1) & np.isfinite(Fn).all(1)
        a = y[V]
        de = np.abs(F.sum(1) - a.sum(1)) / sd
        dn = np.abs(Fn.sum(1) - a.sum(1)) / sd
        me = np.abs(F - a).mean(1) / sh
        mn = np.abs(Fn - a).mean(1) / sh
        he = (np.abs(F.argmax(1) - a.argmax(1)) <= 2).astype(float)
        hn = (np.abs(Fn.argmax(1) - a.argmax(1)) <= 2).astype(float)
        return ok, de, dn, me, mn, he, hn

    def gate(rows, primary):
        ok = np.concatenate([r[0] for r in rows])
        cat = [np.concatenate([r[k] for r in rows])[ok] for k in range(1, 7)]
        de, dn, me, mn, he, hn = cat
        fold_of = np.concatenate([fold_idx[r[0]] for r in rows])
        g_d = 1 - de.mean() / dn.mean() if dn.mean() > 0 else -np.inf
        g_m = 1 - me.mean() / mn.mean() if mn.mean() > 0 else -np.inf
        p_d = he.mean() - hn.mean()
        a, b = (de, dn) if primary == 'daily' else (me, mn)
        wins = sum(1 for k in range(4) if (fold_of == k).any() and a[fold_of == k].mean() < b[fold_of == k].mean())
        return dict(daily_gain=float(g_d), nmae_gain=float(g_m), peak_pp=float(100 * p_d), fold_wins=int(wins),
                    n_rows=int(ok.sum()))

    for lo, hi in LEAD_GROUPS:
        gl = [L for L in leads if lo <= L <= hi]
        if not gl:
            continue
        gname = f'{lo}-{hi}'
        # ---- stage 1: magnitude
        best = None
        for w in c.annual_grid:
            out = {L: run(L, w, 0.) for L in gl}
            sup = int(sum(out[L][1].sum() for L in gl) / len(gl))
            st = gate([score(out[L][0], native[L]) for L in gl], 'daily')
            st.update(component='magnitude', lead_group=gname, weight=w, support_days=sup)
            report.append(st)
            if best is None or st['daily_gain'] > best['daily_gain']:
                best = st
        acc, why = _accept(best, c, 'daily')
        best.update(accepted=acc, reason=why, selected=True)
        chosen_m = 0.
        if acc:
            chosen_m = best['weight'] * (1. if best['fold_wins'] == 4 else .5)
            best['applied_weight'] = chosen_m
            for L in gl:
                wM[L - 1] = chosen_m
        # ---- stage 2: shape (given the chosen magnitude)
        ref = {L: (run(L, chosen_m, 0.)[0] if chosen_m > 0 else native[L]) for L in gl}
        best = None
        for w in c.annual_grid:
            out = {L: run(L, chosen_m, w) for L in gl}
            sup = int(sum(out[L][2].sum() for L in gl) / len(gl))
            st = gate([score(out[L][0], ref[L]) for L in gl], 'nmae')
            st.update(component='shape', lead_group=gname, weight=w, support_days=sup)
            report.append(st)
            if best is None or st['nmae_gain'] > best['nmae_gain']:
                best = st
        acc, why = _accept(best, c, 'nmae')
        best.update(accepted=acc, reason=why, selected=True)
        if acc:
            ws = best['weight'] * (1. if best['fold_wins'] == 4 else .5)
            best['applied_weight'] = ws
            for L in gl:
                wS[L - 1] = ws
    return dict(wM=tuple(wM), wS=tuple(wS), report=report, established_at=end.isoformat(), n_days=int(len(V)))


def _accept(st, c, primary):
    if st['support_days'] < c.annual_min_days:
        return False, f"expert had support on {st['support_days']} validation days (< {c.annual_min_days})"
    if primary == 'daily':
        if st['daily_gain'] < c.annual_min_gain:
            return False, f"daily-total gain {100 * st['daily_gain']:.1f}% < {100 * c.annual_min_gain:.0f}%"
    else:
        if st['nmae_gain'] < c.annual_min_shape_gain:
            return False, f"NMAE gain {100 * st['nmae_gain']:.1f}% < {100 * c.annual_min_shape_gain:.0f}%"
        if st['daily_gain'] < -.005:
            return False, f"daily-total loss {-100 * st['daily_gain']:.1f}% > 0.5%"
    if st['nmae_gain'] < -c.annual_max_nmae_loss:
        return False, f"NMAE loss {-100 * st['nmae_gain']:.1f}% > {100 * c.annual_max_nmae_loss:.0f}%"
    if st['peak_pp'] < -100 * c.annual_max_peak_loss:
        return False, f"peak-hit loss {-st['peak_pp']:.1f} pp > {100 * c.annual_max_peak_loss:.0f} pp"
    if st['fold_wins'] < c.annual_min_fold_wins:
        return False, f"won {st['fold_wins']} of 4 folds (< {c.annual_min_fold_wins})"
    return True, 'accepted'


def availability(M, L, i, years, wM, wS):
    """Whether each accepted component has support for target day index i at lead L."""
    P = cached_proposals(M, L, years)
    m_ok = wM > 0 and bool(np.isfinite(P['A'][i]))
    s_ok = wS > 0 and bool(np.isfinite(P['T'][i]).all())
    return dict(magnitude=m_ok, shape=s_ok, A=float(P['A'][i]), growth=float(P['growth'][i]),
                years=int(P['years'][i]), mag_support=int(P['mag_support'][i]), shape_support=int(P['shape_support'][i]))

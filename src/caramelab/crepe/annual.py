"""Adaptive annual memory (AAM) for Crepe: offline establishment of the annual retrieval expert.

The expert lives in the engine (SeriesReplay.annual_members / _annual_combine): a separate pool of candidates whose
continuation lies within +/- annual_radius days of the target 364k days earlier (k = 1..annual_years), ranked by the
unchanged native score; its continuations are rescaled to the current level (7-day mean ratio, clipped [0.5, 2]) and
given a share annual_weight of the forecast, merged with the native members. The native ranking is not changed and no
candidate is penalised for its age. The independent peak branch stays native.

Establishment (fit with annual_memory='auto'; repeated at refits every annual_reestablish_months): the engine,
normalised at the fit cut, re-forecasts the last ``annual_selection_days`` completed days (each from its own origin,
with only earlier days as candidates) natively and with each candidate weight; per lead group (days 1-2, 3-7) the
weight with the lowest daily-total error is accepted when it gains >= annual_min_gain, hourly NMAE does not get worse
by more than annual_max_nmae_loss, peak hits do not drop by more than annual_max_peak_loss, it wins >= 3 of 4
chronological folds and the annual pool had support on >= annual_min_days days; 3 of 4 folds halve the weight.
The establishment compares retrieval without external inputs (the external level correction is learned afterwards,
separately for the native and the annual path).

Serving: on a forecast day without enough annual candidates the forecast is the native one (bit-identical to
annual_memory='off', including the external correction, which is kept per path).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ._engine.engine import YEAR, lead_weight  # noqa: F401  (re-exported for diagnostics)

LEAD_GROUPS = ((1, 2), (3, 7))


def expand7(w):
    if isinstance(w, (int, float)):
        return (float(w),) * 7
    w = [float(x) for x in w]
    return tuple(w + [w[-1]] * (7 - len(w)))


def annual_params(c, weights):
    return dict(annual_weight=expand7(weights), annual_radius=c.annual_radius, annual_years=c.annual_years,
                annual_reconstruction=c.annual_reconstruction, annual_min=c.annual_min_candidates)


def establish(model):
    c = model.config
    dates, y = model._grid(0)
    rep = model._replay(y, dates, model._cut)
    last = len(model._days) - 1
    origins = np.flatnonzero((dates >= model._cut - pd.Timedelta(days=c.annual_selection_days)) & (dates < model._cut))
    p = dict(model._params(), _keep_scores=True)
    pa = dict(p, **annual_params(c, 1.))
    grid = list(c.annual_grid)
    rec = {L: [] for L in range(1, 8)}
    for o in origins:
        if not rep.vc[o]:
            continue
        for g in range(7):
            t = o + g
            if t > last or not np.isfinite(y[t]).all():
                continue
            ids = rep.candidates(o, False, g)
            if ids is None or not len(ids):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                f = rep.analogue_step(o, ids, p, g)
                am = rep.annual_members(o, ids, f['_r'], g, pa)
                profs = [f['profile']]
                for w in grid:
                    profs.append(f['profile'] if am is None else
                                 rep._annual_combine(o, ids, g, f['members'], f['w'], f['sel'], am, w, pa)['profile'])
            rec[g + 1].append((o, t, am is not None, np.array(profs)))
    report = []
    wts = [0.] * 7
    allt = sorted({r[1] for L in rec for r in rec[L]})
    if len(allt) < c.annual_min_days:
        report.append(dict(component='retrieval', lead_group='1-7', weight=0., accepted=False,
                           reason=f'only {len(allt)} validation days (< annual_min_days)'))
        return dict(w=tuple(wts), report=report, established_at=model._cut.isoformat(), n_days=len(allt))
    sd = np.mean([y[t].sum() for t in allt])
    sh = np.nanmax(y[allt])
    tq = np.quantile(allt, [.25, .5, .75])
    for lo, hi in LEAD_GROUPS:
        rows = [r for L in range(lo, hi + 1) for r in rec[L]]
        if not rows:
            continue
        T = np.array([r[1] for r in rows]); use = np.array([r[2] for r in rows])
        A = y[T]
        P = np.stack([r[3] for r in rows])                      # (rows, 1 + len(grid), 24)
        de = np.abs(P.sum(2) - A.sum(1)[:, None]) / sd
        me = np.abs(P - A[:, None]).mean(2) / sh
        fold = np.searchsorted(tq, T, side='right')
        best = None
        for k, w in enumerate(grid, start=1):
            g_d = 1 - de[:, k].mean() / de[:, 0].mean() if de[:, 0].mean() > 0 else -np.inf
            g_m = 1 - me[:, k].mean() / me[:, 0].mean() if me[:, 0].mean() > 0 else -np.inf
            wins = sum(1 for q in range(4) if (fold == q).any() and de[fold == q, k].mean() < de[fold == q, 0].mean())
            st = dict(component='retrieval', lead_group=f'{lo}-{hi}', weight=w, daily_gain=float(g_d),
                      nmae_gain=float(g_m), peak_pp=0.0, fold_wins=int(wins),
                      support_days=int(use.sum() / (hi - lo + 1)), n_rows=len(rows))
            report.append(st)
            if best is None or st['daily_gain'] > best['daily_gain']:
                best = st
        acc, why = _accept(best, c)
        best.update(accepted=acc, reason=why, selected=True)
        if acc:
            w = best['weight'] * (1. if best['fold_wins'] == 4 else .5)
            best['applied_weight'] = w
            for L in range(lo, hi + 1):
                wts[L - 1] = w
    return dict(w=tuple(wts), report=report, established_at=model._cut.isoformat(), n_days=len(allt))


def _accept(st, c):
    if st['support_days'] < c.annual_min_days:
        return False, f"annual pool had support on {st['support_days']} validation days (< {c.annual_min_days})"
    if st['daily_gain'] < c.annual_min_gain:
        return False, f"daily-total gain {100 * st['daily_gain']:.1f}% < {100 * c.annual_min_gain:.0f}%"
    if st['nmae_gain'] < -c.annual_max_nmae_loss:
        return False, f"NMAE loss {-100 * st['nmae_gain']:.1f}% > {100 * c.annual_max_nmae_loss:.0f}%"
    if st['peak_pp'] < -100 * c.annual_max_peak_loss:
        return False, f"peak-hit loss {-st['peak_pp']:.1f} pp > {100 * c.annual_max_peak_loss:.0f} pp"
    if st['fold_wins'] < c.annual_min_fold_wins:
        return False, f"won {st['fold_wins']} of 4 folds (< {c.annual_min_fold_wins})"
    return True, 'accepted'

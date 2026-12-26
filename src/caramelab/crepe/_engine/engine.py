"""Per-series analogue engine: one series' history, its normalised context features and the forecast steps.

Time convention: o is the forecast origin (the day after the issue day): a forecast from origin o uses only days < o.
Lead L = g + 1: the target day is o + g. The analogue for candidate context c is the day c + g, so only candidates with
c + g <= o - 1 (already observed) are used. This module is the numerical engine; the public API wraps it unchanged.
"""
import numpy as np

from ._features import make_features, fit_features, distances
from ._gates import gate
from ._peak import peak_arrays, distributions, decide

CONTEXT_DAYS = 28          # complete prior days needed to issue a forecast (contexts are 28 days long)
YEAR = 364                 # weekday-aligned year lag of the annual memory expert
RELIABILITY_POOL = 20      # nearest (ungated) analogues whose errors feed the reliability memory


def lead_weight(w, L):
    """Weight for lead day L from a float or a sequence of per-lead values (lead days 1..7)."""
    if isinstance(w, (int, float)):
        return float(w)
    w = tuple(w)
    return float(w[min(L, len(w)) - 1])


def complete_context(y, L=CONTEXT_DAYS, max_missing=0):
    """vc[i] is True when the L days before day i are complete (at most max_missing of them missing, and the last one,
    day i - 1, always complete)."""
    full = np.isfinite(y).all(1).astype(int)
    n = np.convolve(full, np.ones(L, int), 'valid')[:-1]
    vc = np.r_[np.zeros(L, bool), n >= L - max_missing]
    if max_missing:
        vc[1:] &= full[:-1].astype(bool)
    return vc


class SeriesReplay:
    """Holds one series' history, fitted scaling and its context features."""

    def __init__(self, y, dt, cut, *, distance='hybrid', need_features=True, max_missing=0):
        self.y = np.asarray(y, float)
        self.dt = dt
        self.ok = np.isfinite(self.y).all(1)
        self.max_missing = int(max_missing)
        self.nan_aware = self.max_missing > 0
        self.vc = complete_context(self.y, max_missing=self.max_missing)
        self.means = self.y.mean(1)
        train = np.asarray(dt < cut)
        self.scale = float(np.nanmax(self.y[train])) if np.isfinite(self.y[train]).any() else np.nan
        if not (np.isfinite(self.scale) and self.scale > 0):
            raise ValueError('series has no positive value before the training cut')
        self.train = train
        self.distance = distance
        if need_features:
            self.Fz = fit_features(make_features(self.y, self.nan_aware), self.vc & train, self.scale)
        self.peak = peak_arrays(self.y)
        self.weekend = np.asarray(dt.day_of_week >= 5)
        n = len(self.y)
        self.loss = np.zeros(n); self.count = np.zeros(n); self.gl = 0.; self.gc = 0

    # ---------- candidates ----------
    def candidates(self, i, require_aligned=True, g=0):
        """Candidate origins c (newest first) with a usable context and an observed continuation day c + g <= i - 1."""
        a = np.arange(i - 1 - g, -1, -1)
        ids = a[self.vc[a] & self.ok[a + g]]
        if not len(ids) or (require_aligned and not np.any((i - ids) % 28 == 0)):
            return None
        return ids

    # ---------- analogue profile ----------
    def analogue_step(self, i, ids, p, g=0, extra=None):
        """Forecast from origin i for day i + g. p: dict of Crepe parameters. extra: optional (len(ids),)
        distance added to the native multiresolution distance (external conditioning; see conditioning.py).
        Returns a dict with profile, envelope and diagnostics."""
        y, means, s = self.y, self.means, self.scale
        D = distances(self.Fz, i, ids, self.distance, self.nan_aware)
        d = np.asarray(p['resolution_weights'], float) @ D
        if extra is not None:
            d = d + extra
        age = (i - ids).astype(float)
        prior = max(self.gl / self.gc if self.gc else .1, 1e-6)
        rel = (self.loss[ids] + 5 * prior) / (self.count[ids] + 5) / prior
        prev = means[i - 8:i - 1]
        if np.isnan(prev).any():
            prev = prev[np.isfinite(prev)]
        drift = abs(means[i - 1] - prev.mean()) / max(prev.std(), .01 * s) if len(prev) else 0.
        basej = np.argsort(d, kind='stable')[:RELIABILITY_POOL]
        G = gate(age, rel, drift, use_age=p['use_age_gate'], age_halflife=p['age_halflife'],
                 use_season=p['use_season_gate'], season_bandwidth=p['season_bandwidth'],
                 use_reliability=p['use_reliability_gate'], reliability_lambda=p['reliability_lambda'],
                 use_drift=p['use_drift_gate'])
        r = (.01 + d) / G
        cm = p.get('calendar_match', 'none')
        if cm != 'none' and p.get('calendar_penalty', 0) > 0:      # continuation day type vs target day type
            T = self.day_types(cm, p.get('holidays'))
            r = r * (1 + p['calendar_penalty'] * (T[ids + g] != T[i + g]))
        j = np.argsort(r, kind='stable')[:p['n_analogues']]
        sel = ids[j]
        w = 1 / r[j]; w /= w.sum()
        shift = (means[i - 1] - means[sel - 1])[:, None]
        A1 = np.maximum(0, y[sel + g] + shift)
        p1 = w @ A1
        ess = 1 / (w @ w)
        disp = np.sqrt(np.mean(w @ ((A1 - p1) ** 2))) / s
        div = len(np.unique(sel // 7)) / len(j)
        conf = np.mean([1 / (1 + (w @ d[j]) / .5), 1 / (1 + disp / .1), ess / 20, 1 / (1 + drift), min(1, 2 * div)])
        rec = p['reconstruction']
        alpha = {'damped': p['damping_floor'] + (1 - p['damping_floor']) * conf, 'full': 1., 'none': 0.}[rec]
        A = np.maximum(0, y[sel + g] + alpha * shift)
        out = dict(profile=w @ A, lower=A.min(0), upper=A.max(0), sel=sel, w=w, conf=conf, alpha=alpha,
                   drift=drift, basej=ids[basej], members=A, ess=ess, disp=disp, div=div,
                   dist=float(w @ d[j]), annual_used=False, dist_res=D[:, j] @ w)
        if p.get('_keep_scores'):
            out['_r'] = r
        wa = lead_weight(p.get('annual_weight', 0.), g + 1)
        if wa > 0:
            am = self.annual_members(i, ids, r, g, p)
            if am is not None:
                out.update(self._annual_combine(i, ids, g, A, w, sel, am, wa, p))
        return out

    # ---------- annual memory expert (optional; off unless p['annual_weight'] > 0) ----------
    def annual_members(self, i, ids, r, g, p):
        """The annual expert's members: candidates whose continuation day lies within +/- annual_radius days of the
        target day 364k days earlier (k = 1..annual_years), ranked by the native score r (the native ranking is not
        changed). None when fewer than annual_min candidates qualify (then the forecast is the native one)."""
        t = i + g
        cont = ids + g
        R, K = p.get('annual_radius', 14), p.get('annual_years', 2)
        m = np.zeros(len(ids), bool)
        for k in range(1, K + 1):
            m |= np.abs(cont - (t - YEAR * k)) <= R
        m &= np.isfinite(r)
        idx = np.flatnonzero(m)
        if len(idx) < p.get('annual_min', 10):
            return None
        aj = idx[np.argsort(r[idx], kind='stable')[:p['n_analogues']]]
        aw = 1 / r[aj]
        return dict(aj=aj, aw=aw / aw.sum(), pool=len(idx), dist=r[aj])

    def _annual_combine(self, i, ids, g, A, w, sel, am, wa, p):
        """Combine native members (weights w) and annual members (weights am['aw']) with annual mass wa.
        annual_reconstruction 'none': continuations as observed (members shared with the native pool are merged);
        'ratio': each annual continuation scaled by the ratio of the 7-day mean level before the origin to the 7-day
        mean before the candidate (clipped [0.5, 2])."""
        y, means = self.y, self.means
        asel = ids[am['aj']]
        if p.get('annual_reconstruction', 'none') == 'ratio':
            cur = np.nanmean(means[i - 7:i])
            past = np.array([np.nanmean(means[c - 7:c]) for c in asel])
            k = np.clip(np.where(past > 0, cur / np.where(past > 0, past, 1.), 1.), .5, 2.)
            B = np.maximum(0, y[asel + g] * k[:, None])
            allsel = np.r_[sel, asel]
            W = np.r_[(1 - wa) * w, wa * am['aw']]
            Mb = np.vstack([A, B])
        else:
            allsel, inv = np.unique(np.r_[sel, asel], return_inverse=True)
            W = np.bincount(inv, weights=np.r_[(1 - wa) * w, wa * am['aw']])
            row = {s: np.maximum(0, y[s + g]) for s in asel}
            row.update({s: A[q] for q, s in enumerate(sel)})        # a shared member keeps its native row
            Mb = np.array([row[s] for s in allsel])
        W = W / W.sum()
        return dict(profile=W @ Mb, lower=Mb.min(0), upper=Mb.max(0), members=Mb, w=W, sel=allsel,
                    annual_used=True, annual_pool=am['pool'], annual_ess=float(1 / (am['aw'] @ am['aw'])),
                    annual_mass=wa, annual_dist=float(am['aw'] @ am['dist']), annual_sel=asel, annual_w=am['aw'],
                    ess=float(1 / (W @ W)))

    def day_types(self, mode, holidays=None):
        """Calendar type of each day index (extended 8 days past the data): 'daytype' = weekday / Saturday /
        Sunday-or-holiday; 'weekday' = day of week with holidays counted as Sunday."""
        key = (mode, None if holidays is None else len(holidays))
        if getattr(self, '_dtypes_key', None) != key:
            import pandas as pd
            days = pd.date_range(self.dt[0], periods=len(self.y) + 8, freq='D')
            dow = np.asarray(days.day_of_week)
            hol = np.isin(days.values, pd.to_datetime(list(holidays)).values) if holidays else np.zeros(len(days), bool)
            t = np.where(dow < 5, 0, np.where(dow == 5, 1, 2)) if mode == 'daytype' else dow.copy()
            t[hol] = 2 if mode == 'daytype' else 6
            self._dtypes, self._dtypes_key = t, key
        return self._dtypes

    def observe(self, i, pool):
        """After day i is complete, credit each pooled analogue with its reconstruction error (unit alpha)."""
        if not self.ok[i]:
            return
        y, means, s = self.y, self.means, self.scale
        aa = np.maximum(0, y[pool] + (means[i - 1] - means[pool - 1])[:, None])
        err = np.sqrt(np.mean(((aa - y[i]) / s) ** 2, axis=1))
        self.loss[pool] += err; self.count[pool] += 1; self.gl += err.sum(); self.gc += len(err)

    # ---------- peak branch ----------
    def peak_step(self, i, ids, sel, w, method, tolerance=2, profile=None, g=0):
        if method == 'profile':
            return dict(peak_hour=int(np.argmax(profile)), peak_prob=np.nan, dist=None)
        P = distributions(self.peak, self.weekend, i, ids, sel, w, [method], g=g,
                          ok=self.ok if self.nan_aware else None)[method]
        h, mass = decide(P, tolerance, tie_break=(method != 'mix'))
        return dict(peak_hour=h, peak_prob=mass, dist=P)

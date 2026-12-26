"""External conditioning for Crepe (optional; see crepe.exog for the data contract).

Retrieval term. For origin o, step g (target day o + g, lead L = g + 1) and candidate origin c (continuation day c + g):
    d(c) = native multiresolution distance + exog_weight * T(c)
    T(c) = sum_k w_k * T_k(c) / sum_k w_k,   T_k(c) = mean_h |z_k(c + g, h) - q_k(h)| / median over the candidate pool
where z_k are hourly values of variable k standardised by the median and interquartile range of observations before
the refit cut, q_k is the target day's profile as known at issue (latest forecast issued at least L days before), and
w_k = |Spearman rho| of the variable's daily mean with the daily total before the cut, set to 0 below exog_min_rho and
scaled to a maximum of 1 (exog_relevance=True), else 1. Candidates are then chosen exactly as without external inputs,
so the reconstruction, the scenario range and the peak branch act on an external-aware selection.
Optional (off by default):
    + exog_runup_weight * R(c)   sustained conditions: mean over the days o .. o+g-1 between the issue and the target
                                 of |daily mean z_k(c + j) - issued daily mean q_k(o + j)|, combined as above (g >= 1;
                                 uses only days up to the target, so forecasts do not depend on the requested horizon)
    + exog_category_weight * C(c)  day-level binary / categorical / cyclical retrieval variables: mismatch (0/1) or
                                 circular distance |d| / (period / 2) between the target day's value (as known at issue)
                                 and the candidate's continuation day, weighted by the variable's effect on the daily
                                 total before the cut (|difference of means| / sd for binary, correlation ratio for
                                 categories, max |Spearman rho| of sine / cosine for cyclical; 0 below exog_min_rho or
                                 with fewer than 3 training days in a level).

Magnitude correction. With B the forecast daily total and E the actual one, r = log(E + eps) - log(B + eps)
(eps = 5 % of the mean daily total before the cut). A ridge regression (penalty exog_correction_alpha, standardised
columns) of r on the external daily features of the target day (as known at issue) is fitted on the
exog_correction_window days ending at the issue day, using the model's own past forecasts (a backtest over the
exog_backtest_days before the fit cut, re-normalised at each quarter start as the live model is). The prediction r^ is
clipped to the training range of r and applied as F' = F * exp(r^) only when, over the last exog_gate_window days,
the corrected errors were smaller than the uncorrected ones (adaptive gate, at least exog_gate_min_days days).
"""
import warnings

import numpy as np
import pandas as pd


def _nanmean(a, axis):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _combine(T, w, active, min_cov=.5):
    """(n_cand, K) per-variable distances -> (n_cand,) relevance-weighted mean of pool-median-normalised distances."""
    keep = active & (np.isfinite(T).mean(0) >= min_cov) & (w > 0)
    if not keep.any():
        return None
    T = T[:, keep]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(np.where(T > 1e-12, T, np.nan), 0)
    T = T / np.where(np.isfinite(med) & (med > 0), med, 1.)
    ww = w[keep]
    num = np.nansum(T * ww, 1)
    den = np.sum(np.isfinite(T) * ww, 1)
    out = np.divide(num, den, out=np.full(len(T), np.nan), where=den > 0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        fill = np.nanmedian(out) if np.isfinite(out).any() else 1.
    return np.where(np.isfinite(out), out, fill)


class _ByLead(dict):
    """Per-lead arrays computed on first use (leads beyond those listed cost nothing until requested)."""

    def __init__(self, fn, leads):
        super().__init__()
        self._fn = fn
        for L in leads:
            self[L] = fn(L)

    def __missing__(self, L):
        self[L] = v = self._fn(L)
        return v


class RetrievalTerm:
    """Standardised external profiles of a series' day grid for one refit cut."""

    def __init__(self, table, variables, days, cut, E, relevance=True, min_rho=.1, leads=(1, 2), day_variables=()):
        self.K = len(variables)

        def stack(arrs):
            return np.stack(arrs, 2) if arrs else np.zeros((len(days), 24, 0))
        X = stack([table.hourly_obs(v, days) for v in variables])                  # (n, 24, K)
        train = np.asarray(days < cut)
        x = X[train].reshape(int(train.sum()) * 24, self.K)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            med = np.nanmedian(x, 0)
            iqr = np.nanquantile(x, .75, 0) - np.nanquantile(x, .25, 0)
            sd = np.nanstd(x, 0)
        self.med = med
        self.spread = np.where(iqr > 1e-9, iqr, np.where(sd > 1e-9, sd, np.nan))
        self.active = np.isfinite(self.spread)
        self.Z = (X - med) / self.spread
        spread = self.spread

        def at_lead(L):        # the inputs as forecast L days ahead, standardised; built on first use
            return (stack([table.hourly_at_lead(v, days, L) for v in variables]) - med) / spread
        self.Q = _ByLead(at_lead, leads)
        daily = _nanmean(self.Z, 1)
        self.w = np.ones(self.K)
        self.rho = np.full(self.K, np.nan)
        if relevance:
            m = train & np.isfinite(E)
            rho = np.zeros(self.K)
            for k in range(self.K):
                ok = m & np.isfinite(daily[:, k])
                if ok.sum() >= 30:
                    r = abs(pd.Series(daily[ok, k]).rank().corr(pd.Series(E[ok]).rank()))  # Spearman without scipy
                    rho[k] = r if np.isfinite(r) else 0.
            self.rho = rho.copy()
            rho = np.where(rho >= min_rho, rho, 0.)
            self.w = rho / rho.max() if rho.size and rho.max() > 0 else rho
        self.daily = daily
        self._day_init(table, list(day_variables), days, train, E, min_rho)

    def _day_init(self, table, dvars, days, train, E, min_rho):
        """Day-level binary / categorical / cyclical variables (opt-in): observed day values, issued day values by
        lead on demand, effect-size weights from the days before the cut."""
        self.dvars = dvars
        if not dvars:
            self.dw = np.zeros(0)
            return
        self.dobs = [table._daily_obs(v).reindex(days).to_numpy(object) for v in dvars]
        self._dlead = _ByLead(lambda L: [table._daily_at_lead(v, days, L).to_numpy(object) for v in dvars], ())
        m = np.asarray(train) & np.isfinite(E)
        e = E[m]
        w = np.zeros(len(dvars))
        for k, v in enumerate(dvars):
            x = self.dobs[k][m]
            ok = pd.notna(x)
            if ok.sum() < 30 or e[ok].std() <= 0:
                continue
            xe, ee = x[ok], e[ok]
            if v.type == 'cyclical':
                ang = 2 * np.pi * xe.astype(float) / v.period
                w[k] = max(abs(pd.Series(f(ang)).rank().corr(pd.Series(ee).rank())) for f in (np.sin, np.cos))
                continue
            levels, counts = np.unique(xe.astype(str), return_counts=True)
            if len(levels) < 2 or (counts < 3).any():
                continue
            lab = xe.astype(str)
            mu = np.array([ee[lab == lv].mean() for lv in levels])
            if len(levels) == 2:
                w[k] = abs(mu[1] - mu[0]) / ee.std()
            else:
                w[k] = np.sqrt(np.sum(counts * (mu - ee.mean()) ** 2) / np.sum((ee - ee.mean()) ** 2))
        w = np.where(np.isfinite(w) & (w >= min_rho), w, 0.)
        self.dw = w / w.max() if w.max() > 0 else w

    def day_term(self, o, g, ids):
        """(len(ids),) weighted day-level distance, or None (no variable with weight > 0, or target values missing)."""
        if not len(self.dvars) or self.dw.sum() <= 0:
            return None
        tgt = self._dlead[g + 1]
        num, den = np.zeros(len(ids)), 0.
        for k, v in enumerate(self.dvars):
            if self.dw[k] <= 0 or pd.isna(tgt[k][o + g]):
                continue
            c = self.dobs[k][ids + g]
            okc = pd.notna(c)
            if v.type == 'cyclical':
                dd = np.abs(c[okc].astype(float) - float(tgt[k][o + g])) % v.period
                dist = np.full(len(ids), .5)
                dist[okc] = np.minimum(dd, v.period - dd) / (v.period / 2)
            else:
                dist = np.ones(len(ids))
                dist[okc] = (c[okc].astype(str) != str(tgt[k][o + g])).astype(float)
            num += self.dw[k] * dist
            den += self.dw[k]
        return num / den if den > 0 else None

    def runup(self, o, g, ids):
        """Sustained-conditions distance over the days o .. o+g-1 (issued daily means vs the candidate's), or None."""
        if g < 1 or not self.K:
            return None
        q = np.stack([_nanmean(self.Q[j + 1][o + j], 0) for j in range(g)])          # (g, K)
        if not np.isfinite(q).any():
            return None
        c = self.daily[ids[:, None] + np.arange(g)[None]]                             # (n, g, K)
        T = _nanmean(np.abs(c - q[None]), 1)
        return _combine(T, self.w, self.active)

    def available(self, i, L):
        if not self.K:
            return all(pd.notna(t[i]) for t, w in zip(self._dlead[L], self.dw) if w > 0) if len(self.dvars) else True
        return bool(np.isfinite(self.Q[L][i]).any())

    def term(self, o, g, ids):
        """(len(ids),) distance of each candidate's continuation day to the target day, or None."""
        if not self.K:
            return None
        q = self.Q[g + 1][o + g]
        if not np.isfinite(q).any():
            return None
        T = _nanmean(np.abs(self.Z[ids + g] - q[None]), 1)
        return _combine(T, self.w, self.active)


def ridge_predict(A, b, xq, alpha):
    """Ridge on standardised columns with an unpenalised intercept; prediction for one query row."""
    mu, sd = A.mean(0), A.std(0)
    sd = np.where(sd > 1e-9, sd, 1.)
    Z = (A - mu) / sd
    bm = b.mean()
    beta = np.linalg.solve(Z.T @ Z + alpha * np.eye(A.shape[1]), Z.T @ (b - bm)) if A.shape[1] else np.zeros(0)
    return float(bm + ((xq - mu) / sd) @ beta), beta


class Correction:
    """Gated multiplicative correction of the daily level from the model's own past errors at lead L."""

    def __init__(self, r, X, L, alpha=30., window=365, min_obs=60, gate_window=56, gate_min=14):
        self.r, self.X, self.L = r, X, L
        self.alpha, self.window, self.min_obs = alpha, window, min_obs
        self.gate_window, self.gate_min = gate_window, gate_min
        self.ok = np.isfinite(r) & np.isfinite(X).all(1)
        self._rh = {}

    def rhat(self, i):
        """Out-of-sample prediction of r for day i (trained on days <= i - L), clipped to the training range."""
        if i in self._rh:
            return self._rh[i]
        out = np.nan
        if 0 <= i < len(self.r) and np.isfinite(self.X[i]).all():
            j = i - self.L
            lo = max(0, j - self.window + 1)
            tr = np.flatnonzero(self.ok[lo:j + 1]) + lo
            if len(tr) >= self.min_obs:
                if self.X.shape[1] == 0:
                    out = self.r[tr].mean()
                else:
                    out, _ = ridge_predict(self.X[tr], self.r[tr], self.X[i], self.alpha)
                out = float(np.clip(out, self.r[tr].min(), self.r[tr].max()))
        self._rh[i] = out
        return out

    def factor(self, i):
        """(multiplier for day i, raw r^, gate on/off)."""
        rh = self.rhat(i)
        if not np.isfinite(rh):
            return 1., rh, False
        j = i - self.L
        lo = max(0, j - self.gate_window + 1)
        hist = np.array([self.rhat(k) for k in range(lo, j + 1)])
        rr = self.r[lo:j + 1]
        m = np.isfinite(rr) & np.isfinite(hist)
        on = bool(m.sum() >= self.gate_min and np.mean((rr[m] - hist[m]) ** 2) < np.mean(rr[m] ** 2))
        return (float(np.exp(rh)) if on else 1.), rh, on

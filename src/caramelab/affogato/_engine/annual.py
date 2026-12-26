"""Adaptive annual memory (AAM) for Affogato: two independent experts built from observed prior-year days.

No sine/cosine (Fourier) terms and no penalty on old analogues. For a target day i forecast at lead L the issue day
is j = i - L, and every quantity below uses days <= j only (all prior-year days are about a year before i, so they are
observed long before the issue day; the growth ratio uses the 28 days ending at j).

Magnitude expert  A[i] = sum_k v_k * g_k * Mbar_k / sum_k v_k  over prior years k = 1..years with support, where
    Mbar_k = mean daily total over the 7 days centred on day i - 364k (same weekday, a year back; >= 5 valid days),
    g_k    = mean daily total of the 28 days ending at j / mean of the same 28 days 364k days earlier
             (>= 70% valid days in each), clipped to ratio_clip (a growth / level adjustment),
    v_k    = year_weights[k - 1] (recent years count more).
Shape expert  T[i] = weighted mean normalised hourly profile of the same-weekday days i - 364k + 7m, m = -2..2
    (weights (3 - |m|) x v_k; >= 3 valid days), so it sums to 1 like the native shape.

Days without enough support get NaN: the forecaster then keeps the native value for that component on that day.
"""
import numpy as np

YEAR = 364                 # weekday-aligned year lag (52 weeks); leap days need no special handling with it


def annual_proposals(M, L, years=2, mag_halfwidth=3, shape_weeks=2, growth_days=28, ratio_clip=(.5, 2.),
                     year_weights=(2., 1.), min_mag_days=5, min_shape_days=3, min_growth_frac=.7):
    """Annual magnitude A (n,), shape template T (n, 24) and support counts for every day of the entity arrays."""
    e, valid, rs, n = M['e'], M['valid'], M['rawshape'], M['n']
    A = np.full(n, np.nan)
    T = np.full((n, 24), np.nan)
    G = np.full(n, np.nan)
    yrs = np.zeros(n, int)
    msup = np.zeros(n, int)
    ssup = np.zeros(n, int)
    cs = np.r_[0., np.cumsum(np.where(valid, e, 0.))]
    cn = np.r_[0, np.cumsum(valid)]
    need = int(np.ceil(min_growth_frac * growth_days))

    def wmean(a, b):                    # mean of valid daily totals in days [a, b] (inclusive), count
        k = cn[b + 1] - cn[a]
        return ((cs[b + 1] - cs[a]) / k if k else np.nan), k

    offs = np.arange(-mag_halfwidth, mag_halfwidth + 1)
    weeks = np.arange(-shape_weeks, shape_weeks + 1)
    for i in range(n):
        j = i - L
        if j < growth_days:
            continue
        num = den = 0.
        tnum = np.zeros(24); tden = 0.
        used = gsum = 0
        for k in range(1, years + 1):
            a = i - YEAR * k
            vk = year_weights[k - 1] if k - 1 < len(year_weights) else year_weights[-1]
            if a - mag_halfwidth >= 0 and j - YEAR * k - growth_days + 1 >= 0:
                W = a + offs
                W = W[W <= j]
                W = W[valid[W]]
                cur, nc = wmean(j - growth_days + 1, j)
                past, npast = wmean(j - YEAR * k - growth_days + 1, j - YEAR * k)
                if len(W) >= min_mag_days and nc >= need and npast >= need and past > 0:
                    g = float(np.clip(cur / past, *ratio_clip))
                    num += vk * g * e[W].mean(); den += vk
                    msup[i] += len(W); used += 1; gsum += g
            D = a + 7 * weeks
            ok = (D >= 0) & (D <= j)
            D, wk = D[ok], (shape_weeks + 1 - np.abs(weeks[ok])).astype(float)
            okv = valid[D]
            D, wk = D[okv], wk[okv]
            if len(D):
                tnum += vk * (wk @ rs[D]); tden += vk * wk.sum(); ssup[i] += len(D)
        if den > 0:
            A[i] = num / den
            yrs[i] = used
            G[i] = gsum / used
        if ssup[i] >= min_shape_days and tden > 0:
            t = tnum / tden
            T[i] = t / t.sum() if t.sum() > 0 else np.nan
    return dict(A=A, T=T, growth=G, years=yrs, mag_support=msup, shape_support=ssup)


def cached_proposals(M, L, years):
    c = M.setdefault('_annual', {})
    if (L, years) not in c:
        c[(L, years)] = annual_proposals(M, L, years=years)
    return c[(L, years)]


def lead_weight(w, L):
    """Blend weight for lead L from a float or a 7-tuple (lead days 1..7)."""
    if isinstance(w, (int, float)):
        return float(w)
    w = tuple(w)
    return float(w[min(L, len(w)) - 1])


def blend(E, Z, P, wM, wS):
    """Native daily total E (n,) and shape Z (n, 24) blended with the annual experts where they have support.
    Returns the blended (E, Z) and the per-day masks of where each component was applied."""
    useM = np.zeros(len(E), bool)
    useS = np.zeros(len(E), bool)
    if wM > 0:
        useM = np.isfinite(P['A']) & np.isfinite(E)
        E = np.where(useM, (1 - wM) * E + wM * P['A'], E)
    if wS > 0:
        useS = np.isfinite(P['T']).all(1) & np.isfinite(Z).all(1)
        Zb = (1 - wS) * Z + wS * np.where(useS[:, None], P['T'], 0.)
        Z = np.where(useS[:, None], Zb / np.where(useS, Zb.sum(1), 1.)[:, None], Z)
    return E, Z, useM, useS

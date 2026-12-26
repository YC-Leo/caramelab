"""Multiresolution context features and analogue distances.

Every feature row i summarises only days strictly before day i (the forecast origin), so
comparing row i with row j compares the contexts that preceded the two days.
Resolutions, in order: 28-day (four weekly blocks), 7-day (daily means), 1-day (hourly).
"""
import numpy as np

RESOLUTIONS = (28, 7, 1)
DAYPARTS_FEATURE = [(0, 6), (6, 12), (12, 17), (17, 22), (22, 24)]
DISTANCES = ('hybrid', 'hybrid_no_parts', 'raw')


def _win(x, L):
    a = np.lib.stride_tricks.sliding_window_view(x, L, axis=0)
    return np.moveaxis(a, -1, 1)[:-1]


def _pad(a, L):
    return np.concatenate([np.full((L, a.shape[1]), np.nan), a], axis=0)


def make_features(y, nan_aware=False):
    """Raw, statistics, shape and day-part feature groups for each resolution. y: (days, 24).
    nan_aware=True (contexts may contain missing days): window statistics skip missing days and a missing day's own
    entries stay NaN; distances then compare only the entries both contexts have."""
    if nan_aware:
        return _make_features_nan(y)
    E = y.mean(1); peak = y.max(1); sd = y.std(1); ramp = np.abs(np.diff(y, axis=1)).mean(1)
    part = np.concatenate([np.column_stack([y[:, a:b].mean(1), y[:, a:b].max(1),
                                            y[:, a:b].argmax(1) / max(1, b - a - 1), y[:, a:b].std(1)])
                           for a, b in DAYPARTS_FEATURE], axis=1)
    out = []
    for L in RESOLUTIONS:
        yy = _win(y, L)
        raw = yy.reshape(-1, 4, 7, 24).mean((2, 3)) if L == 28 else yy.mean(2) if L == 7 else yy[:, 0]
        if L == 28:
            e = _win(E, L).reshape(-1, 4, 7); p = _win(peak, L).reshape(-1, 4, 7); v = _win(sd, L).reshape(-1, 4, 7)
            st = np.c_[raw.mean(1), raw[:, -1] - raw[:, 0], e.std(2), p.mean(2), v.mean(2)]
        elif L == 7:
            e = _win(E, L)
            st = np.c_[e.mean(1), e.std(1), e[:, -1] - e[:, 0], _win(peak, L), _win(sd, L), _win(ramp, L).mean(1)]
        else:
            st = np.c_[_win(E, L), _win(peak, L), _win(sd, L), _win(ramp, L)]
        mu = raw.mean(1, keepdims=True)
        shape = np.divide(raw, mu, out=np.zeros_like(raw), where=mu > 1e-9)
        dp = _win(part, L).mean(1)
        out.append(dict(raw=_pad(raw, L), stats=_pad(st, L), shape=_pad(shape, L), parts=_pad(dp, L)))
    return out


def _make_features_nan(y):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        miss = ~np.isfinite(y).all(1)
        E = np.nanmean(y, 1); peak = np.nanmax(np.where(np.isfinite(y), y, -np.inf), 1); sd = np.nanstd(y, 1)
        ramp = np.nanmean(np.abs(np.diff(y, axis=1)), 1)
        peak[miss], E[miss], sd[miss], ramp[miss] = np.nan, np.nan, np.nan, np.nan
        cols = []
        for a, b in DAYPARTS_FEATURE:
            seg = y[:, a:b]
            am = np.nan_to_num(seg, nan=-np.inf).argmax(1) / max(1, b - a - 1)
            c = np.column_stack([seg.mean(1), seg.max(1), am, seg.std(1)])
            c[miss] = np.nan
            cols.append(c)
        part = np.concatenate(cols, axis=1)
        out = []
        for L in RESOLUTIONS:
            yy = _win(y, L)
            if L == 28:
                raw = np.nanmean(yy.reshape(-1, 4, 7, 24), (2, 3))
                e = _win(E, L).reshape(-1, 4, 7); p = _win(peak, L).reshape(-1, 4, 7); v = _win(sd, L).reshape(-1, 4, 7)
                st = np.c_[np.nanmean(raw, 1), raw[:, -1] - raw[:, 0], np.nanstd(e, 2), np.nanmean(p, 2), np.nanmean(v, 2)]
            elif L == 7:
                raw = yy.mean(2)
                e = _win(E, L)
                st = np.c_[np.nanmean(e, 1), np.nanstd(e, 1), e[:, -1] - e[:, 0], _win(peak, L), _win(sd, L),
                           np.nanmean(_win(ramp, L), 1)]
            else:
                raw = yy[:, 0]
                st = np.c_[_win(E, L), _win(peak, L), _win(sd, L), _win(ramp, L)]
            mu = np.nanmean(raw, 1, keepdims=True)
            shape = np.divide(raw, mu, out=np.full_like(raw, np.nan), where=mu > 1e-9)
            shape[np.isfinite(raw) & ~(mu > 1e-9)] = 0.
            dp = np.nanmean(_win(part, L), 1)
            out.append(dict(raw=_pad(raw, L), stats=_pad(st, L), shape=_pad(shape, L), parts=_pad(dp, L)))
    return out


def fit_features(F, train_mask, scale):
    """Scale raw groups by the series scale; robust-standardise the others on training rows only."""
    out = []
    for r in F:
        z = {}
        for key, x in r.items():
            if key == 'raw':
                z[key] = x / scale
                continue
            t = x[train_mask & np.isfinite(x).all(1)]
            if len(t) <= 5:
                raise ValueError('too few complete training contexts to fit feature scaling (need > 5)')
            med = np.median(t, 0)
            spread = np.quantile(t, .75, axis=0) - np.quantile(t, .25, axis=0)
            sd = t.std(0)
            spread = np.where(spread > 1e-8, spread, np.where(sd > 1e-8, sd, 1.))
            z[key] = np.clip((x - med) / spread, -12, 12)
        out.append(z)
    return out


def _norm(d):
    return d / max(np.median(d), 1e-6)


def _nnorm(d):
    m = np.nanmedian(d) if np.isfinite(d).any() else 1.
    return d / max(m, 1e-6)


def _nan_distances(Fz, i, ids, kind):
    import warnings
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        f = lambda key, z: _nnorm(np.nanmean(np.abs(z[key][ids] - z[key][i]), 1))      # noqa: E731
        for z in Fz:
            fam = [f('raw', z)] if kind == 'raw' else [f(k, z) for k in (
                ('raw', 'stats', 'shape') if kind == 'hybrid_no_parts' else ('raw', 'stats', 'shape', 'parts'))]
            rows.append(np.nanmean(np.vstack(fam), 0))
    D = np.stack(rows)
    return np.where(np.isfinite(D), D, np.inf)


def distances(Fz, i, ids, kind='hybrid', nan_aware=False):
    """Distance from origin i to each candidate origin, per resolution: array (3, len(ids)).

    Each family is divided by its median over the current candidate pool, so families are comparable.
    nan_aware: compare only entries present in both contexts (contexts with missing days); otherwise the full contexts are compared.
    """
    if nan_aware:
        return _nan_distances(Fz, i, ids, kind)
    rows = []
    for z in Fz:
        rl = _norm(np.mean(np.abs(z['raw'][ids] - z['raw'][i]), 1))
        if kind == 'raw':
            rows.append(rl)
            continue
        ns = _norm(np.mean(np.abs(z['stats'][ids] - z['stats'][i]), 1))
        nh = _norm(np.mean(np.abs(z['shape'][ids] - z['shape'][i]), 1))
        if kind == 'hybrid_no_parts':
            rows.append((rl + ns + nh) / 3)
            continue
        npt = _norm(np.mean(np.abs(z['parts'][ids] - z['parts'][i]), 1))
        rows.append((rl + ns + nh + npt) / 4)
    return np.stack(rows)

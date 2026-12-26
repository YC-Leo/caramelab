"""Independent peak-hour branch.

Each method returns a probability distribution over the 24 hours for the hour of the daily maximum.
The decision is the hour whose +/- tolerance window holds the most probability.
"""
import numpy as np

H = np.arange(24)
DIST = np.abs(H[:, None] - H[None, :])
PEAK_METHODS = ('daypart', 'combined', 'recent28', 'mix', 'direct')


def peak_arrays(y):
    """Per-day peak hour, normalised shape, day-part shares of the daily total and relative day-part maxima."""
    pk = np.nan_to_num(y, nan=-1).argmax(1)
    yp = np.maximum(np.nan_to_num(y, nan=0), 0)
    tot = yp.sum(1)[:, None]
    shape = np.divide(yp, tot, out=np.full_like(yp, 1 / 24), where=tot > 1e-12)
    parts = shape.reshape(-1, 4, 6).sum(2)
    partsmax = yp.reshape(-1, 4, 6).max(2)
    partsmax /= np.maximum(partsmax.max(1)[:, None], 1e-9)
    return pk, shape, parts, partsmax


def _norm(x):
    return x / max(np.median(x), 1e-8)


def posterior(pk, ids, w=None):
    return np.bincount(pk[ids], weights=w, minlength=24) / (len(ids) if w is None else 1.)


def distributions(arr, weekend, i, ids, sel, w, methods, g=0, ok=None):
    """Peak-hour distributions for origin i (target day i + g). arr = peak_arrays(y); weekend = per-day bool;
    sel, w = profile analogues; ids = candidate origins whose continuation day is ids + g. ok: per-day completeness
    (only needed when contexts may contain missing days: recent28 then skips them)."""
    pk, shape, parts, partsmax = arr
    if g and 'combined' in methods:
        raise ValueError("peak_method 'combined' is day-ahead only (lead 1); use 'daypart' for longer leads")
    out = {}
    need = set(methods) | ({'daypart', 'recent28'} if 'mix' in methods else set())
    if need & {'combined', 'daypart'}:
        dp = _norm(.5 * np.mean(abs(parts[ids - 1] - parts[i - 1]), axis=1)
                   + .5 * np.mean(abs(partsmax[ids - 1] - partsmax[i - 1]), axis=1))
        age = (i - ids).astype(float)
        dow = (i - ids) % 7 != 0
        soft = 1 + .15 * dow + .5 * (weekend[i + g] != weekend[ids + g])
    if 'combined' in need:
        ds = _norm(np.mean(abs(shape[ids - 1] - shape[i - 1]), axis=1))
        dh = _norm(.5 * abs(pk[ids - 1] - pk[i - 1]) / 23
                   + .3 * np.mean(abs(pk[ids[:, None] - np.arange(1, 8)] - pk[i - np.arange(1, 8)]), axis=1) / 23
                   + .2 * abs(pk[ids - 7] - pk[i - 7]) / 23)
        lag = pk[ids[:, None] - np.arange(1, 8)]
        cur = pk[i - np.arange(1, 8)]
        hist = (lag[:, :, None] == H).mean(1)
        ch = (cur[:, None] == H).mean(0)
        dh = .65 * dh + .35 * _norm(np.mean(abs(hist - ch), axis=1))
    for name, half, n in [('combined', 90, 20), ('daypart', 45, 40)]:
        if name not in need:
            continue
        dist = .4 * ds + .3 * dp + .3 * dh if name == 'combined' else dp
        rr = (.05 + dist) / np.exp2(-age / half) * soft
        j = np.argsort(rr, kind='stable')[:n]
        ww = 1 / rr[j]
        ww /= ww.sum()
        out[name] = posterior(pk, ids[j] + g, ww)
    if 'recent28' in need:
        r = np.arange(i - 28, i)
        if ok is not None and not ok[r].all():
            r = r[ok[r]]
        out['recent28'] = posterior(pk, r)
    if 'direct' in need:
        out['direct'] = posterior(pk, sel + g, w)
    if 'mix' in need:
        out['mix'] = .5 * (out['daypart'] + out['recent28'])
    return out


def decide(P, tolerance=2, tie_break=True):
    """Window centre with the most mass; ties broken by the lowest expected hour distance."""
    near = DIST <= tolerance
    if not tie_break:                         # first maximum, no tie-breaking (boolean window matrix)
        mass = P @ near.T
        h = int(np.argmax(mass))
        return h, float(mass[h])
    near = near.astype(float)
    mass = P @ near.T
    ed = P @ DIST.T
    h = int(np.where(np.isclose(mass, mass.max(), rtol=0, atol=1e-12), ed, np.inf).argmin())
    return h, float(mass[h])

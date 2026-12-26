# --- NYC hourly demand from Traffic-Demand-Bench (Hugging Face: tjtrans/Traffic-Demand-Bench, MIT licence) ---
import calendar
import os
import urllib.error
import urllib.request
import warnings

import numpy as np
import pandas as pd

BASE = 'https://huggingface.co/datasets/tjtrans/Traffic-Demand-Bench/resolve/main/datasets/demand'
FOLDER = {'citibike': ('nycbike', 'result'), 'taxi': ('NYCtaxi', 'NYCtaxi')}


def load_zone(system, zone, start='2023-01', end='2025-12', cache='nyc_cache'):
    """Hourly pickups (bikes: trip starts; taxis: pickups) of one zone as a pandas Series.
    Downloads each monthly array once into `cache`. A month the source does not publish (HTTP 404) stays missing (no
    filling) and is reported in a warning; any other download error is raised, so a network problem cannot silently
    shorten the history."""
    parts, missing = [], []
    for m in pd.period_range(start, end, freq='M'):
        folder, prefix = FOLDER[system]
        name = f'{prefix}_{m.year}_{m.month:02d}.npy'
        f = os.path.join(cache, folder, name)
        if not os.path.exists(f):
            os.makedirs(os.path.dirname(f), exist_ok=True)
            part = f + '.part'
            try:
                urllib.request.urlretrieve(f'{BASE}/{folder}/{name}', part)
            except BaseException as e:
                if os.path.exists(part):
                    os.remove(part)                             # never keep a partial download
                if isinstance(e, urllib.error.HTTPError) and e.code == 404:
                    missing.append(str(m))                      # month not published by the source
                    continue
                raise
            os.replace(part, f)
        a = np.load(f, allow_pickle=False)
        days = min(a.shape[1], calendar.monthrange(m.year, m.month)[1])
        x = np.nan_to_num(a[zone, :days, :, 0].astype(float))  # channel 0 = outflow (pickups)
        if x.shape[1] == 48:                                    # taxi arrays are half-hourly
            x = x.reshape(days, 24, 2).sum(2)
        idx = pd.date_range(f'{m.year}-{m.month:02d}-01', periods=days * 24, freq='h')
        parts.append(pd.Series(x.ravel(), index=idx))
    if missing:
        warnings.warn(f'{system}: months not published by the source, left missing: {", ".join(missing)}', stacklevel=2)
    return pd.concat(parts).rename(f'{system} zone {zone}')

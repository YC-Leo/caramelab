"""Discovery-selected contexts of target disagreement, not fitted residuals."""

import numpy as np
import pandas as pd
from .information import discretize
from .statistics import eta
from .schema import datetime_values


def _profile(codes, loss, keep, levels):
    result = []
    for i in range(levels):
        a = loss[keep & (codes == i)]
        result.append((len(a), float(a.mean()) if len(a) else None))
    return result


def audit_contrast_structure(r, df, cols, a, dis, ev, dloss, eloss, ddist, edist, dtie, etie, time_col=None):
    """Use discovery 95th percentile distance support; exclude boundary ties.
    Contexts selected solely by discovery eta squared of target-pair loss.
    Held-out effect uses same discovery-supported bin identities, no refit.
    """
    cut = float(np.quantile(ddist, 0.95))
    dkeep = (ddist <= cut) & ~dtie
    ekeep = (edist <= cut) & ~etie
    pos = np.r_[dis, ev]
    nd = len(dis)
    rows = []
    cache = {}
    series = [(c, df[c]) for c in cols]
    if time_col:
        hours = datetime_values(df[time_col], time_col).dt.hour
        # 4 fixed 6h segments, separate context label; avoids 24-cell sparsity
        name = "time_context: 6-hour block"
        while name in cols:
            name = "_" + name
        series.append((name, (hours // 6).astype("Int64")))
    for name, s in series:
        codes, labels = discretize(s, a, pos)
        if codes is None:
            continue
        cd, ce = codes[:nd], codes[nd:]
        dp = _profile(cd, dloss, dkeep, len(labels))
        ep = _profile(ce, eloss, ekeep, len(labels))
        supported = np.array([i for i, (n, _) in enumerate(dp) if n >= 20])
        if len(supported) < 2:
            continue
        dm = dkeep & np.isin(cd, supported)
        em = ekeep & np.isin(ce, supported)
        es = eta(eloss[em], ce[em]) if all(ep[i][0] >= 20 for i in supported) else None
        ds = eta(dloss[dm], cd[dm])
        if ds is None or not np.isfinite(ds):
            continue
        rows.append(
            {
                "context": name,
                "discovery_eta2": ds,
                "evaluation_eta2": es,
                "discovery_n": int(dm.sum()),
                "evaluation_n": int(em.sum()),
                "discovery_fraction": float(dm.mean()),
                "evaluation_fraction": float(em.mean()),
            }
        )
        cache[name] = (labels, dp, ep, supported)
    if not rows:
        r.add(
            "sufficiency",
            "contrast_structure",
            "inconclusive",
            "info",
            "No observed context has adequate discovery support for local contrast profiling.",
            {"discovery_supported_untied": int(dkeep.sum()), "evaluation_supported_untied": int(ekeep.sum())},
        )
        return
    t = pd.DataFrame(rows).sort_values("discovery_eta2", ascending=False, kind="stable").reset_index(drop=True)
    # Report top contexts selected by discovery; other evaluation calculations
    # not exposed to avoid top-evaluation fishing.
    top = t.head(10).copy()
    r.table("contrast_contexts", top)
    n = top.iloc[0]["context"]
    labels, dp, ep, supported = cache[n]
    prof = pd.DataFrame(
        [
            {
                "bin": labels[i],
                "discovery_n": dp[i][0],
                "discovery_mean": dp[i][1],
                "evaluation_n": ep[i][0],
                "evaluation_mean": ep[i][1] if ep[i][0] >= 20 else None,
            }
            for i in supported
        ]
    )
    r.table("contrast_context_profile", prof)
    v = top.iloc[0].evaluation_eta2
    r.add(
        "sufficiency",
        "contrast_structure",
        "descriptive" if pd.notna(v) else "inconclusive",
        "review",
        f"Discovery-selected context {n}: contrast concentration eta squared {top.iloc[0].discovery_eta2:.3f}; evaluation "
        + (f"{v:.3f}." if pd.notna(v) else "insufficient support."),
        {
            "ranked_contexts": len(t),
            "discovery_supported_untied": int(dkeep.sum()),
            "evaluation_supported_untied": int(ekeep.sum()),
            "min_bin_rows": 20,
            "selected_context": n,
        },
        "contrast_contexts",
        "contrast_context_bar",
        "Target-pair loss is not a fitted residual. Concentration may reflect label mix, target scale, distance "
        "geometry, heteroskedasticity or missing information; investigate, not causal attribution.",
    )
    r.add(
        "sufficiency",
        "contrast_context_profile",
        "descriptive",
        "info",
        "Local target disagreement across the discovery-selected context bins.",
        {},
        "contrast_context_profile",
        "contrast_profile",
        "Means use supported, untied anchors. Evaluation bins with fewer than 20 eligible anchors are not plotted.",
    )

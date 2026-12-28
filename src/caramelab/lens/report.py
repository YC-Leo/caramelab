"""Deterministic report routing from evidence type; offline HTML with embedded plots."""

from __future__ import annotations
from dataclasses import dataclass, asdict
import base64
import io
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from ._version import SCHEMA_VERSION
import matplotlib
from matplotlib.figure import Figure

# Validated categorical slots (light surface) and text/grid inks. Figures are built without pyplot, so importing
# CarameLens never changes the caller's matplotlib backend or global style.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, MUTED, GRID = "#b4b4b4", "#191919", "#666666", "#e7e7e7"
STYLE = {
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "axes.axisbelow": True,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "axes.titlecolor": INK,
}


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and (not np.isfinite(x)):
        return None
    if x is pd.NA:
        return None
    return x


@dataclass
class Evidence:
    engine: str
    code: str
    status: str
    priority: str
    summary: str
    metrics: dict
    table: str | None
    plot: str | None
    guidance: str


class Report:
    def __init__(self, title, metadata):
        self.title = title
        self.metadata = metadata
        self.findings = []
        self.tables = {}
        self.encoding = []

    def add(self, engine, code, status, priority, summary, metrics=None, table=None, plot=None, guidance=""):
        self.findings.append(Evidence(engine, code, status, priority, summary, metrics or {}, table, plot, guidance))

    def table(self, name, df):
        self.tables[name] = df

    def finish(self, start):
        self.metadata["elapsed_seconds"] = round(time.perf_counter() - start, 3)
        return self

    def assess(self):
        from .assessment import assess

        return assess(self)

    def to_json(self, path):
        from .assessment import eid

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                clean(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "title": self.title,
                        "metadata": self.metadata,
                        "findings": [dict(evidence_id=eid(i), **asdict(x)) for i, x in enumerate(self.findings)],
                        "assessment": self.assess(),
                        "encoding": self.encoding,
                        "table_index": {
                            k: {"rows": len(v), "columns": list(v.columns)} for k, v in self.tables.items()
                        },
                    }
                ),
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        return p

    def to_bundle(self, directory, *, view="guided", mode=None):
        if view not in ("guided", "full"):
            raise ValueError("view must be 'guided' or 'full'")
        p = Path(directory)
        p.mkdir(parents=True, exist_ok=True)
        for n, v in self.tables.items():
            v.to_csv(p / (n + ".csv"), index=False)
        plan = self.assess()
        (p / "assessment.json").write_text(json.dumps(clean(plan), indent=2, allow_nan=False), encoding="utf-8")
        records = [
            dict(x, evidence_ids=";".join(x["evidence_ids"]), supporting_tables=";".join(x["supporting_tables"]))
            for x in plan["issues"]
        ]
        pd.DataFrame(
            records,
            columns=[
                "id",
                "title",
                "priority",
                "evidence_grade",
                "observation",
                "next_action",
                "limitation",
                "evidence_ids",
                "primary_evidence_id",
                "supporting_tables",
            ],
        ).to_csv(p / "review_plan.csv", index=False)
        self.to_json(p / "evidence.json")
        self.to_html(p / "report.html", view=view, mode=mode)
        return p

    def to_html(self, path, *, view="guided", mode=None, sections=None):
        """Write the offline HTML report.

        ``mode="comprehensive"`` shows every section; ``mode="modular"`` shows the run contract plus the modules that
        were requested (the default follows how the audit was run). ``sections=[...]`` picks sections explicitly.
        ``view="full"`` expands every evidence record.
        """
        from .dashboard import render

        return render(self, path, view=view, mode=mode, sections=sections)

    # ------------------------------------------------------------------------------------- programmatic access
    def findings_frame(self):
        """Every finding as a DataFrame: evidence id, module, engine, code, status, priority, summary, table, plot."""
        from .presentation import evidence_id, module_of_engine

        rows = [
            dict(
                evidence_id=evidence_id(i),
                module=module_of_engine(f.engine),
                engine=f.engine,
                code=f.code,
                status=f.status,
                priority=f.priority,
                summary=f.summary,
                table=f.table,
                plot=f.plot,
            )
            for i, f in enumerate(self.findings)
        ]
        cols = ["evidence_id", "module", "engine", "code", "status", "priority", "summary", "table", "plot"]
        return pd.DataFrame(rows, columns=cols)

    def sections(self):
        """The report's sections (run contract and each diagnostic module) with coverage status and counts."""
        from .presentation import build_sections

        rows = [
            dict(
                section=s.name, title=s.title, status=s.status, findings=len(s.evidence_ids), tables=len(s.table_names)
            )
            for s in build_sections(self)
        ]
        return pd.DataFrame(rows, columns=["section", "title", "status", "findings", "tables"])

    def section(self, name):
        """One section (module) as an object with findings, tables, frame(), figures() and notebook display."""
        from .presentation import build_sections

        found = {s.name: s for s in build_sections(self)}
        if name not in found:
            raise KeyError(f"no section {name!r}; sections: {', '.join(found)}")
        return found[name]

    def frame(self, name):
        """A copy of one evidence table as a DataFrame."""
        if name not in self.tables:
            raise KeyError(f"no table {name!r}; tables: {', '.join(self.tables)}")
        return self.tables[name].copy()

    def figure(self, ref):
        """A matplotlib Figure for an evidence id (``"e3"``) or a table with a supporting plot; None if empty.

        The figure is built from the stored table, so it matches the exported report. It is not registered with
        pyplot; it displays in a notebook cell and can be saved with ``fig.savefig(...)``.
        """
        from .presentation import SUPPORTING_PLOTS, evidence_id

        ids = {evidence_id(i): f for i, f in enumerate(self.findings)}
        if ref in ids:
            f = ids[ref]
            if not f.plot or f.table not in self.tables:
                return None
            _notebook_display()
            return figure(f.plot, self.tables[f.table])
        if ref in SUPPORTING_PLOTS and ref in self.tables:
            _notebook_display()
            return figure(SUPPORTING_PLOTS[ref], self.tables[ref])
        raise KeyError(f"{ref!r} is neither an evidence id nor a table with a supporting plot")

    def label_review(self, k=20, *, by="margin", thumbnail=None, include_unsupported=False):
        """The k label-review rows ranked by one cue, ready to inspect next to the original records.

        ``by="margin"`` ranks by the neighbour margin (support for the best alternative class minus support for the
        recorded class among reference neighbours): strongest for isolated errors and near class boundaries.
        ``by="profile"`` ranks by the class-profile contrast (closer to another class's reference mean than to the
        recorded class's): strongest for errors repeated in a cluster, such as a systematic or source-specific
        labelling policy. ``by="both"`` lists only rows positive on both cues, in margin order. A positive value is a
        candidate for review, not a proven error; the two cues use the same reference rows, so agreement is not
        independent confirmation. ``row_id`` is the input frame's index. ``thumbnail``, optional, is a callable
        ``thumbnail(row_id)`` returning an image (a 2-D or RGB array, or PNG bytes) to show beside each row; it is
        only called for the rows shown and nothing is stored in the report. Rows outside discovery support are left
        out unless ``include_unsupported``.
        """
        from .presentation import LabelReview

        if by not in ("margin", "profile", "both"):
            raise ValueError("by must be 'margin', 'profile' or 'both'")
        if "label_review" not in self.tables:
            raise KeyError("no label review in this report: audit a classification target with label_integrity")
        t = self.tables["label_review"]
        if not include_unsupported and "outside_discovery_support" in t:
            t = t[~t.outside_discovery_support.astype(bool)]
        if by == "margin":
            t = t[t.margin.notna()]
        elif by == "profile":
            if "profile_contrast" not in t:
                raise KeyError("this report has no class-profile cue")
            t = t[t.profile_contrast.notna()].sort_values("profile_contrast", ascending=False, kind="stable")
        else:
            t = t[(t.margin > 0) & (t.profile_contrast > 0)]
        t = t.head(int(k)).reset_index(drop=True)
        t.insert(0, "rank", np.arange(1, len(t) + 1))
        return LabelReview(
            t, thumbnail, self.tables.get("label_review_by_class"), by=by, cues=self.tables.get("label_review_cues")
        )

    def show(self, sections=None, *, mode=None, images=True):
        """Display the report (or chosen sections) in a notebook cell; print a text summary elsewhere."""
        from .presentation import full_fragment, text_summary

        try:
            from IPython import get_ipython
            from IPython.display import HTML, display
        except ImportError:
            get_ipython = None
        if get_ipython is None or get_ipython() is None:
            print(text_summary(self))
            return None
        display(HTML(full_fragment(self, mode=mode, sections=sections, images=images)))
        return None

    def _repr_html_(self):
        from .presentation import summary_html

        return summary_html(self)

    def __repr__(self):
        from .presentation import text_summary

        return text_summary(self)


def _subplots(*grid, figsize=(8, 4), **kw):
    fig = Figure(figsize=figsize)
    return fig, fig.subplots(*grid, **kw)


def figure(kind, t):
    """Build the matplotlib Figure for a plot kind from its evidence table, or None when the table has nothing to
    draw. The Figure is not registered with pyplot: display it in a notebook, save it, or embed it."""
    if t.empty:
        return None
    with matplotlib.rc_context(STYLE):
        fig = _draw(kind, t)
    if fig is not None:
        for ax in fig.axes:
            if ax.images:  # heatmaps: grid lines would cross the cells
                ax.grid(False)
        fig.set_layout_engine("tight")
    return fig


def _notebook_display():
    """In IPython, register the PNG formatter for Figures (normally done when pyplot is imported), so a Figure
    returned by CarameLens renders in its cell without pyplot. Does nothing elsewhere."""
    try:
        from IPython import get_ipython
        from IPython.core.pylabtools import select_figure_formats
    except ImportError:
        return
    shell = get_ipython()
    if shell is not None:
        fmt = shell.display_formatter.formatters.get("image/png")
        if fmt is not None and Figure not in fmt.type_printers:
            select_figure_formats(shell, {"png"})


def encode(fig):
    """PNG (base64) of a Figure, as embedded in the HTML report."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=145, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode()


def plot(kind, t):
    """Base64 PNG for a plot kind, or None (kept for the HTML renderer)."""
    fig = figure(kind, t)
    return None if fig is None else encode(fig)


def _draw(kind, t):
    blue, teal, orange = BLUE, AQUA, ORANGE
    if kind == "sensitivity_grid_plot":
        z = t[t.partition == "evaluation"]
        cols = ["contrast_gain", "overlap_euclidean"] if z.contrast_gain.notna().any() else ["overlap_euclidean"]
        if not z.overlap_euclidean.notna().any():
            return None
        fig, axs = _subplots(1, len(cols), figsize=(8.6 if len(cols) == 2 else 6, 4.4), squeeze=False)
        colors = {"euclidean": blue, "cityblock": teal, "cosine": orange}
        for ax, col in zip(axs.ravel(), cols):
            for metric, g in z.groupby("metric", sort=False):
                a = g.groupby("neighbors")[col].agg(["min", "max", "mean"]).dropna()
                if a.empty:
                    continue
                k = a.index.to_numpy(float)
                ax.fill_between(k, a["min"].to_numpy(float), a["max"].to_numpy(float), alpha=0.16, color=colors[metric])
                ax.plot(k, a["mean"], marker="o", color=colors[metric], label=metric)
            ax.set_xticks(sorted(z.neighbors.unique()))
            ax.set_xlabel("Neighbors, k")
            if col == "contrast_gain":
                ax.axhline(0, color="#64748b", ls="--")
                ax.set_title("Local contrast gain")
                ax.set_ylabel("1 − local/global pair loss")
            else:
                ax.set_ylim(0, 1.03)
                ax.set_title("Overlap with Euclidean")
                ax.set_ylabel("Fraction of matched neighbors")
        axs.ravel()[-1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8)
        fig.suptitle("Evaluation sensitivity · bands = reference-panel range, not confidence intervals", fontsize=10)
    elif kind == "representation_dimension_plot":
        fig, ax = _subplots(figsize=(7, 4))
        for part, g in t.groupby("partition", sort=False):
            a = g[g.neighbors == 2]
            b = g[g.neighbors != 2]
            ax.scatter(a.neighbors, a.dimension_estimate, marker="D", color=blue if part == "discovery" else teal)
            ax.plot(b.neighbors, b.dimension_estimate, "o-", label=part, color=blue if part == "discovery" else teal)
        ax.set_xticks([2, 5, 10, 20])
        ax.set_xlabel("Neighbors (diamond: TwoNN; line: local median)")
        ax.set_ylabel("Estimated dimension")
        ax.set_title("Dimension estimates depend on neighborhood scale")
        ax.legend()
    elif kind == "representation_hub_plot":
        fig, axs = _subplots(1, 2, figsize=(8, 3.8))
        for part, g in t.groupby("partition", sort=False):
            for ax, col in zip(axs, ["top_10pct_edge_share", "unused_fraction"]):
                ax.plot(g.neighbors, g[col], "o-", label=part)
                ax.set_xticks([5, 10, 20])
                ax.set_ylim(0, 1)
                ax.set_xlabel("Neighbors")
        axs[0].set_ylabel("Fraction")
        axs[0].set_title("Edges to top 10% of references")
        axs[1].set_title("Unused reference fraction")
        axs[1].legend()
    elif kind == "representation_graph_plot":
        fig, axs = _subplots(1, 2, figsize=(8, 4))
        for part, g in t.groupby("partition", sort=False):
            control = part.startswith("product_control")
            for ax, col in zip(axs, ["largest_component_fraction", "isolated_fraction"]):
                ax.plot(
                    g.neighbors,
                    g[col],
                    marker="o",
                    ls="--" if control else "-",
                    color="#a3aab3" if control else None,
                    label="Product controls" if part == "product_control_1" else "_nolegend_" if control else part,
                )
                ax.set_xticks([5, 10, 20])
                ax.set_ylim(0, 1)
                ax.set_xlabel("Neighbors")
        axs[0].set_title("Largest mutual component")
        axs[0].set_ylabel("Fraction of eligible nodes")
        axs[1].set_title("Isolated nodes")
        axs[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    elif kind == "representation_shift_plot":
        fig, axs = _subplots(1, len(t), figsize=(7, 3.7), squeeze=False)
        for ax, z in zip(axs.ravel(), t.itertuples()):
            ax.bar(["Observed"], [z.mmd_squared], color=blue, width=0.45)
            if pd.notna(z.null_q95):
                ax.axhline(z.null_q95, color=orange, ls="--", label="Permutation 95th pct")
                ax.set_xlabel(f"Holm p = {z.p_holm:.4g}")
                ax.legend(fontsize=7)
            else:
                ax.set_xlabel("Descriptive only")
            ax.set_title("RBF" if z.kernel == "rbf" else "Quadratic moment")
            ax.set_ylabel("MMD² (kernel-specific units)")
    elif kind == "representation_comparison_plot":
        z = t[(t.partition == "evaluation") & (t.neighbors == 10)].dropna(subset=["overlap"])
        if z.empty:
            return None
        fig, ax = _subplots(figsize=(8, max(3.5, 0.55 * len(z) + 1.8)))
        y = np.arange(len(z))
        for off, col, c, lab in [
            (-0.22, "overlap", blue, "Overlap"),
            (0, "trustworthiness", teal, "Trustworthiness"),
            (0.22, "continuity", orange, "Continuity"),
        ]:
            ax.barh(y + off, z[col], 0.2, color=c, label=lab)
        ax.axvline(z.chance_overlap.iloc[0], color="#64748b", ls=":", label="Random overlap expectation")
        ax.set_yticks(y, labels=z.representation)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("Agreement with baseline (not semantic accuracy)")
        ax.set_title("Matched untied evaluation queries, k=10")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)
    elif kind == "ambiguity_scatter":
        z = t[t.eligible]
        if z.empty:
            return None
        fig, ax = _subplots(figsize=(7, 6))
        score = z.get("contradiction_score", pd.Series(0.0, index=z.index)).fillna(0)
        ax.scatter(z.reference_ambiguity, z.query_disagreement, c=np.where(score >= 0.8, orange, blue), alpha=0.6, s=15)
        lim = max(z.reference_ambiguity.max(), z.query_disagreement.max(), 0.01)
        ax.plot([0, lim], [0, lim], ls="--", color="#64748b", label="equal disagreement")
        ax.set_xlabel("Cross-panel reference ambiguity")
        ax.set_ylabel("Query vs panels disagreement")
        ax.set_title(
            "Supported untied queries; orange = concordant contradiction"
            if "contradiction_score" in z
            else "Supported untied query rows"
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
    elif kind == "ambiguity_components_plot":
        z = t.dropna(subset=["within_panel_ambiguity", "between_panel_ambiguity"])
        if z.empty:
            return None
        fig, ax = _subplots(figsize=(7, 4))
        x = np.arange(len(z))
        ax.bar(x - 0.18, z.within_panel_ambiguity, 0.36, color=teal, label="Within panel")
        ax.bar(
            x - 0.18,
            z.between_panel_ambiguity,
            0.36,
            bottom=z.within_panel_ambiguity,
            color=orange,
            label="Between panels",
        )
        ax.bar(x + 0.18, z.query_disagreement, 0.36, color=blue, label="Query disagreement")
        ax.set_xticks(x, [f"{p} (n={n})" for p, n in zip(z.partition, z.n)])
        ax.set_ylabel("Mean pair contrast")
        ax.set_title("Reference contrast components vs query disagreement")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
    elif kind == "ambiguity_scale_plot":
        z = t[t.partition == "evaluation"]
        if z.empty or not z.query_disagreement.notna().any():
            return None
        fig, ax = _subplots(figsize=(7, 4))
        ax.plot(z.neighbors, z.reference_ambiguity, "o-", label="reference ambiguity", color=teal)
        ax.plot(z.neighbors, z.query_disagreement, "o-", label="query disagreement", color=blue)
        ax.set_xlabel("Neighbors per panel")
        ax.set_ylabel("Mean pair contrast")
        ax.set_title(f"Same eligible anchors at every scale (n={int(z.n.iloc[0])})")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
    elif kind == "ambiguity_context_plot":
        z = t.dropna(subset=["discovery_gap"])
        if z.empty:
            return None
        fig, ax = _subplots(figsize=(9, max(3, len(z) * 1.2 + 1)))
        x = np.arange(len(z))
        ax.barh(x - 0.17, z.discovery_gap, 0.34, label="Discovery", color=blue)
        ax.barh(x + 0.17, z.evaluation_gap, 0.34, label="Evaluation", color=teal)
        if z.ci_low.notna().any():
            for j, row in enumerate(z.itertuples()):
                if pd.notna(row.ci_low):
                    ax.hlines(j + 0.17, row.ci_low, row.ci_high, color="#334155", lw=2)
        ax.set_yticks(x, [f"{a}: {b}"[:75] for a, b in zip(z.channel, z.context)])
        ax.axvline(0, color="#64748b")
        ax.set_xlabel("Fixed high minus low, distance-standardized")
        ax.set_title("Discovery-selected context contrast; same held-out direction")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
    elif kind == "ambiguity_missing_plot":
        z = t[t.partition == "evaluation"]
        if z.empty or not z.query_disagreement.notna().any():
            return None
        fig, ax = _subplots(figsize=(8, 4))
        x = np.arange(len(z))
        ax.bar(x - 0.18, z.reference_ambiguity, 0.36, color=teal, label="reference ambiguity")
        ax.bar(x + 0.18, z.query_disagreement, 0.36, color=blue, label="query disagreement")
        ax.set_xticks(x, [f"{s.replace('_', ' ')}\n(n={n})" for s, n in zip(z.scope, z.n)])
        ax.set_ylabel("Mean pair contrast")
        ax.set_title("Same-row feature removal and actual missing cohort")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
    elif kind == "calibration_plot":
        z = t[t.test_status == "tested"].sort_values("p_holm", kind="stable").head(16).iloc[::-1]
        if z.empty:
            return None
        labels = [
            str(row.feature_a)
            + ((" + " + str(row.feature_b)) if pd.notna(row.feature_b) else "")
            + (" [missing]" if row.kind == "missing_indicator" else "")
            for row in z.itertuples()
        ]
        fig, ax = _subplots(figsize=(10, max(3, 0.43 * len(z) + 1.5)))
        y = np.arange(len(z))
        ax.hlines(
            y, z.null_median_v, z.null_q95_v, color="#94a3b8", lw=4, label="Null median to pointwise 95th percentile"
        )
        ax.scatter(z.evaluation_v, y, c=np.where(z.reject_holm, "#0d9488", "#64748b"), label="Observed V", zorder=3)
        ax.set_yticks(y, labels=[v[:65] for v in labels])
        ax.set_xlabel("Cramer's V (raw effect)")
        ax.set_title("Observed held-out effects vs permutation null; green = Holm rejection")
        ax.set_xlim(0, 1.04)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8)
        ax.grid(axis="x", alpha=0.15)
    elif kind == "missing_bar":
        d = t.sort_values("missing_rate", ascending=False).head(15)
        if not d.missing_rate.gt(0).any():
            return None
        fig, ax = _subplots(figsize=(8, 4))
        ax.barh(d.feature, d.missing_rate * 100, color=orange)
        ax.invert_yaxis()
        ax.set_xlabel("Missing/nonfinite (%)")
        ax.set_title("Highest missingness")
    elif kind == "coverage_bar":
        fig, ax = _subplots(figsize=(8, 3))
        ix = np.arange(len(t))
        eligible = t.eligible_fraction.to_numpy() * 100
        sampled = t.sampled_rows / t.input_rows * 100
        ax.barh(ix, 100, color="#e4e9ed", label="Input")
        ax.barh(ix, eligible, color=blue, label="Eligible")
        ax.barh(ix, sampled, color=teal, label="Sampled")
        ax.set_yticks(ix, t.partition)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Partition rows (%)")
        ax.invert_yaxis()
        ax.legend(loc="lower right")
    elif kind == "drift_bar":
        d = t.dropna(subset=["effect"]).sort_values("effect", ascending=False).head(15)
        if d.empty:
            return None
        fig, ax = _subplots(figsize=(8, max(3, 0.32 * len(d) + 1.4)))
        cat = d.shift_category if "shift_category" in d else pd.Series("", index=d.index)
        tone = {"beyond_bound": orange, "within_bound": blue, "below_threshold": blue}
        ax.barh(d.feature, d.effect, color=[tone.get(c, GREY) for c in cat], height=0.6)
        if "no_shift_bound" in d:
            b = d.no_shift_bound.astype(float)
            ok = np.isfinite(b.to_numpy())
            if ok.any():
                ax.scatter(
                    b[ok], d.feature[ok], marker="|", s=220, color=INK, zorder=3, label="No-shift sampling bound"
                )
        if "threshold" in d:
            ax.axvline(float(d.threshold.iloc[0]), color=MUTED, ls="--", lw=1, label="Practical threshold")
        ax.invert_yaxis()
        ax.set_xlabel("KS or total variation (descriptive effect)")
        ax.set_title("Largest marginal differences (orange: beyond the sampling bound; grey: bound not assessed)")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower right", frameon=False)
    elif kind == "entity_size_plot":
        fig, ax = _subplots(figsize=(8, 0.6 * len(t) + 1.6))
        y = np.arange(len(t))
        ax.hlines(y, t.rows_per_entity_min, t.rows_per_entity_max, color=GREY, lw=2, label="Min to max")
        ax.hlines(y, t.rows_per_entity_q25, t.rows_per_entity_q75, color=blue, lw=9, label="Interquartile range")
        ax.scatter(t.rows_per_entity_median, y, color=INK, marker="|", s=260, zorder=3, label="Median")
        ax.set_yticks(y, [f"{p} ({int(n):,} entities)" for p, n in zip(t.partition, t.entities)])
        ax.set_xscale("log")
        ax.invert_yaxis()
        ax.set_xlabel("Rows per entity (log scale)")
        ax.set_title("Entity sizes by partition")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False, fontsize=8)
    elif kind == "entity_heterogeneity_plot":
        d = t.dropna(subset=["between_entity_share"]).sort_values("between_entity_share", ascending=False)
        # Always keep the target in view, then the 19 most entity-dependent features.
        d = pd.concat([d[d.kind == "target"], d[d.kind != "target"].head(19)])
        if d.empty:
            return None
        fig, ax = _subplots(figsize=(8, max(3, 0.3 * len(d) + 1.4)))
        ax.barh(
            d.variable, d.between_entity_share, height=0.6, color=[orange if k == "target" else blue for k in d.kind]
        )
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("Between-entity share (reference rows; orange is the target)")
        ax.set_title("How much each variable differs between entities")
    elif kind == "entity_gain_plot":
        d = t.dropna(subset=["entity_balanced_mean"])
        if d.empty:
            return None
        fig, ax = _subplots(figsize=(8, 0.45 * len(d) + 1.4))
        y = np.arange(len(d))
        ax.hlines(y, d.ci_low, d.ci_high, color=blue, lw=2)
        ax.scatter(d.entity_balanced_mean, y, color=blue, s=40, zorder=3)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(y, [q.replace("_", " ") for q in d.quantity])
        ax.invert_yaxis()
        ax.set_xlabel("Entity-balanced mean with bootstrap interval (entities resampled)")
        ax.set_title("Neighbour agreement within and across entities")
    elif kind == "entity_relationship_plot":
        d = t.dropna(subset=["within_median"]).head(20)
        if d.empty:
            return None
        fig, ax = _subplots(figsize=(8, max(3, 0.4 * len(d) + 1.4)))
        y = np.arange(len(d))
        ax.hlines(y, d.within_median_ci_low, d.within_median_ci_high, color=blue, lw=2)
        ax.scatter(d.within_median, y, color=blue, s=40, zorder=3, label="Within-entity median (interval)")
        ax.scatter(d.pooled_spearman, y, color=orange, marker="D", s=30, zorder=3, label="Pooled")
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(y, [f + (" (reversal)" if r else "") for f, r in zip(d.feature, d.simpson_reversal)])
        ax.invert_yaxis()
        ax.set_xlim(-1, 1)
        ax.set_xlabel("Spearman correlation with the target")
        ax.set_title("Pooled versus within-entity relationships")
        ax.legend(loc="lower right", frameon=False, fontsize=8)
    elif kind == "interaction_count_plot":
        fig, ax = _subplots(figsize=(7, 4.5))
        for key, colour in (("user", blue), ("item", orange)):
            d = t[t.key == key]
            if len(d):
                ax.plot(d.key_fraction * 100, d.interaction_share * 100, color=colour, lw=2)
                ax.annotate(
                    f"{key}s",
                    (d.key_fraction.iloc[10] * 100, d.interaction_share.iloc[10] * 100),
                    xytext=(6, -12),
                    textcoords="offset points",
                    color=INK,
                )
        ax.plot([0, 100], [0, 100], color=GREY, ls="--", lw=1)
        ax.annotate("equal activity", (60, 60), xytext=(6, -12), textcoords="offset points", color=MUTED)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Most active keys (% of users or items)")
        ax.set_ylabel("Share of interactions (%)")
        ax.set_title("Interaction concentration")
    elif kind in ("missing_heatmap", "missing_jaccard"):
        m = t.iloc[:, 1:].to_numpy(float)
        fig, ax = _subplots(figsize=(8, 6))
        im = ax.imshow(
            m, vmin=0, vmax=1 if kind == "missing_jaccard" else max(float(np.nanmax(m)), 0.01), cmap="Oranges"
        )
        ax.set_xticks(range(len(t)), t.feature, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(t)), t.feature, fontsize=8)
        fig.colorbar(
            im,
            ax=ax,
            label="Intersection / union of missing rows"
            if kind == "missing_jaccard"
            else "Joint missing fraction of rows",
        )
    elif kind == "missing_target":
        d = t.dropna(subset=["reference_effect"]).sort_values("reference_effect", ascending=False).head(15)
        if d.empty:
            return None
        fig, ax = _subplots(figsize=(9, 4.5))
        ix = np.arange(len(d))
        ax.barh(ix - 0.18, d.reference_effect, 0.35, color=blue, label="Reference")
        ax.barh(ix + 0.18, d.evaluation_effect, 0.35, color=teal, label="Evaluation")
        ax.set_yticks(ix, d.feature)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel(d.metric.iloc[0] + " (descriptive)")
        ax.legend()
    elif kind in ("information_marginal", "interaction_bar", "contrast_context_bar"):
        if kind == "information_marginal":
            d = t.dropna(subset=["discovery_adjusted"]).sort_values("discovery_adjusted", ascending=False).head(12)
            names = d.feature
            dc = "discovery_adjusted"
            ec = "evaluation_adjusted"
            xlabel = "Bias-corrected MI / target entropy"
        elif kind == "interaction_bar":
            d = t.head(12)
            names = d.feature_a + " + " + d.feature_b
            dc = "discovery_interaction_adjusted"
            ec = "evaluation_interaction_adjusted"
            xlabel = "Excess joint information / target entropy"
        else:
            d = t.head(10)
            names = d.context
            dc = "discovery_eta2"
            ec = "evaluation_eta2"
            xlabel = "Eta squared of local target disagreement"
        if d.empty:
            return None
        fig, ax = _subplots(figsize=(10, max(3.6, 0.4 * len(d) + 1.6)))
        x = np.arange(len(d))
        ax.barh(x - 0.18, d[dc], 0.35, color=blue, label="Discovery")
        ax.barh(x + 0.18, pd.to_numeric(d[ec]), 0.35, color=teal, label="Evaluation")
        ax.set_yticks(x, names, fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color="#999")
        ax.set_xlabel(xlabel)
        ax.legend()
    elif kind == "interaction_heatmap":
        d = t.iloc[:, 2:].to_numpy(float)
        if len(t) > 64:
            return None
        fig, ax = _subplots(figsize=(9, max(4, 0.28 * len(t) + 1.5)))
        im = ax.imshow(d, aspect="auto", vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(
            range(d.shape[1]),
            [str(c).removeprefix("target:") for c in t.columns[2:]],
            rotation=45,
            ha="right",
            fontsize=8,
        )
        ax.set_yticks(range(len(t)), [f"{a} (n={n})" for a, n in zip(t.cell, t.n)], fontsize=8)
        ax.set_xlabel("Target class / bin")
        fig.colorbar(im, ax=ax, label="Fraction within feature pair cell")
    elif kind == "saturation_curve":
        fig, ax = _subplots(figsize=(9, 4.5))
        x = np.arange(len(t))
        ax.plot(x, t.discovery_loss, marker="o", color=blue, label="Discovery")
        ax.plot(x, t.evaluation_loss, marker="o", color=teal, label="Evaluation")
        ax.set_xticks(x, [str(a) for a in t.added_groups], rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Mean local target disagreement")
        ax.legend()
        ax.set_title("Discovery-selected feature-group restoration path")
    elif kind == "saturation_weights":
        fig, ax = _subplots(figsize=(7, 3.8))
        ax.plot(t.candidate_weight, t.discovery_gain, marker="o", color=blue, label="Discovery")
        ax.plot(t.candidate_weight, t.evaluation_gain, marker="o", color=teal, label="Evaluation")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xlabel("Weight per candidate block")
        ax.set_ylabel("Cumulative gain")
        ax.legend()
    elif kind == "saturation_context":
        fig, ax = _subplots(figsize=(8, 4))
        x = np.arange(len(t))
        ax.bar(x - 0.18, pd.to_numeric(t.evaluation_baseline_loss), 0.35, label="Baseline", color=orange)
        ax.bar(x + 0.18, pd.to_numeric(t.evaluation_final_loss), 0.35, label="Restored", color=teal)
        ax.set_xticks(x, t.context_bin, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Held-out pair loss")
        ax.legend()
    elif kind == "ablation_plot":
        has_target = t.evaluation_delta_loss.notna().any()
        fig, ax = _subplots(figsize=(10, max(3.5, 0.46 * len(t) + 1.4)))
        x = np.arange(len(t))
        if has_target:
            ax.barh(x - 0.18, pd.to_numeric(t.discovery_delta_loss), 0.35, color=blue, label="Discovery")
            ax.barh(x + 0.18, pd.to_numeric(t.evaluation_delta_loss), 0.35, color=teal, label="Evaluation")
            ax.axvline(0, color="gray", lw=0.8)
            ax.set_xlabel("Pair loss after removal minus baseline")
            ax.legend()
        else:
            ax.barh(x, pd.to_numeric(t.evaluation_neighbor_recall), color=blue)
            ax.set_xlabel("Held-out five-match recall")
            ax.set_xlim(0, 1)
        ax.set_yticks(x, t.block, fontsize=8)
        ax.invert_yaxis()
    elif kind == "noise_stress":
        target = t.target_pair_loss.notna().any()
        fig, axs = _subplots(1, 2 if target else 1, figsize=(10 if target else 7, 4), squeeze=False)
        ax = axs[0, 0]
        ax.plot(t.noise_dimensions, pd.to_numeric(t.neighbor_recall), marker="o", color=blue)
        ax.set(xlabel="Added independent dimensions", ylabel="Five-match recall", ylim=(0, 1.05))
        if target:
            ax = axs[0, 1]
            ax.plot(t.noise_dimensions, pd.to_numeric(t.target_pair_loss), marker="o", color=orange)
            ax.set(xlabel="Added independent dimensions", ylabel="Mean local target disagreement")
    elif kind == "contrast_profile":
        fig, ax = _subplots(figsize=(9, 4))
        x = np.arange(len(t))
        ax.bar(x - 0.18, t.discovery_mean, 0.35, color=blue, label="Discovery")
        ax.bar(x + 0.18, pd.to_numeric(t.evaluation_mean), 0.35, color=teal, label="Evaluation")
        ax.set_xticks(x, t.bin, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Mean local target disagreement")
        ax.legend()
    elif kind == "relationship_bar":
        d = t.dropna(subset=["effect_change"]).copy()
        if d.empty:
            return None
        metrics = list(d.metric.unique())
        fig, axs = _subplots(len(metrics), 1, figsize=(8, 3.8 * len(metrics)), squeeze=False)
        for ax, m in zip(axs[:, 0], metrics):
            z = (
                d[d.metric == m]
                .assign(magnitude=lambda a: a.effect_change.abs())
                .sort_values("magnitude", ascending=False)
                .head(12)
            )
            ax.barh(z.feature, z.effect_change, color=[teal if i >= 0 else orange for i in z.effect_change])
            ax.axvline(0, color="#999")
            ax.set_xlabel("Evaluation minus reference effect")
            ax.invert_yaxis()
            ax.set_title(m + " · descriptive change")
    elif kind == "relevance_bar":
        d = t.dropna(subset=["effect"]).copy()
        if d.empty:
            return None
        metrics = list(d.metric.unique())
        fig, axs = _subplots(len(metrics), 1, figsize=(8, 3.5 * len(metrics)), squeeze=False)
        for ax, m in zip(axs[:, 0], metrics):
            z = (
                d[d.metric == m]
                .assign(magnitude=lambda a: a.effect.abs())
                .sort_values("magnitude", ascending=False)
                .head(12)
            )
            ax.barh(z.feature, z.effect, color=blue)
            ax.invert_yaxis()
            ax.set_title(m + " · reference")
            ax.set_xlabel("Effect (not significance)")
    elif kind == "scree":
        fig, ax = _subplots(figsize=(8, 3.5))
        ax.plot(t.dimension, t.cumulative, color=teal)
        ax.axhline(0.9, color=orange, ls="--")
        ax.set_xlabel("Spectral dimensions")
        ax.set_ylabel("Cumulative variance share")
        ax.set_ylim(0, 1.03)
    elif kind == "hotspots":
        if len(t) > 40:
            t = t.sort_values("mean_pair_loss", ascending=False).head(25)
        fig, ax = _subplots(figsize=(9, 4))
        x = np.arange(len(t))
        ax.bar(x, t.mean_pair_loss, color=orange)
        ax.set_xticks(x, t.context.astype(str), rotation=45, ha="right")
        ax.set_ylabel("Mean local pair loss")
        ax.set_xlabel("Context / recorded class / visible distance band")
    elif kind == "pair_heatmap":
        if len(t) > 30:
            return None
        m = t.iloc[:, 1:].to_numpy(float)
        fig, ax = _subplots(figsize=(7, 5))
        im = ax.imshow(m, vmin=0, vmax=1, cmap="Blues")
        ax.set_yticks(range(len(t)), t.recorded)
        ax.set_xticks(
            range(len(t.columns) - 1), [str(v).removeprefix("class:") for v in t.columns[1:]], rotation=45, ha="right"
        )
        ax.set_xlabel("Matched reference class")
        ax.set_ylabel("Recorded class")
        fig.colorbar(im, ax=ax, label="Pair fraction")
    elif kind == "candidate_bar":
        d = (
            t[t.status == "descriptive"].sort_values("matched_contrast", ascending=False).head(20)
            if "matched_contrast" in t
            else t.iloc[:0]
        )
        if d.empty:
            return None
        fig, axs = _subplots(1, 2, figsize=(11, 4))
        x = np.arange(len(d))
        axs[0].barh(x - 0.17, d.marginal_dcor, 0.34, label="Marginal dCor", color=blue)
        axs[0].barh(x + 0.17, d.matched_contrast, 0.34, label="Matched contrast", color=teal)
        axs[0].set_yticks(x, d.candidate)
        axs[0].invert_yaxis()
        axs[0].legend(fontsize=8)
        axs[0].set_title("Discovery scores (different scales)")
        axs[1].barh(x, d.heldout_gain, color=[teal if v >= 0 else orange for v in d.heldout_gain])
        axs[1].set_yticks(x, d.candidate)
        axs[1].invert_yaxis()
        axs[1].axvline(0, color="#999")
        axs[1].set_title("Held-out loss reduction")
    else:
        raise ValueError("unknown plot type " + kind)
    return fig

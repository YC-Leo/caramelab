"""Presentation layer: a section model built from a Report's evidence, shared by the HTML export and notebook display.

The statistical engines write evidence (findings and tables) into a :class:`~caramelab.lens.report.Report`. This
module only reads it: it groups evidence by diagnostic module, gives programmatic access (DataFrames and matplotlib
Figures), and renders the same findings and numbers as an HTML fragment for a notebook cell or as a full offline page.
Nothing here recomputes a statistic, so every view of one Report shows the same values.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .modules import MODULES

RUN = "run"
OTHER = "other"
RUN_TITLE = "Run contract and coverage"
OTHER_TITLE = "Other evidence"
ENGINE_MODULE = {e: m for m, spec in MODULES.items() for e in spec["engines"]}
ENGINE_MODULE.update({"missingness": "missingness", "contrast_structure": "ambiguity", "stress": "sensitivity"})
RUN_TABLES = {"module_coverage", "capability_matrix", "partition_contract", "split_positions", "deployment_contract"}
TABLE_PREFIX = (
    ("entity_", "entity_scope"),
    ("interaction_summary", "interactions"),
    ("interaction_concentration", "interactions"),
    ("cold_start", "interactions"),
    ("temporal", "temporal"),
    ("missing", "missingness"),
    ("stability", "stability"),
    ("relationship_shift", "stability"),
    ("representation", "representation"),
    ("ambiguity", "ambiguity"),
    ("sensitivity", "sensitivity"),
    ("candidate", "candidates"),
    ("saturation", "candidates"),
    ("label", "label_integrity"),
    ("calibration", "calibration"),
    ("ablation", "geometry"),
    ("observed_ablation", "geometry"),
    ("geometry", "geometry"),
    ("redundant_pairs", "geometry"),
    ("noise_stress", "sensitivity"),
    ("availability", "integrity"),
    ("neighbour_independence", "integrity"),
    ("feature_profile", "integrity"),
    ("identifier_like", "integrity"),
    ("interaction_", "relevance"),
    ("nonlinear_marginal", "relevance"),
    ("relevance", "relevance"),
    ("contrast_", "ambiguity"),
    ("local_contrasts", "ambiguity"),
)
# Tables with a useful figure that no finding draws; available through Report.figure(table_name).
SUPPORTING_PLOTS = {"entity_relationships": "entity_relationship_plot"}
PRIORITY_ORDER = {"warning": 0, "review": 1, "info": 2}


def _e(v):
    return html.escape(str(v), quote=True)


def evidence_id(i):
    from .assessment import eid

    return eid(i)


def index_of(i):
    """Position of a finding from its evidence id (``e001`` is the first finding)."""
    return int(i[1:]) - 1


def module_of_engine(engine):
    return ENGINE_MODULE.get(engine, OTHER)


def module_of_table(name, report):
    for f in report.findings:
        if f.table == name:
            return module_of_engine(f.engine)
    if name in RUN_TABLES:
        return RUN
    for prefix, module in TABLE_PREFIX:
        if name.startswith(prefix):
            return module
    return OTHER


def scope_line(report):
    """One plain sentence on what a modular run covered; empty for a comprehensive run.

    Skipped (not requested) is a choice and is kept apart from not supported for this task (a capability limit)
    and from not assessed (ran but abstained, e.g. budget or provenance).
    """
    if report.metadata.get("report_mode") != "modular":
        return ""
    status = coverage_status(report)

    def named(pred):
        return [m for m, st in status.items() if pred(st)]

    parts = [f"Selected: {', '.join(named(lambda st: st.startswith('requested'))) or 'none'}."]
    pre = named(lambda st: st.startswith("prerequisite"))
    if pre:
        parts.append(f"Run as prerequisites: {', '.join(pre)}.")
    blocked = named(lambda st: "not assessed" in st)
    if blocked:
        parts.append(f"Ran but not assessed (see findings): {', '.join(blocked)}.")
    skipped = named(lambda st: st.startswith("skipped"))
    if skipped:
        parts.append(f"{len(skipped)} other modules not requested (not run, not passed).")
    unsupported = named(lambda st: st.startswith("not supported"))
    if unsupported:
        parts.append(f"Not supported for this task: {', '.join(unsupported)}.")
    return " ".join(parts)


def coverage_status(report):
    t = report.tables.get("module_coverage")
    return {} if t is None else dict(zip(t.module, t.status))


@dataclass
class Section:
    """One diagnostic module's slice of a Report: its findings, tables and figures, without recomputation."""

    name: str
    title: str
    about: str
    status: str
    evidence_ids: list = field(default_factory=list)
    table_names: list = field(default_factory=list)
    report: object = field(default=None, repr=False)

    @property
    def findings(self):
        """Findings in this section as a DataFrame (one row per evidence record)."""
        f = self.report.findings_frame()
        return f[f.evidence_id.isin(self.evidence_ids)].reset_index(drop=True)

    @property
    def tables(self):
        """Evidence tables of this section, by name (copies)."""
        return {n: self.report.frame(n) for n in self.table_names}

    def frame(self, name=None):
        """One evidence table (the first one when no name is given)."""
        if name is None:
            if not self.table_names:
                raise KeyError(f"section {self.name!r} has no tables")
            name = self.table_names[0]
        if name not in self.table_names:
            raise KeyError(f"table {name!r} is not in section {self.name!r}; tables: {', '.join(self.table_names)}")
        return self.report.frame(name)

    def figures(self):
        """Figures of this section's findings and supporting tables, by evidence id or table name."""
        out = {}
        for i in self.evidence_ids:
            fig = self.report.figure(i)
            if fig is not None:
                out[i] = fig
        for n in self.table_names:
            if n in SUPPORTING_PLOTS:
                fig = self.report.figure(n)
                if fig is not None:
                    out[n] = fig
        return out

    def to_html(self, *, images=True):
        """HTML fragment for this section (same text and numbers as the exported report)."""
        return wrap(section_html(self.report, self, images=images, open_all=True))

    def _repr_html_(self):
        return self.to_html(images=True)

    def __repr__(self):
        head = f"{self.title} [{self.name}] - {self.status}; {len(self.evidence_ids)} findings"
        lines = [head]
        f = self.report.findings
        for i in self.evidence_ids:
            x = f[index_of(i)]
            lines.append(f"  {i} {x.priority:<7} {x.code}: {x.summary}")
        if self.table_names:
            lines.append("  tables: " + ", ".join(self.table_names))
        return "\n".join(lines)


def build_sections(report):
    """Ordered sections: run contract first, then modules in registry order, then anything unmapped."""
    status = coverage_status(report)
    ev, tabs = {}, {}
    for i, f in enumerate(report.findings):
        ev.setdefault(module_of_engine(f.engine), []).append(evidence_id(i))
    for n in report.tables:
        tabs.setdefault(module_of_table(n, report), []).append(n)
    out = []
    order = [RUN, *MODULES, OTHER]
    for name in order:
        ids, names = ev.get(name, []), tabs.get(name, [])
        if name == RUN:
            title, about, st = RUN_TITLE, "Deployment contract, partitions, task adapter and module coverage.", "run"
            if "integrity" in status:
                st = "recorded"
        elif name == OTHER:
            if not ids and not names:
                continue
            title, about, st = OTHER_TITLE, "Evidence not assigned to a registered module.", "recorded"
        else:
            spec = MODULES[name]
            title, about = spec["title"], spec["about"]
            st = status.get(name, "recorded" if ids or names else "not run")
        if name not in (RUN, OTHER) and not ids and not names and st == "not run":
            continue
        # Findings in priority order; stable evidence ids keep their original numbering.
        f = report.findings
        ids = sorted(ids, key=lambda i: (PRIORITY_ORDER.get(f[index_of(i)].priority, 3), index_of(i)))
        out.append(Section(name, title, about, st, ids, names, report))
    return out


def select_sections(report, mode=None, sections=None):
    """Sections to show: all (comprehensive), the requested modules (modular), or an explicit list."""
    allsec = build_sections(report)
    if mode is None:
        mode = report.metadata.get("report_mode", "comprehensive")
    if mode not in ("comprehensive", "modular"):
        raise ValueError("mode must be 'comprehensive' or 'modular'")
    names = [s.name for s in allsec]
    if sections is not None:
        if isinstance(sections, str):
            sections = [sections]
        unknown = [s for s in sections if s not in names]
        if unknown:
            raise ValueError(f"unknown sections {unknown}; this report has: {', '.join(names)}")
        keep = {RUN, *sections}
    elif mode == "modular":
        req = report.metadata.get("modules_requested") or [s for s in names if s not in (RUN, OTHER)]
        keep = {RUN, *req}
    else:
        keep = set(names)
    return mode, [s for s in allsec if s.name in keep]


# ------------------------------------------------------------------------------------------------- HTML fragments
def tag(text, cl=""):
    return f'<span class="tag {_e(cl)}">{_e(text)}</span>'


def table_html(d, maxrows=30):
    note = f'<p class="sub">Showing {maxrows} of {len(d):,} rows.</p>' if len(d) > maxrows else ""
    return f'<div class="scroll">{d.head(maxrows).round(5).to_html(index=False, escape=True)}</div>{note}'


def metrics_text(m):
    return " · ".join(f"{k}: {v:.4g}" if isinstance(v, float) else f"{k}: {v}" for k, v in m.items())


def evidence_html(report, i, *, images=True, open_=False, featured=False, table_anchor=True):
    from .report import plot

    f = report.findings[index_of(i)]
    parts = [
        f'<details id="{i}" class="evidence{" featured" if featured else ""}"{" open" if open_ else ""}><summary><span '
        f'class="ev-title">{i} · {_e(f.engine.replace("_", " "))} / {_e(f.code.replace("_", " "))}</span>'
        f'{tag(f.status, f.status)} {tag(f.priority, f.priority)}</summary><div class="inner ev-body"><p>{_e(f.summary)}</p>'
    ]
    if f.metrics:
        parts.append(f'<p class="sub">{_e(metrics_text(f.metrics))}</p>')
    if f.guidance:
        parts.append(f'<div class="guide">{_e(f.guidance)}</div>')
    if images and f.plot and f.table in report.tables:
        try:
            img = plot(f.plot, report.tables[f.table])
            if img:
                parts.append(f'<img alt="{_e(f.plot.replace("_", " "))}" src="data:image/png;base64,{img}">')
            else:
                parts.append('<p class="sub">No chart produced for this table scope.</p>')
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
            parts.append(
                f'<p class="tag warning">Chart unavailable: {_e(type(exc).__name__)}. Raw evidence preserved.</p>'
            )
    if f.table in report.tables:
        t = report.tables[f.table]
        anchor = f' id="table-{_e(f.table)}"' if table_anchor else ""
        parts.append(
            f"<details{anchor}><summary>Evidence table · {_e(f.table)} ({len(t):,} rows)</summary>{table_html(t)}</details>"
        )
    parts.append("</div></details>")
    return "".join(parts)


def section_html(report, s, *, images=True, open_all=False, featured=(), seen_tables=None):
    """One module section: heading, coverage status, findings (with figures) and supporting tables."""
    from .report import plot

    seen_tables = set() if seen_tables is None else seen_tables
    parts = [
        f'<section class="module" id="module-{_e(s.name)}"><h3>{_e(s.title)} {tag(s.status, "coverage")}</h3>'
        f'<p class="sub">{_e(s.about)}</p>'
    ]
    if not s.evidence_ids and not s.table_names:
        parts.append('<p class="sub">No evidence was recorded for this module in this run.</p>')
    ordered = [i for i in s.evidence_ids if i in featured] + [i for i in s.evidence_ids if i not in featured]
    for i in ordered:
        f = report.findings[index_of(i)]
        first = f.table not in seen_tables
        seen_tables.add(f.table)
        parts.append(
            evidence_html(
                report, i, images=images, open_=open_all or i in featured, featured=i in featured, table_anchor=first
            )
        )
    referenced = {f.table for f in report.findings}
    for n in s.table_names:
        if n in referenced or n == "split_positions":
            continue
        t = report.tables[n]
        img = ""
        if images and n in SUPPORTING_PLOTS:
            try:
                b = plot(SUPPORTING_PLOTS[n], t)
                img = f'<img alt="{_e(n)}" src="data:image/png;base64,{b}">' if b else ""
            except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
                img = '<p class="tag warning">Chart unavailable. Raw evidence preserved.</p>'
        parts.append(
            f'<details class="evidence" id="table-{_e(n)}"><summary>Supporting table · {_e(n)} ({len(t):,} '
            f'rows)</summary><div class="inner">{img}{table_html(t)}</div></details>'
        )
    parts.append("</section>")
    return "".join(parts)


def methods_rows(report):
    """Methods and assumptions recorded in the run's metadata, as (label, value) pairs."""
    m = report.metadata
    keys = [
        ("Task adapter", "task_adapter"),
        ("Deployment", "deployment"),
        ("Split", "split_mode"),
        ("Sampling basis for shift bounds", "sampling_basis"),
        ("Sampling units", "sampling_units"),
        ("Sampling description", "sampling_description"),
        ("Stability settings", "stability"),
        ("Report mode", "report_mode"),
        ("Modules requested", "modules_requested"),
        ("Modules executed", "modules_executed"),
        ("CarameLens version", "lens_version"),
        ("Evidence schema", "schema_version"),
        ("Rules version", "rules_version"),
    ]
    out = []
    for label, k in keys:
        if k in m and m[k] not in (None, "", [], {}):
            v = m[k]
            if isinstance(v, dict):
                v = ", ".join(f"{a}={b}" for a, b in v.items())
            elif isinstance(v, (list, tuple)):
                v = ", ".join(map(str, v))
            out.append((label, v))
    return out


def summary_html(report, *, max_issues=5):
    """Compact summary for a notebook cell: dataset, state, top issues and module coverage. No images."""
    return wrap(summary_body(report, max_issues=max_issues))


def summary_body(report, *, max_issues=5):
    from .dashboard import PRIORITIES, STATES

    meta = report.metadata
    a = report.assess()
    cards = [
        ("Rows", f"{meta.get('rows', 0):,}"),
        ("Features", meta.get("features", "—")),
        ("Task", meta.get("task_adapter") or meta.get("task", "—")),
        ("Findings", len(report.findings)),
        ("Predictors trained", meta.get("predictors_trained", 0)),
    ]
    parts = [
        f'<div class="sub">CarameLens {_e(meta.get("lens_version", ""))} · statistical evidence before training</div>'
        f"<h2>{_e(report.title)}</h2>",
        '<div class="metrics">'
        + "".join(f'<div class="metric"><span>{_e(k)}</span><strong>{_e(v)}</strong></div>' for k, v in cards)
        + "</div>",
        f'<div class="state"><strong>{_e(STATES.get(a["state"], a["state"]))}</strong><p>'
        + _e(
            ", ".join(f"{v} {PRIORITIES[k].lower()}" for k, v in a["issue_counts"].items()) or "No issue rule triggered"
        )
        + " · counts are not a score or certification.</p></div>",
    ]
    line = scope_line(report)
    if line:
        parts.append(f'<p class="sub">{_e(line)}</p>')
    issues = a["issues"][:max_issues]
    if issues:
        parts.append("<h3>Top of the review plan</h3><ol>")
        for x in issues:
            pre = " " + tag("Prerequisite module", "coverage") if x.get("scope") == "prerequisite" else ""
            parts.append(
                f"<li>{tag(PRIORITIES[x['priority']], x['priority'])}{pre} <strong>{_e(x['title'])}</strong> "
                f'<span class="sub">({_e(", ".join(x["evidence_ids"]))})</span><br>{_e(x["observation"])}</li>'
            )
        parts.append("</ol>")
        if len(a["issues"]) > max_issues:
            parts.append(f'<p class="sub">{len(a["issues"]) - max_issues} more issues in the full report.</p>')
    rows = [
        {"section": s.name, "title": s.title, "status": s.status, "findings": len(s.evidence_ids)}
        for s in _listed_sections(report)
    ]
    parts.append("<h3>Sections</h3>" + table_html(pd.DataFrame(rows), len(rows)))
    parts.append(
        '<p class="sub">report.show() renders the full report here; report.section(name) gives one module '
        "(findings, frames, figures); report.frame(name) and report.figure(evidence_id) return a DataFrame or a "
        "matplotlib Figure.</p>"
    )
    return "".join(parts)


def _listed_sections(report):
    """Every section for a comprehensive run; a modular run lists what ran (the scope line counts the rest)."""
    out = build_sections(report)
    if report.metadata.get("report_mode") != "modular":
        return out
    return [s for s in out if not (s.status.startswith("skipped") or s.status.startswith("not supported"))]


def text_summary(report, *, max_issues=5):
    """Plain-text summary for consoles and logs (same issues and counts as the HTML)."""
    from .dashboard import PRIORITIES, STATES

    meta = report.metadata
    a = report.assess()
    lines = [
        f"{report.title}",
        f"CarameLens {meta.get('lens_version', '')} · rows {meta.get('rows', 0):,} · features "
        f"{meta.get('features', '—')} · task {meta.get('task', '—')} · findings {len(report.findings)}",
        f"State: {STATES.get(a['state'], a['state'])}",
    ]
    line = scope_line(report)
    if line:
        lines.append(line)
    for x in a["issues"][:max_issues]:
        pre = " [prerequisite module]" if x.get("scope") == "prerequisite" else ""
        lines.append(f"  [{PRIORITIES[x['priority']]}]{pre} {x['title']} ({', '.join(x['evidence_ids'])})")
    if len(a["issues"]) > max_issues:
        lines.append(f"  ... {len(a['issues']) - max_issues} more issues")
    lines.append("Sections: " + ", ".join(f"{s.name} ({s.status})" for s in _listed_sections(report)))
    return "\n".join(lines)


NOTEBOOK_CSS = """
.clens{font:14px/1.5 system-ui,sans-serif;color:#191919;max-width:1100px}
.clens h2{font-size:21px;margin:4px 0 8px}.clens h3{font-size:16px;margin:14px 0 6px}
.clens .sub{color:#666;font-size:12.5px}.clens p{margin:6px 0}
.clens .metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;margin:10px 0}
.clens .metric{border:1px solid #e1e1e1;border-radius:8px;padding:8px 10px}
.clens .metric span{display:block;color:#666;font-size:11.5px}

.clens .metric strong{font-size:18px}.clens .state{border-left:4px solid #257de0;padding:8px 12px;background:#f6f8fa;border-radius:6px}
.clens .tag{font-size:11px;font-weight:650;padding:2px 6px;border-radius:4px;background:#eef1f4;color:#333}
.clens .tag.blocker,.clens .tag.warning{background:#fde7e3;color:#8a2a1c}
.clens .tag.review_first,.clens .tag.review{background:#fdeedf;color:#7a3e05}
.clens .tag.coverage{background:#e7f0fc;color:#1c4f8f}
.clens details.evidence{border:1px solid #e1e1e1;border-radius:8px;padding:6px 10px;margin:8px 0}
.clens summary{cursor:pointer}.clens .guide{background:#f6f8fa;border-radius:6px;padding:8px 10px;font-size:13px}
.clens .scroll{overflow:auto;max-height:420px}.clens table{border-collapse:collapse;font-size:12px}
.clens th,.clens td{border-bottom:1px solid #e7e7e7;padding:3px 8px;text-align:left}
.clens img{max-width:100%;height:auto}.clens ol{padding-left:20px}.clens li{margin:6px 0}
"""


def wrap(body):
    """Scope styles to the fragment so a notebook's own styles are untouched."""
    return f'<div class="clens"><style>{NOTEBOOK_CSS}</style>{body}</div>'


def full_fragment(report, *, mode=None, sections=None, images=True):
    """The whole report as one notebook fragment: summary, methods, then each selected section."""
    mode, chosen = select_sections(report, mode, sections)
    parts = [summary_body(report)]
    rows = methods_rows(report)
    if rows:
        parts.append(
            "<h3>Methods and assumptions</h3><ul>"
            + "".join(f"<li><strong>{_e(k)}:</strong> {_e(v)}</li>" for k, v in rows)
            + "</ul>"
        )
    seen = set()
    for s in chosen:
        parts.append(section_html(report, s, images=images, seen_tables=seen))
    limits = report.assess()["decision_limits"]
    parts.append("<h3>Limitations</h3><ul>" + "".join(f"<li>{_e(k)}</li>" for k in limits) + "</ul>")
    return wrap("".join(parts))


class LabelReview:
    """Top label-review rows with optional thumbnails; displays as a compact table in a notebook."""

    def __init__(self, frame, thumbnail=None, by_class=None, by="margin", cues=None):
        self.frame = frame
        self.by_class = by_class
        self.by = by
        self.cues = cues
        self._thumbnail = thumbnail
        self._images = None

    def _thumbs(self):
        if self._thumbnail is None:
            return None
        if self._images is None:  # computed once per object, so redisplay does not call the callback again
            self._images = [_image_uri(self._thumbnail(rid)) for rid in self.frame.row_id]
        return self._images

    def to_html(self):
        t = self.frame
        thumbs = self._thumbs()
        head = "".join(
            f"<th>{h}</th>"
            for h in (
                (["record"] if thumbs else [])
                + ["rank", "row id", "recorded", "alternative", "margin", "profile contrast"]
            )
        )
        rows = []
        for i, x in enumerate(t.itertuples()):
            img = (
                f'<td><img src="{thumbs[i]}" alt="row {html.escape(str(x.row_id))}" width="56"></td>' if thumbs else ""
            )
            if thumbs and thumbs[i] is None:
                img = "<td></td>"
            rows.append(
                f"<tr>{img}<td>{x.rank}</td><td>{html.escape(str(x.row_id))}</td><td>{html.escape(str(x.recorded))}"
                f"</td><td>{html.escape(str(x.alternative))}</td><td>{x.margin:+.2f}</td>"
                f"<td>{_signed(getattr(x, 'profile_contrast', np.nan))}</td></tr>"
            )
        note = (
            '<p class="sub">Positive neighbour margin: more reference neighbours carry the alternative class than the '
            "recorded one. Positive profile contrast: the row is closer to another class's reference mean. Candidates "
            "for review, not proven errors; omitted information can explain disagreement.</p>"
        )
        body = (
            f"<h3>Label review: top {len(t)} rows by "
            f"{dict(margin='neighbour margin', profile='class-profile contrast', both='both cues (margin order)')[self.by]}"
            f"</h3>{note}"
            f'<div style="overflow-x:auto"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'
            "</div>"
        )
        if self.cues is not None and len(self.cues):
            body += "<h3>Which cues flag a row</h3>" + table_html(self.cues, maxrows=10)
        if self.by_class is not None and len(self.by_class):
            body += "<h3>By recorded class</h3>" + table_html(self.by_class, maxrows=50)
        return wrap(body)

    def _repr_html_(self):
        return self.to_html()

    def __repr__(self):
        return f"LabelReview({len(self.frame)} rows)\n" + self.frame.to_string(index=False)


def _signed(v):
    return "" if v is None or not np.isfinite(v) else f"{v:+.2f}"


def _image_uri(img):
    """PNG data URI from PNG bytes or an image array; None when nothing usable was returned."""
    import base64
    import io

    if img is None:
        return None
    if isinstance(img, (bytes, bytearray)):
        data = bytes(img)
    else:
        from matplotlib.image import imsave

        arr = np.asarray(img)
        buf = io.BytesIO()
        imsave(buf, arr, format="png", cmap="gray_r" if arr.ndim == 2 else None)
        data = buf.getvalue()
    return "data:image/png;base64," + base64.b64encode(data).decode()

"""Self-contained guided/full report renderer; native disclosure + local anchors."""

from __future__ import annotations
import html
from pathlib import Path
from .assessment import eid, GRADES
import pandas as pd


def _static(name):
    """A report asset shipped in the package (read once at import)."""
    return (Path(__file__).with_name("static") / name).read_text(encoding="utf-8")


CSS = _static("report.css")
STATES = {
    "combined_diagnostics_blocked": "Combined diagnostics blocked",
    "geometry_unavailable": "Geometry diagnostics unavailable",
    "target_evidence_unavailable": "Target contrast diagnostics unavailable",
    "review_priority_findings": "Review priority findings",
    "review_descriptive_evidence": "Review descriptive evidence",
    "no_rules_triggered": "No summary rule triggered",
}
PRIORITIES = {
    "blocker": "Blocked",
    "review_first": "Review first",
    "investigate": "Investigate",
    "limitation": "Limitation",
}


def render(report, path, view="guided", mode=None, sections=None):
    if view not in ("guided", "full"):
        raise ValueError("view must be 'guided' or 'full'")
    from .presentation import methods_rows, section_html, select_sections

    mode, chosen = select_sections(report, mode, sections)
    e = lambda v: html.escape(str(v), quote=True)
    meta = report.metadata
    summary = report.assess()
    findings = report.findings
    ids = {eid(i): f for i, f in enumerate(findings)}
    shown = {i for sec in chosen for i in sec.evidence_ids}
    if mode == "modular" or sections is not None:
        # Only issues whose evidence is shown; the counts and state still describe the whole run.
        summary = dict(summary, issues=[x for x in summary["issues"] if set(x["evidence_ids"]) & shown])
        summary["featured_evidence_ids"] = [i for i in summary["featured_evidence_ids"] if i in shown]

    def link(i):
        f = ids[i]
        if i not in shown:
            return f'<span class="sub">{e(i)} · {e(f.code.replace("_", " "))} (section not shown)</span>'
        return f'<a href="#{e(i)}">{e(i)} · {e(f.code.replace("_", " "))}</a>'

    def tag(text, cl=""):
        return f'<span class="tag {e(cl)}">{e(text)}</span>'

    def issue(x):
        refs = "".join(link(i) for i in x["evidence_ids"])
        tables = "".join(
            f'<a href="#table-{e(n)}">{e(n.replace(chr(95), chr(32)))}</a>' for n in x.get("supporting_tables", [])
        )
        return (
            f'<article class="issue {e(x["priority"])}" id="issue-{e(x["id"])}"><div '
            f'class="tags">{tag(PRIORITIES[x["priority"]], x["priority"])}'
            f"{tag(GRADES[x['evidence_grade']], x['evidence_grade'])}"
            + (tag("Prerequisite module", "coverage") if x.get("scope") == "prerequisite" else "")
            + "</div>"
            f'<h3>{e(x["title"])}</h3><p>{e(x["observation"])}</p><p class="action"><strong>Investigate:</strong> '
            f"{e(x['next_action'])}</p>"
            f'<p class="limit"><strong>Limit:</strong> {e(x["limitation"])}</p><div class="links">{refs}</div>'
            + (f'<div class="links"><span class="sub">Tables:</span>{tables}</div>' if tables else "")
            + "</article>"
        )

    def table(d, maxrows=30):
        return f'<div class="scroll">{d.head(maxrows).round(5).to_html(index=False, escape=True)}</div>'

    parts = [
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
        f'content="width=device-width,initial-scale=1"><title>{e(report.title)}</title><style>{CSS}</style></head><body><a '
        f'class="skip" href="#plan">Skip to findings</a><main><header class="hero"><div '
        f'class="sub">CarameLens {e(meta.get("lens_version", ""))} · statistical evidence before training · '
        f"{e(mode)} report</div><h1>{e(report.title)}</h1>"
    ]
    cards = [
        ("Rows", f"{meta.get('rows', 0):,}"),
        ("Features", meta.get("features", "—")),
        ("Task", meta.get("task_adapter") or meta.get("task", "—")),
        ("Split", meta.get("split_mode", "—")),
        ("Predictors trained", meta.get("predictors_trained", 0)),
    ]
    parts.append(
        '<div class="metrics">'
        + "".join(f'<div class="metric"><span>{e(k)}</span><strong>{e(v)}</strong></div>' for k, v in cards)
        + "</div>"
    )
    state = summary["state"]
    counts = summary["issue_counts"]
    parts.append(
        f'<div class="state {"blocker" if state == "combined_diagnostics_blocked" else ""}"><strong>{e(STATES[state])}</strong>'
        f"<p>{e(', '.join(f'{v} {PRIORITIES[k].lower()}' for k, v in counts.items()) or 'No issue rule triggered')} "
        f"· {len(findings)} underlying findings. These counts are not a score or "
        f"certification.</p></div>"
    )
    scope_notes = []
    if any(x["id"] == "provenance_unknown" for x in summary["issues"]):
        scope_notes.append("Observed availability remains unverified; no clearance for predictive use.")
    if not summary["target_supplied"]:
        scope_notes.append("No target supplied; target-related diagnostics are not applicable.")
    from .presentation import scope_line

    line = scope_line(report)
    if line:
        scope_notes.insert(0, line)
    if scope_notes:
        parts.append('<p class="sub">' + e(" ".join(scope_notes)) + "</p>")
    parts.append(
        '<nav class="nav" aria-label="Report sections"><a href="#plan">Review plan</a><a href="#scope">Scope and '
        'limits</a><a href="#methods">Methods and coverage</a><a href="#evidence">Evidence by module</a></nav></header>'
    )
    parts.append(
        '<section class="panel" id="plan"><h2>Prioritized review plan</h2><p class="sub">Rules group related '
        "findings; priority is the order of investigation, not calibrated risk. Each issue links to the underlying "
        "evidence.</p>"
    )
    issues = summary["issues"]
    # Show every blocker and review-first item regardless of count, then fill
    # to five recommendations; tail is expandable, not discarded.
    topn = max(5, sum(x["priority"] in ("blocker", "review_first") for x in issues))
    parts.extend(issue(x) for x in issues[:topn])
    if len(issues) > topn:
        parts.append(f"<details><summary>Additional findings and limitations ({len(issues) - topn})</summary>")
        parts.extend(issue(x) for x in issues[topn:])
        parts.append("</details>")
    if not issues:
        parts.append(
            "<p>No summary rule triggered. Review the diagnostic scope and all evidence; this does not certify the dataset.</p>"
        )
    if summary["featured_evidence_ids"]:
        parts.append(
            '<h3>Suggested visual evidence</h3><div class="links">'
            + "".join(link(x) for x in summary["featured_evidence_ids"])
            + '</div><p class="sub">The selected plots are expanded in All evidence below, without duplicating their images.</p>'
        )
    parts.append('</section><section class="panel" id="scope"><h2>Scope and limits</h2>')
    parts.append(
        f"<p>Reference / discovery / evaluation rows: {e(meta.get('split_rows', 'not recorded'))}. "
        f"Unassigned input rows: {e(meta.get('unassigned_rows', 'not recorded'))}.</p>"
    )
    if "geometry_complete_rows" in meta:
        parts.append(
            f"<p>Geometry-eligible rows: {e(meta['geometry_complete_rows'])}; sampled: "
            f"{e(meta.get('geometry_sample_rows'))}; "
            f"complete labeled sample: {e(meta.get('target_complete_sample_rows', 'not applicable'))}.</p>"
        )
    if "raw_source_rows" in meta:
        parts.append(
            f"<p>{e(meta.get('source_preparation', ''))} Raw source rows: {e(meta['raw_source_rows'])}; "
            f"repeated-time extras: {e(meta.get('extra_repeated_timestamp_rows'))}; reindexed "
            f"hours: {e(meta.get('reindexed_hours'))}; absent target hours: {e(meta.get('raw_absent_hours'))}.</p>"
        )
    parts.append(
        '<p class="sub">Status counts: '
        + e(summary["evidence_counts"])
        + ". Not applicable and unavailable are not successful checks.</p>"
    )
    scope = pd.DataFrame([{"engine": x["engine"], **x["counts"]} for x in summary["engine_scope"]]).fillna(0)
    if len(scope):
        parts.append(table(scope, len(scope)))
    parts.append("<ul>" + "".join(f"<li>{e(k)}</li>" for k in summary["decision_limits"]) + "</ul></section>")
    rows = methods_rows(report)
    parts.append('<section class="panel" id="methods"><h2>Methods, assumptions and coverage</h2>')
    if rows:
        parts.append('<dl class="methods">' + "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in rows) + "</dl>")
    cov = report.tables.get("module_coverage")
    if cov is not None:
        parts.append(
            '<p class="sub">Module coverage for this run. Skipped and not applicable modules were not assessed; '
            "they are not passed checks.</p>" + table(cov, len(cov))
        )
    parts.append("</section>")
    parts.append(
        '<section class="panel" id="evidence"><div class="row"><h2>Evidence by module</h2><button '
        'type="button" id="open-all">Expand all</button><button type="button" id="close-all">Collapse '
        'all</button></div><p class="sub">Full evidence records and CSV tables are retained in the audit bundle. '
        "Table previews are capped at 30 rows.</p>"
        '<nav class="nav" aria-label="Modules">'
        + "".join(f'<a href="#module-{e(sec.name)}">{e(sec.title)}</a>' for sec in chosen)
        + "</nav>"
    )
    featured = set(summary["featured_evidence_ids"])
    seen_tables = set()
    for sec in chosen:
        parts.append(section_html(report, sec, open_all=view == "full", featured=featured, seen_tables=seen_tables))
    parts.append(
        '</section><p class="sub">CarameLens report · rules '
        + e(summary["rules_version"])
        + ". Offline, deterministic diagnostic presentation.</p></main>"
    )
    parts.append("<script>" + _static("report.js") + "</script></body></html>")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(parts), encoding="utf-8")
    return p

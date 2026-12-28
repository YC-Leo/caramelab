"""Deterministic evidence synthesis; rule-based triage, not a risk score.

Every issue links to actual evidence by stable report-local IDs. Priorities are
workflow order. Cross-partition means observed agreement in stated statistic,
not a hypothesis test, causal claim, or population replication.
"""

from collections import Counter
import math
import pandas as pd

RULE_VERSION = "1.0"
PRIORITY = {"blocker": 0, "review_first": 1, "investigate": 2, "limitation": 3}
GRADES = {
    "measured": "Direct measurement",
    "cross_partition": "Cross-partition descriptive pattern",
    "permutation": "Permutation evidence (assumption-dependent)",
    "descriptive": "Descriptive signal",
    "unavailable": "Insufficient / unavailable evidence",
}


def eid(i):
    return f"e{i + 1:03d}"


def finite(v):
    try:
        return v is not None and math.isfinite(float(v))
    except (ValueError, TypeError):
        return False


def fmt(v, digits=3):
    return f"{float(v):.{digits}f}" if finite(v) else "unavailable"


def assess(report):
    """Create machine-readable issues and a scope-aware diagnostic plan.
    All rules derive only from existing computed evidence, never feature names.
    """
    rows = report.findings
    tables = report.tables
    meta = report.metadata
    by = {}
    for i, f in enumerate(rows):
        by.setdefault((f.engine, f.code), []).append((eid(i), f))

    def get(engine, code):
        return by.get((engine, code), [(None, None)])[0]

    def m(engine, code):
        _, f = get(engine, code)
        return f.metrics if f else {}

    def links(*keys):
        return list(dict.fromkeys(ref for key in keys for ref, _ in by.get(key, [])))

    issues = []

    def add(key, title, priority, grade, observation, action, limit, refs, plot=None):
        if not refs:
            return
        issues.append(
            dict(
                id=key,
                title=title,
                priority=priority,
                evidence_grade=grade,
                observation=observation,
                next_action=action,
                limitation=limit,
                evidence_ids=refs,
                primary_evidence_id=plot if plot in refs else None,
            )
        )

    def good(engine, code):
        _, f = get(engine, code)
        return f is not None and f.status in ("descriptive", "measured")

    def primary(engine, code):
        ref, f = get(engine, code)
        return (
            ref
            if f and f.plot and f.table in tables and len(tables[f.table]) and f.status in ("measured", "descriptive")
            else None
        )

    # 1. A blocked joint audit is not a successful audit, even if marginal
    # associations are high. Unknown provenance is not proof of leakage.
    av = m("integrity", "availability")
    aref, af = get("integrity", "availability")
    blocked = any(f.code == "unsafe_availability" for f in rows)
    if blocked:
        unsafe = bool(af and af.priority == "critical")
        availability_table = tables.get("availability")
        declared = (
            int(availability_table.post_outcome.sum())
            if availability_table is not None and "post_outcome" in availability_table
            else 0
        )
        reason = (
            f"{av.get('late_entries', 0):,} late entries and {declared} column(s) declared "
            f"post-outcome; combined diagnostics withheld."
            if unsafe
            else (
                f"Required provenance unresolved ({av.get('unknown_entries', 0):,} unknown "
                f"present entries); combined diagnostics withheld."
            )
        )
        add(
            "provenance_block",
            "Resolve feature availability before interpreting combined diagnostics",
            "blocker",
            "measured" if av.get("late_entries", 0) > 0 else "descriptive" if unsafe else "unavailable",
            reason,
            "Review the availability table, establish the actual prediction origin, correct declarations or remove "
            "unsafe inputs, then rerun.",
            "An unsafe declaration or late timestamp is not a measured model leakage impact. Marginal effects are descriptive only.",
            [aref] + [eid(i) for i, f in enumerate(rows) if f.code == "unsafe_availability"]
            if aref
            else [eid(i) for i, f in enumerate(rows) if f.code == "unsafe_availability"],
        )
    elif av.get("unknown_entries", 0) > 0:
        add(
            "provenance_unknown",
            "Feature availability has not been fully verified",
            "limitation",
            "unavailable",
            f"{av['unknown_entries']:,} present observed feature entries have unknown availability at prediction origin.",
            "For predictive use, provide source timestamps or verified feature availability declarations; rerun in strict mode.",
            "Unknown is neither evidence of leakage nor a clearance. For exploratory unsupervised analysis this may not be relevant.",
            links(("integrity", "availability")),
        )

    f = m("integrity", "feature_integrity")
    cov = m("geometry", "eligible_coverage")
    low = finite(cov.get("minimum_eligible_fraction")) and cov["minimum_eligible_fraction"] < cov.get(
        "review_threshold", 0.8
    )
    if f.get("missing_entries", 0) > 0 or (f.get("target_missing") or 0) > 0:
        obs = f"{f.get('missing_entries', 0):,} missing/nonfinite feature entries"
        if f.get("target_missing") is not None:
            obs += f"; {f['target_missing']:,} missing/nonfinite targets"
        obs += "."
        if low:
            obs += f" Minimum geometry-eligible partition coverage: {cov['minimum_eligible_fraction']:.1%}."
        miss_assoc = tables.get("missingness_target")
        if miss_assoc is not None and len(miss_assoc):
            vals = pd.to_numeric(miss_assoc.reference_effect, errors="coerce")
            if vals.notna().any():
                row = miss_assoc.loc[vals.idxmax()]
                obs += (
                    f" Top reference missing-indicator effect: {row.feature} ({fmt(row.reference_effect)}, "
                    f"evaluation {fmt(row.evaluation_effect)}; {row.metric})."
                )
            else:
                obs += " Missing-indicator target association lacks reference support."
        add(
            "missing_coverage",
            "Investigate missing values and diagnostic coverage",
            "review_first",
            "measured",
            obs,
            "Review highest-missing columns and co-missingness; verify source outages, join logic and target "
            "availability before deciding whether to impute or exclude.",
            "Missing entries are not missing rows. Coverage may also be reduced by unseen categories or changes "
            "from reference-constant columns. No MCAR/MAR/MNAR mechanism is established.",
            links(
                ("integrity", "feature_integrity"),
                ("integrity", "co_missingness"),
                ("integrity", "missingness_overlap"),
                ("integrity", "missingness_target_association"),
                ("geometry", "eligible_coverage"),
            ),
            primary("geometry", "eligible_coverage") if low else primary("integrity", "feature_integrity"),
        )
    elif low:
        add(
            "coverage",
            "Geometry covers only part of the supplied population",
            "review_first",
            "measured",
            f"Minimum eligible coverage across partitions: {cov['minimum_eligible_fraction']:.1%}.",
            "Inspect reference-unseen levels, changes in constant features, eligibility and split composition; "
            "separate unsupported rows before comparing effects.",
            "Eligibility is not a random sample guarantee; the 80% trigger is a review heuristic.",
            links(("geometry", "eligible_coverage")),
            primary("geometry", "eligible_coverage"),
        )
    if f.get("duplicates", 0) > 0 or f.get("conflicting_groups", 0) > 0:
        add(
            "duplicate_conflicts",
            "Review repeated feature vectors and target conflicts",
            "review_first" if f.get("conflicting_groups", 0) > 0 else "investigate",
            "measured",
            f"{f.get('duplicates', 0):,} extra exact feature duplicates; {f.get('conflicting_groups', 0):,} "
            f"feature-vector groups with conflicting targets.",
            "Check identifiers, repeated measurements, acquisition precision, grouping and target definitions before deduplication.",
            "Repeated vectors may be legitimate, and contradictory targets may reflect omitted information or "
            "natural randomness; not proven label errors.",
            links(("integrity", "feature_integrity")),
        )
    if f.get("constant_features", 0) > 0:
        add(
            "constant_features",
            "Inspect constant or empty observed columns",
            "investigate",
            "measured",
            f"{f['constant_features']:,} columns have zero or one observed unique value.",
            "Check extraction scope and source semantics. Keep meaningful structural indicators if they vary in another population.",
            "This count does not establish a safe permanent feature deletion.",
            links(("integrity", "feature_integrity")),
        )
    ids = m("integrity", "identifier_like")
    if ids:
        names = ids["features"]
        add(
            "identifier_columns",
            "Declare identifier-like columns as metadata",
            "review_first",
            "descriptive",
            f"{ids['columns']:,} column(s) look like row identifiers: {', '.join(names[:5])}"
            + (" ..." if len(names) > 5 else "")
            + ". Any relevance they show may come from row order rather than the measured process.",
            "If a column only labels rows, pass it in roles={'metadata': [...]} and rerun; otherwise keep it and "
            "document why it is a measurement.",
            "Distinctness and row-order rules are heuristics; a genuine measurement can match them.",
            links(("integrity", "identifier_like")),
        )
    ti = m("integrity", "time_integrity")
    if (ti.get("same_time_within_entity") or 0) > 0 or (ti.get("intervals_over_1_5_median") or 0) > 0:
        add(
            "time_cadence",
            "Review time interval or repeated timestamp patterns",
            "investigate",
            "descriptive",
            f"{ti.get('same_time_within_entity', 0):,} repeated within-entity intervals; "
            f"{ti.get('intervals_over_1_5_median') or 0:,} intervals above 1.5× median.",
            "Confirm expected cadence, timezone, entity keys, and whether events are intentionally irregular.",
            "A longer interval is not proof of missing readings unless a regular cadence is established.",
            links(("integrity", "time_integrity")),
        )
    sh = m("stability", "marginal_shift")
    rs = m("stability", "relationship_shift")
    if sh.get("flags", 0) > 0 or rs.get("flags", 0) > 0:
        add(
            "population_shift",
            "Compare feature populations across splits",
            "investigate",
            "permutation" if sh.get("flags", 0) > 0 else "descriptive",
            f"{sh.get('flags', 0):,} marginal-distribution flags beyond the {sh.get('sampling_basis', 'recorded')} "
            f"sampling bound; {rs.get('flags', 0):,} marginal target-relationship changes beyond their approximate "
            f"bootstrap range.",
            "Inspect flagged features, sample composition and collection conditions before attributing a change to "
            "the target process.",
            "A flag needs both the practical threshold and the family-wise sampling bound; the bound is exact only for "
            "partitions CarameLens randomized. Marginal drift is not proof of concept drift.",
            links(("stability", "marginal_shift"), ("stability", "relationship_shift")),
            primary("stability", "marginal_shift")
            if sh.get("flags", 0) > 0
            else primary("stability", "relationship_shift"),
        )

    if not blocked:
        # Support limitations independent of meaningful target disagreement.
        u = m("sufficiency", "unresolved_contrasts")
        if finite(u.get("outside_support_fraction")) and u["outside_support_fraction"] > 0.1:
            add(
                "distance_support",
                "Review held-out rows outside discovery distance support",
                "review_first",
                "descriptive",
                f"{u['outside_support_fraction']:.1%} of queried evaluation anchors exceed discovery distance support.",
                "Segment unsupported anchors by time, entity and feature ranges; obtain comparable reference "
                "observations before generalizing.",
                "Support depends on the selected distance and reference population; this is not an OOD ground-truth detector.",
                links(
                    ("sufficiency", "unresolved_contrasts"),
                    ("geometry", "eligible_coverage"),
                    ("sufficiency", "contrast_structure"),
                ),
                primary("sufficiency", "unresolved_contrasts"),
            )
        lab = m("label_integrity", "pooled_margin")
        if (
            lab.get("positive_margin_rows", 0) > 0
            or lab.get("positive_profile_rows", 0) > 0
            or lab.get("unseen_reference_class_rows", 0) > 0
        ):
            add(
                "label_review",
                "Review labels with local feature disagreement",
                "investigate",
                "descriptive",
                f"{lab.get('positive_margin_rows', 0):,} of {lab.get('evaluated', 0):,} evaluated "
                f"labels have higher local support for an alternative; {lab.get('positive_profile_rows', 0):,} sit "
                f"closer to another class profile ({lab.get('both_cues_rows', 0):,} both); "
                f"{lab.get('unseen_reference_class_rows', 0):,} unseen reference labels.",
                "Inspect the top rows by each cue (report.label_review(k, by='margin' or 'profile')): the margin "
                "finds isolated and boundary errors, the profile finds errors repeated in a cluster. Check class-pair "
                "patterns and independent ground truth; sample flagged and unflagged records.",
                "This is a candidate review queue, not the number of mislabeled records. Do not relabel automatically.",
                links(
                    ("label_integrity", "pooled_margin"),
                    ("sufficiency", "unresolved_contrasts"),
                    ("integrity", "feature_integrity"),
                ),
                primary("label_integrity", "pooled_margin"),
            )
        # Pair interaction: compare *same discovery-selected pair*. The 0.02
        # threshold is an explicit presentation policy, not a calibrated test.
        joint = m("information", "nonlinear_joint")
        if "selected_discovery_excess" in joint:
            d = joint.get("selected_discovery_excess")
            e = joint.get("selected_evaluation_excess")
            persist = finite(d) and finite(e) and d >= 0.02 and e >= 0.02
            if persist:
                msg = "Discovery-selected excess information remains positive on evaluation"
            elif not finite(e):
                msg = "Selected pair lacks adequate evaluation support"
            else:
                msg = "Pair excess does not meet the two-split presentation rule"
            add(
                "joint_information",
                msg,
                "investigate" if persist else "limitation",
                "cross_partition" if persist else "unavailable" if not finite(e) else "descriptive",
                f"Adjusted excess joint MI / target entropy: discovery {fmt(d)}, evaluation "
                f"{fmt(e)}; screened {joint.get('screened_pairs', 0):,} of {joint.get('possible_pairs', 0):,} "
                f"eligible pairs.",
                "Inspect joint-cell counts and the reference discretization; compare against negative controls or "
                "independent samples before retaining a pair.",
                "Both values ≥0.02 is a presentation heuristic, not significance, all-feature conditional relevance "
                "or proof of synergy. Pair and bin choices constrain the result.",
                links(
                    ("information", "nonlinear_joint"),
                    ("information", "interaction_cells"),
                    ("information", "nonlinear_marginal"),
                ),
                primary("information", "interaction_cells") or primary("information", "nonlinear_joint"),
            )
        ct = tables.get("contrast_context_profile")
        cm = m("sufficiency", "contrast_structure")
        if good("sufficiency", "unresolved_contrasts"):
            grade = "descriptive"
            obs = f"Mean local target-pair loss {fmt(u.get('pair_loss'), 4)} ({u.get('loss_definition', 'defined contrast')})."
            if ct is not None and len(ct) >= 2:
                dcol = pd.to_numeric(ct.discovery_mean, errors="coerce")
                valid = dcol.dropna()
                if len(valid) >= 2:
                    # choose high/low discovery bins; no evaluation rank selection
                    lo, hi = valid.idxmin(), valid.idxmax()
                    dl, dh = ct.loc[lo, "discovery_mean"], ct.loc[hi, "discovery_mean"]
                    el, eh = ct.loc[lo, "evaluation_mean"], ct.loc[hi, "evaluation_mean"]
                    if finite(el) and finite(eh) and dh > dl and eh > el:
                        grade = "cross_partition"
                        obs += (
                            f" Discovery high/low context order persisted on evaluation ({fmt(eh, 4)} "
                            f"vs {fmt(el, 4)}) for {cm.get('selected_context', 'selected context')}."
                        )
                    elif finite(el) and finite(eh):
                        obs += f" Discovery high/low context order did not persist on evaluation ({fmt(eh, 4)} vs {fmt(el, 4)})."
                    else:
                        obs += " An evaluation context bin lacks support."
            add(
                "unexplained_structure",
                "Investigate where local target disagreement concentrates",
                "investigate",
                grade,
                obs,
                "Inspect context profiles, local row pairs, label quality, sampling support and candidate "
                "measurements in high-disagreement regions.",
                "These contrasts are not fitted residuals, irreducible error, missing-information percentage or "
                "evidence identifying an omitted variable. Cross-partition order alone is not statistical "
                "significance.",
                links(
                    ("sufficiency", "unresolved_contrasts"),
                    ("sufficiency", "contrast_structure"),
                    ("sufficiency", "contrast_context_profile"),
                ),
                primary("sufficiency", "contrast_context_profile") or primary("sufficiency", "unresolved_contrasts"),
            )
        # Candidate restoration: separate scope from legacy shortlist. Surface
        # harm even when aggregate improvement is positive, don't hide failures.
        path = tables.get("saturation_path")
        sat = m("candidate_information", "saturation")
        if path is not None and len(path):
            if len(path) > 1:
                first, last = path.iloc[0], path.iloc[-1]
                dg = last.discovery_cumulative_gain
                eg = last.evaluation_cumulative_gain
                grade = "cross_partition" if finite(dg) and finite(eg) and dg > 0 and eg > 0 else "descriptive"
                obs = (
                    f"Full-rematch discovery-selected path: {first.evaluation_loss:.4f} → {last.evaluation_loss:.4f} "
                    f"held-out local pair loss; {last.groups_total} added groups."
                )
                priority = "investigate"
                neg = int((path.iloc[1:].evaluation_incremental_gain < 0).sum())
                if neg:
                    obs += f" {neg} held-out incremental stage(s) worsened."
                cx = tables.get("saturation_context")
                if cx is not None and len(cx):
                    b = pd.to_numeric(cx.evaluation_baseline_loss, errors="coerce")
                    a = pd.to_numeric(cx.evaluation_final_loss, errors="coerce")
                    harm = int((a > b + 1e-10).sum())
                    benefit = int((a < b - 1e-10).sum())
                    obs += f" Supported context bins improved: {benefit}; worsened: {harm}."
                    if harm:
                        priority = "review_first"
                wt = tables.get("saturation_weight_sensitivity")
                if wt is not None and len(wt) and (wt.evaluation_gain <= 0).any():
                    obs += " At least one fixed candidate weight did not improve held-out loss."
                add(
                    "candidate_path",
                    "Review measured additional feature groups and context trade-offs",
                    priority,
                    grade,
                    obs,
                    "Review selected groups, provenance, per-context changes, fixed weight sensitivity and "
                    "discovery frontier. Investigate worsened bins before any feature changes.",
                    "Same sampled path only. Candidate groups and weights are declared; chance gains and omitted "
                    "groups remain possible. No prediction improvement or sufficiency bound.",
                    links(
                        ("candidate_information", "saturation"),
                        ("candidate_information", "saturation_context"),
                        ("candidate_information", "saturation_weight_sensitivity"),
                        ("candidate_information", "restoration"),
                    ),
                    primary("candidate_information", "saturation_context")
                    if priority == "review_first"
                    else primary("candidate_information", "saturation"),
                )
            else:
                add(
                    "candidate_path",
                    "No positive discovery step in the screened candidate path",
                    "limitation",
                    "descriptive",
                    f"Baseline only. Stop: {sat.get('stop_reason', 'not provided')}.",
                    "Inspect candidate scope and frontier; consider new measured groups or another declared metric.",
                    "A bounded discovery stop is not proof of sufficiency or absence of useful unmeasured variables.",
                    links(("candidate_information", "saturation"), ("candidate_information", "restoration")),
                    primary("candidate_information", "saturation"),
                )
        elif good("candidate_information", "restoration"):
            rest = m("candidate_information", "restoration")
            add(
                "candidate_shortlist",
                "Inspect measured candidate restoration on the fixed shortlist",
                "investigate",
                "descriptive",
                f"Discovery-selected legacy shortlist group: held-out gain {fmt(rest.get('heldout_gain'), 4)}.",
                "Review measured candidate availability and shortlist scope; use the full-rematch path when supported.",
                "Legacy fixed shortlist and full-reference path have different scopes and must not be numerically combined.",
                links(("candidate_information", "restoration")),
                primary("candidate_information", "restoration"),
            )

        spec = m("geometry", "spectral_redundancy")
        proj = m("geometry", "projection_preservation")
        if spec.get("correlated_pairs", 0) > 0 or (finite(proj.get("recall")) and proj["recall"] < 0.9):
            obs = f"{spec.get('correlated_pairs', 0):,} reference numeric pairs have |r| ≥0.95."
            if finite(proj.get("recall")):
                obs += f" Held-out 90%-variance projection recall {proj['recall']:.1%}."
            ab = tables.get("observed_ablation")
            if ab is not None and len(ab):
                d = pd.to_numeric(ab.discovery_delta_loss, errors="coerce")
                if d.notna().any():
                    pos = d.idxmax()
                    rec = ab.loc[pos]
                    ev = rec.evaluation_delta_loss
                    if finite(ev) and ev > 0:
                        obs += (
                            f" Removing discovery-ranked block of {rec.feature_count} column(s) increased "
                            f"held-out loss by {ev:.4f}."
                        )
            add(
                "representation",
                "Inspect redundancy and geometry before reducing dimension",
                "investigate",
                "descriptive",
                obs,
                "Inspect the reference spectrum, correlation components, projection preservation and observed-block "
                "deletion tests; preserve useful groups.",
                "Correlation is not dispensability. Connected components are transitive; variance preservation is "
                "not target information preservation.",
                links(
                    ("geometry", "spectral_redundancy"),
                    ("geometry", "projection_preservation"),
                    ("geometry", "observed_ablation"),
                ),
                primary("geometry", "observed_ablation") or primary("geometry", "spectral_redundancy"),
            )
        ns = tables.get("noise_stress")
        if good("geometry", "noise_stress") and ns is not None and len(ns) > 1:
            a, b = ns.iloc[0], ns.iloc[-1]
            if finite(a.neighbor_recall) and finite(b.neighbor_recall):
                add(
                    "noise_sensitivity",
                    "Synthetic-noise sensitivity of feature geometry",
                    "investigate",
                    "descriptive",
                    f"Adding {int(b.noise_dimensions)} independent simulated columns changed "
                    f"five-match recall from {a.neighbor_recall:.1%} to {b.neighbor_recall:.1%}.",
                    "Assess distance scaling, noise-sensitive representations and dimensionality reduction using "
                    "independent validation.",
                    "This is an opt-in synthetic stress test, not evidence that actual observed features are noise.",
                    links(("geometry", "noise_stress"), ("geometry", "observed_ablation")),
                    primary("geometry", "noise_stress"),
                )

    # A single scoped limitation groups the many repeat engine abstentions.
    unavailable = [
        eid(i)
        for i, f in enumerate(rows)
        if f.status in ("unsupported", "inconclusive") and f.code not in ("availability", "unsafe_availability")
    ]
    if unavailable and not blocked:
        add(
            "unsupported_checks",
            "Some diagnostics are unavailable or inconclusive",
            "limitation",
            "unavailable",
            f"{len(unavailable)} finding(s) report unavailable or inconclusive evidence.",
            "Review the linked findings for missing support, sample/work budgets or required inputs. Rerun only "
            "after resolving the stated limitation.",
            "An abstention is not a passed check, a zero effect, or evidence of data quality.",
            unavailable,
        )
    # candidate provenance is independent: unsafe candidates are withheld,
    # not necessarily a blocker for observed-feature diagnostics.
    cav = tables.get("candidate_availability")
    if cav is not None and len(cav):
        unsafe = int((cav.provenance_status == "unsafe").sum())
        unk = int(cav.unknown.sum())
        if unsafe or unk:
            refs = links(("candidate_information", "restoration"), ("candidate_information", "saturation"))
            if refs:
                add(
                    "candidate_provenance",
                    "Verify candidate feature availability",
                    "review_first" if unsafe else "limitation",
                    "measured" if unsafe else "unavailable",
                    f"{unsafe} candidate columns marked unsafe; {unk:,} present candidate entries with unknown availability.",
                    "Check the separate candidate availability table; unsafe groups cannot be used; strict mode "
                    "requires known provenance.",
                    "Candidate provenance is distinct from baseline feature availability. Unknown is not clearance.",
                    refs,
                )

    cal = m("calibration", "heldout_family")
    if cal.get("family_size"):
        n = cal["family_size"]
        j = cal["rejected"]
        tested = cal["tested"]
        limited = not cal["resolution_can_reject"] or tested == 0
        add(
            "calibrated_family",
            "Review held-out permutation evidence",
            "investigate" if j else "limitation" if limited else "investigate",
            "unavailable" if tested == 0 else "permutation",
            f"{j}/{n} selected hypotheses rejected by Holm (alpha={cal['alpha']:g}); {tested} tested. "
            + ("" if cal["resolution_can_reject"] else "Permutation resolution prevents any rejection."),
            "Inspect observed effects, null reference effects, family membership, excluded rows and the declared "
            "unit-exchangeability assumption.",
            "Only the selected association family is calibrated. Not conditional relevance, interaction-specific "
            "inference, missingness mechanism, or feature sufficiency. Non-rejection is not proof of independence.",
            links(("calibration", "heldout_family")),
            primary("calibration", "heldout_family"),
        )
    elif get("calibration", "heldout_family")[1] is not None:
        _, f = get("calibration", "heldout_family")
        if f.status != "not_applicable":
            add(
                "calibration_abstained",
                "Calibration was not performed",
                "limitation",
                "unavailable",
                f.summary,
                "Resolve the declared sampling/assumption requirements before requesting inference.",
                "Other diagnostics remain descriptive; abstention is not a passed test.",
                links(("calibration", "heldout_family")),
            )
    am = m("ambiguity", "two_panel")
    if not blocked and am.get("evaluation_eligible", 0) >= 30:
        obs = (
            f"{am['evaluation_eligible']}/{am['evaluation_n']} eligible anchors; cross-panel "
            f"ambiguity {fmt(am.get('reference_ambiguity'), 4)}, query disagreement {fmt(am.get('query_disagreement'), 4)}, "
            f"signed excess {fmt(am.get('query_excess'), 4)}."
        )
        if finite(am.get("within_panel_ambiguity")):
            obs += (
                f" Within-panel component {fmt(am['within_panel_ambiguity'], 4)}; between-panel "
                f"component {fmt(am['between_panel_ambiguity'], 4)}."
            )
        if "concordant_contradictions" in am:
            obs += f" {am['concordant_contradictions']} concordant-majority contradiction review candidates."
        ct = tables.get("ambiguity_contexts")
        if ct is not None:
            for line in ct.itertuples():
                if finite(line.evaluation_gap):
                    obs += (
                        f" {line.channel.replace('_', ' ')} context {line.context}: discovery gap "
                        f"{fmt(line.discovery_gap, 3)}, fixed evaluation gap {fmt(line.evaluation_gap, 3)}."
                    )
        rep = tables.get("ambiguity_replication")
        if rep is not None:
            for row in rep.itertuples():
                if finite(row.evaluation_gap):
                    obs += (
                        f" Disjoint-reference {row.channel} ({row.context}) held-out gap {fmt(row.evaluation_gap, 3)}."
                    )
        refs = links(
            ("ambiguity", "two_panel"),
            ("ambiguity", "reference_components"),
            ("ambiguity", "scale_sensitivity"),
            ("ambiguity", "context_contrast"),
            ("ambiguity", "reference_replication"),
        )
        add(
            "ambiguity_evidence",
            "Separate local reference ambiguity from query-specific contradiction",
            "investigate",
            "descriptive",
            obs,
            "Review the two-panel scatter, fixed context contrasts and neighborhood-scale sensitivity; compare "
            "candidate feature restoration and label review evidence.",
            "Disjoint panels can share dependence, support varies, and signed excess is not an additive "
            "decomposition or noise floor. Missing information and stochastic variation can be observationally "
            "indistinguishable.",
            refs,
            primary("ambiguity", "two_panel"),
        )
    mp = tables.get("ambiguity_missing_projection")
    if not blocked and mp is not None:
        z = mp[mp.partition == "evaluation"].set_index("scope")
        obs = (
            "Discovery-selected missing mask: complete full / complete projected / actual missing projected query disagreement: "
            + " / ".join(
                fmt(z.loc[q, "query_disagreement"], 4)
                for q in ["complete_full", "complete_projected", "actual_missing_projected"]
            )
            + "."
        )
        add(
            "missing_representation",
            "Review lost-feature representation on actual missing rows",
            "investigate",
            "descriptive",
            obs,
            "Check common-support sample counts and compare same-row feature removal against incomplete cohorts; "
            "examine acquisition mechanisms before repair.",
            "Actual missing and complete cohorts may differ; feature removal is a geometry stress test, not an "
            "imputation or causal estimate.",
            links(("ambiguity", "missing_projection")),
            primary("ambiguity", "missing_projection"),
        )
    geom = m("representation", "geometry_profile")
    if good("representation", "geometry_profile"):
        add(
            "representation_geometry",
            "Inspect target-blind geometry and neighborhood support",
            "investigate",
            "descriptive",
            f"Encoded dimension {geom['encoded_dimensions']}; TwoNN estimate {fmt(geom['two_nn_dimension'])}; "
            f"median distance CV {fmt(geom['median_distance_cv'])}; outside discovery "
            f"support at k=10 {fmt(geom['outside_support_k10'])}.",
            "Compare local dimension across scales, hubness and mutual graph connectivity against product-marginal controls.",
            "Reference-standardized metric and finite samples determine these estimates. Graph components are not "
            "learned clusters; geometry is not semantic ground truth.",
            links(
                ("representation", "geometry_profile"),
                ("representation", "hubness"),
                ("representation", "graph_connectivity"),
            ),
            primary("representation", "geometry_profile"),
        )
    shift = m("representation", "joint_shift")
    if good("representation", "joint_shift"):
        infer = shift.get("inference_enabled")
        add(
            "representation_shift",
            "Inspect joint-distribution change",
            "investigate",
            "permutation" if infer else "descriptive",
            f"Two fixed kernels, {shift['sample_per_partition']} rows per panel; "
            + (
                f"{shift['rejected']} Holm rejections at alpha={shift['alpha']:g}."
                if infer
                else "descriptive only; no IID p-values."
            ),
            "Inspect both kernel effects and marginal drift; verify split and acquisition changes before causal interpretation.",
            "Only explicitly asserted IID exchangeability enables this separate two-test family. Non-rejection does "
            "not establish equivalence.",
            links(("representation", "joint_shift")),
            primary("representation", "joint_shift"),
        )
    cmp = m("representation", "view_comparison")
    if good("representation", "view_comparison"):
        add(
            "representation_views",
            "Compare alternative representations on matched rows",
            "investigate",
            "descriptive",
            f"{cmp['included_alternatives']} included alternatives, {cmp['unsupported_alternatives']} "
            f"unsupported; {cmp['common_valid_rows']} common geometry-valid rows.",
            "Inspect multiscale neighbor overlap, trustworthiness, continuity and common untied coverage; validate "
            "semantic fitness with an external anchor if available.",
            "Baseline is not ground truth. The common cohort may be selective; lower fidelity is not necessarily "
            "worse semantic quality.",
            links(("representation", "view_comparison")),
            primary("representation", "view_comparison"),
        )
    sens = m("sensitivity", "matched_grid")
    sid, sf = get("sensitivity", "matched_grid")
    if good("sensitivity", "matched_grid"):
        obs = (
            f"{sens['evaluation_eligible']}/{sens['queries_per_partition']} common evaluation "
            f"queries; {sens['settings_per_partition']} prespecified settings. Minimum "
            f"metric overlap {fmt(sens['min_eval_overlap'])}."
        )
        if sens["target_contrast_available"]:
            obs += f" Local contrast gain spans {fmt(sens['min_eval_gain'])} to {fmt(sens['max_eval_gain'])}."
            if sens["direction_change"]:
                obs += " Direction reverses across settings."
        why = {
            "contrast_setting_dependent": "contrast appears under some settings but not others",
            "direction_change": "the sign of the contrast reverses beyond the contrast band",
            "metric_dependent_neighbourhoods": "neighbourhoods depend on the distance metric",
            "no_setting_shows_contrast": "no setting shows local contrast",
            "magnitude_spread": "contrast is present under every setting but its size varies",
        }
        if sens.get("review_reasons"):
            obs += " Review because " + "; ".join(why[k] for k in sens["review_reasons"]) + "."
        if sens.get("review_notes"):
            obs += " Note: " + "; ".join(why[k] for k in sens["review_notes"]) + "."
        add(
            "diagnostic_sensitivity",
            "Inspect metric, scale and reference sensitivity",
            "review_first" if sens["review_flag"] else "investigate",
            "descriptive",
            obs,
            "Compare the full grid; investigate metric weighting, low overlap and panel dependence before using a "
            "finding. Choose geometry using domain constraints, not held-out target gains.",
            "Review thresholds are heuristic; panels share encoding and queries. No calibrated confidence, "
            "sufficiency bound, or best metric selection.",
            links(("sensitivity", "matched_grid")),
            primary("sensitivity", "matched_grid"),
        )
    elif sf is not None:
        add(
            "sensitivity_unavailable",
            "Sensitivity check unavailable",
            "limitation",
            "unavailable",
            sf.summary,
            "Inspect eligible-row coverage, ties, panel sizes and resource limits; do not interpret abstention as stability.",
            "No conclusion about stability is supported.",
            links(("sensitivity", "matched_grid")),
        )
    unassessed = sh.get("threshold_met_unassessed", 0) + rs.get("threshold_met_unassessed", 0)
    if unassessed:
        add(
            "shift_unassessed",
            "Shifts reach the practical threshold without a sampling range",
            "limitation",
            "unavailable",
            f"{unassessed:,} distribution or relationship cue(s) reach the practical threshold but have no assessed "
            f"sampling range ({sh.get('sampling_reason') or 'see the stability findings'}).",
            "Declare the sampling unit (entity or time with a deployment), or raise the work budget, and rerun the "
            "stability module.",
            "Without a sampling range a large effect is neither confirmed nor dismissed; unavailable is not stable.",
            links(("stability", "marginal_shift"), ("stability", "relationship_shift")),
        )
    tref, tf = get("temporal", "forecast_contract")
    if tf is not None and tf.priority in ("warning", "review"):
        add(
            "forecast_contract",
            "Check the forecasting contract before training",
            "investigate",
            "measured",
            tf.summary,
            "Declare when each label becomes available (target_available), confirm the forecast origin and horizon, "
            "and treat serially dependent rows as fewer independent observations.",
            "Serial dependence and calendar support are descriptive; they do not prove a forecast is learnable.",
            [tref],
        )
    sref, sf = get("entity_scope", "synthesis")
    syn = tables.get("entity_scope_synthesis")
    if sf is not None and syn is not None and len(syn):
        cats = dict(zip(syn.regime, syn.evidence_category))
        deployment = meta.get("deployment")
        target_regime = next(
            (k for k in cats if k.startswith("new" if deployment in ("new_entity", "new_entity_future") else "known")),
            next(iter(cats)),
        )
        cat = cats[target_regime]
        add(
            "entity_scope",
            "Choose the model scope across entities",
            "review_first"
            if cat == "localized"
            else "limitation"
            if cat in ("insufficient", "inconclusive")
            else "investigate",
            "unavailable" if cat in ("insufficient", "inconclusive") else "descriptive",
            "; ".join(f"{k}: {v}" for k, v in cats.items())
            + f". The deployment ({deployment}) asks about {target_regime}.",
            {
                "entity_level_only": "Entities differ mainly in level or class prior: compare a global model with and "
                "without an as-of entity level (offset or encoding) before trying local models. ",
                "localized": "Structure is local to entities or cohorts: compare cohort and local models with a "
                "global model with entity context. ",
                "shared_heterogeneous": "Directions agree across entities but strengths vary: a global model with "
                "entity context is the first candidate. ",
            }.get(cat, "")
            + "Compare a global model with entity context, cohort and local models on whole held-out entities (cold "
            "start) or later periods of known entities, matching the deployment.",
            "Categories are statistical hypotheses about scope from neighbour agreement; no model is fitted and none "
            "is guaranteed optimal.",
            links(("entity_scope", "synthesis"), ("entity_scope", "shared_structure"), ("entity_scope", "coverage")),
            primary("entity_scope", "shared_structure"),
        )
    cref, cf = get("interactions", "cold_start")
    regimes = tables.get("cold_start_regimes")
    if cf is not None and regimes is not None and "share_of_later_interactions" in regimes:
        fwd = regimes.dropna(subset=["share_of_later_interactions"])
        new = fwd[~fwd.regime.str.startswith("known user, known item")]
        share = float(new.share_of_later_interactions.sum()) if len(new) else 0.0
        if share >= 0.25:
            top = fwd.sort_values("share_of_later_interactions", ascending=False).iloc[0]
            add(
                "cold_start",
                "Most later interactions involve users or items not seen before",
                "review_first",
                "measured",
                f"{share:.0%} of later interactions involve a new user or item (largest regime: {top.regime}, "
                f"{top.share_of_later_interactions:.0%}).",
                "Decide which cold-start regime the system must serve and evaluate on that split; plan content or "
                "context features for new users or items.",
                "Shares come from one forward split of the observed log; exposure is unknown and a missing interaction "
                "is not a negative.",
                links(("interactions", "cold_start"), ("interactions", "coverage")),
                primary("interactions", "coverage"),
            )

    supporting = {
        "shift_unassessed": ["stability", "relationship_shift"],
        "forecast_contract": ["temporal_checks", "partition_contract"],
        "entity_scope": [
            "entity_scope_synthesis",
            "entity_shared_structure",
            "entity_coverage",
            "entity_relationships",
        ],
        "cold_start": ["cold_start_regimes", "interaction_summary", "interaction_concentration"],
        "diagnostic_sensitivity": ["sensitivity_grid", "sensitivity_positions", "sensitivity_query_scope"],
        "sensitivity_unavailable": ["sensitivity_query_scope", "sensitivity_positions", "sensitivity_grid"],
        "representation_geometry": [
            "representation_scales",
            "representation_rows",
            "representation_hubs",
            "representation_hub_summary",
            "representation_graph",
        ],
        "representation_shift": ["representation_joint_shift"],
        "representation_views": [
            "representation_view_scope",
            "representation_comparison",
            "representation_comparison_rows",
            "representation_view_positions",
        ],
        "ambiguity_evidence": [
            "ambiguity_components",
            "ambiguity_rows",
            "ambiguity_panel_positions",
            "ambiguity_scales",
            "ambiguity_scale_common",
            "ambiguity_contexts",
            "ambiguity_context_cells",
            "ambiguity_context_screen",
            "ambiguity_replication",
            "ambiguity_replication_cells",
            "ambiguity_replication_screen",
            "ambiguity_replication_positions",
        ],
        "missing_representation": ["ambiguity_missing_projection", "ambiguity_missing_mask"],
        "calibrated_family": ["calibration_tests", "calibration_screen_scope"],
        "calibration_abstained": ["calibration_screen_scope"],
        "provenance_block": ["availability"],
        "provenance_unknown": ["availability"],
        "missing_coverage": [
            "feature_profile",
            "co_missingness",
            "missingness_jaccard",
            "missingness_target",
            "geometry_coverage",
        ],
        "coverage": ["geometry_coverage", "split_positions"],
        "duplicate_conflicts": ["feature_profile"],
        "constant_features": ["feature_profile"],
        "population_shift": ["stability", "relationship_shift"],
        "distance_support": ["local_contrasts", "geometry_coverage"],
        "label_review": ["label_review", "label_review_by_profile", "label_review_cues", "label_pair_matrix"],
        "joint_information": ["interaction_selected", "interaction_discovery", "interaction_cells"],
        "unexplained_structure": ["local_contrasts", "contrast_context_profile", "contrast_contexts"],
        "candidate_path": [
            "saturation_path",
            "saturation_frontier",
            "saturation_context",
            "saturation_weight_sensitivity",
            "candidate_availability",
        ],
        "candidate_shortlist": ["candidate_evidence", "candidate_availability"],
        "candidate_provenance": ["candidate_availability"],
        "representation": ["redundant_pairs", "ablation_members", "observed_ablation"],
        "noise_sensitivity": ["noise_stress"],
    }
    for issue in issues:
        issue["supporting_tables"] = [n for n in supporting.get(issue["id"], []) if n in tables]
    # A modular report leads with the requested modules; prerequisite findings stay, labelled as such.
    from .modules import scope_of

    requested = meta.get("modules_requested", "all")
    engine_of = {eid(i): f.engine for i, f in enumerate(rows)}
    for issue in issues:
        issue["scope"] = scope_of([engine_of[x] for x in issue["evidence_ids"] if x in engine_of], requested)
    issues.sort(key=lambda z: (z["scope"] != "selected", PRIORITY[z["priority"]]))  # stable order within class
    # First three distinct useful primary plots, chosen from priority-ordered
    # issues, not plotted simply because an engine exists.
    featured = []
    for x in issues:
        p = x["primary_evidence_id"]
        if p and p not in featured:
            featured.append(p)
        if len(featured) >= 3:
            break
    engines = {}
    for i, f in enumerate(rows):
        item = engines.setdefault(f.engine, {"engine": f.engine, "counts": {}, "evidence_ids": []})
        item["counts"][f.status] = item["counts"].get(f.status, 0) + 1
        item["evidence_ids"].append(eid(i))
    statuses = dict(Counter(f.status for f in rows))
    priorities = dict(Counter(x["priority"] for x in issues))
    if blocked:
        state = "combined_diagnostics_blocked"
    elif any(f.engine == "geometry" and f.code in ("geometry_unavailable", "budget") for f in rows):
        state = "geometry_unavailable"
    elif (
        meta.get("target") is not None
        and "ambiguity" in meta.get("modules_executed", ["ambiguity"])
        and not good("sufficiency", "unresolved_contrasts")
    ):
        state = "target_evidence_unavailable"
    elif any(x["priority"] == "review_first" for x in issues):
        state = "review_priority_findings"
    elif issues:
        state = "review_descriptive_evidence"
    else:
        state = "no_rules_triggered"
    return {
        "rules_version": RULE_VERSION,
        "state": state,
        "issues": issues,
        "issue_counts": priorities,
        "evidence_counts": statuses,
        "engine_scope": list(engines.values()),
        "featured_evidence_ids": featured,
        "target_supplied": meta.get("target") is not None,
        "decision_limits": [
            "No global sufficiency or quality score. Priorities are workflow triage, not calibrated risk.",
            "Cross-partition patterns are descriptive, not statistical significance or independent population "
            "replication. Permutation evidence comes only from the stability bounds (exact only for partitions "
            "CarameLens randomized), the opt-in calibrated family and the held-out nulls of candidate features and "
            "the context finder; all are conditional on the observed rows.",
            "No automatic relabeling, imputation, feature removal or model-performance prediction.",
            "Unavailable/not-applicable diagnostics are not passed checks. No claim of complete audit coverage.",
        ],
    }

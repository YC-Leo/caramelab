"""Diagnostic modules, their prerequisites, and what a run covered.

``audit(..., modules=None)`` runs every module that applies (a comprehensive run). ``modules=[...]`` runs only the
named modules plus their prerequisites; everything else is recorded as skipped. Skipped never means passed.
"""

from __future__ import annotations

MODULES = {
    "integrity": dict(
        requires=(),
        title="Data contract, integrity and provenance",
        engines=("integrity", "split"),
        about="Schema, missing and duplicate entries, identifier-like columns, provenance, deployment contract.",
    ),
    "missingness": dict(
        requires=("integrity",),
        title="Missingness",
        engines=("missingness",),
        about="Missingness patterns, their overlap and their association with the target.",
    ),
    "relevance": dict(
        requires=("integrity",),
        title="Marginal and joint relevance",
        engines=("relevance", "information"),
        about="Reference-only marginal effects, joint information and interaction discovery.",
    ),
    "stability": dict(
        requires=("integrity",),
        title="Distribution and relationship stability",
        engines=("stability",),
        about="Reference-versus-evaluation shifts with a sampling yardstick named by its basis.",
    ),
    "calibration": dict(
        requires=("integrity",),
        title="Calibrated held-out family",
        engines=("calibration",),
        about="Opt-in permutation family under an explicit exchangeability assertion.",
    ),
    "geometry": dict(
        requires=("integrity",),
        title="Feature geometry",
        engines=("geometry", "ablation"),
        about="Reference-standardized geometry, coverage, redundancy and block ablation.",
    ),
    "sensitivity": dict(
        requires=("geometry",),
        title="Geometry sensitivity",
        engines=("sensitivity", "stress"),
        about="Fixed metric, scale and reference-panel sensitivity.",
    ),
    "representation": dict(
        requires=("geometry",),
        title="Representation (target-blind)",
        engines=("representation",),
        about="Distributional, structural and view comparisons without a target.",
    ),
    "ambiguity": dict(
        requires=("geometry",),
        title="Ambiguity and unexplained structure",
        engines=("sufficiency", "contrast_structure", "ambiguity"),
        about="Where similar observed features carry conflicting targets, and how that is structured.",
    ),
    "label_integrity": dict(
        requires=("geometry",),
        title="Label integrity",
        engines=("label_integrity",),
        about="Labels that disagree with their neighbourhood, as review candidates only.",
    ),
    "candidates": dict(
        requires=("geometry",),
        title="Candidate features",
        engines=("candidate_information", "candidates", "saturation"),
        about="Incremental contrast from candidate feature groups under reference/discovery/evaluation gates.",
    ),
    "entity_scope": dict(
        requires=("geometry",),
        title="Entity learning scope",
        engines=("entity_scope",),
        about="Whether statistical structure is shared across entities or local to entities or cohorts.",
    ),
    "temporal": dict(
        requires=("integrity",),
        title="Temporal contract",
        engines=("temporal",),
        about="Label horizon, calendar support, serial dependence and entity history for forecasting.",
    ),
    "interactions": dict(
        requires=("integrity",),
        title="User-item interactions",
        engines=("interactions",),
        about="Coverage, sparsity, popularity and cold-start regimes for crossed user/item keys.",
    ),
}


def plan(modules):
    """Return (requested, executed) as ordered tuples; executed adds prerequisites."""
    if modules is None:
        return None, tuple(MODULES)
    if isinstance(modules, str):
        modules = [modules]
    requested = tuple(dict.fromkeys(modules))
    unknown = [m for m in requested if m not in MODULES]
    if unknown or not requested:
        raise ValueError(f"unknown or empty modules {unknown}; choose from {', '.join(MODULES)}")
    out = []

    def visit(m):
        for p in MODULES[m]["requires"]:
            visit(p)
        if m not in out:
            out.append(m)

    for m in requested:
        visit(m)
    order = list(MODULES)
    return requested, tuple(sorted(out, key=order.index))


def scope_of(engines, requested):
    """'selected' when any engine belongs to a requested module (or the run was comprehensive), else 'prerequisite'."""
    if requested is None or requested == "all":
        return "selected"
    mods = {m for m, spec in MODULES.items() for e in engines if e in spec["engines"]}
    return "selected" if mods & set(requested) else "prerequisite"


def coverage(requested, executed, applicable, supported=None):
    """Rows describing each module in this run.

    requested, prerequisite (run because a requested module needs it), skipped (not requested), not applicable
    (ran, nothing to assess for these inputs) or not supported for this task (the task adapter has no such
    diagnostic). Skipped and unsupported are different: skipped was a choice, unsupported is a capability limit.
    """
    rows = []
    for name, spec in MODULES.items():
        if supported is not None and name not in supported:
            how = "not supported for this task"
        elif name in executed and name in applicable:
            how = "requested" if requested is None or name in requested else "prerequisite"
        elif name in executed:
            how = "not applicable"
        else:
            how = "skipped (not requested)"
        rows.append({"module": name, "title": spec["title"], "status": how, "about": spec["about"]})
    return rows

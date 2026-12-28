"""Task adapters: which diagnostics a task supports, and which it must abstain from.

One formula does not fit every task. Each adapter names the engine task the statistics run under, the roles it
needs, the modules it supports, and what it explicitly does not assess.
"""

from __future__ import annotations

from dataclasses import dataclass, field

GENERIC = ("integrity", "missingness", "stability")
ROW_MODULES = (
    "integrity",
    "missingness",
    "relevance",
    "stability",
    "calibration",
    "geometry",
    "sensitivity",
    "representation",
    "ambiguity",
    "label_integrity",
    "candidates",
    "entity_scope",
    "temporal",
)


@dataclass(frozen=True)
class Adapter:
    name: str
    engine: str | None  # regression, classification, unsupervised, or None for interaction data
    needs_target: bool
    modules: tuple
    needs: tuple = ()
    not_assessed: tuple = field(default_factory=tuple)
    note: str = ""
    # validated: the modules' verdicts were checked against planted structure and negative controls;
    # coverage-only: descriptive coverage statistics, no task-specific verdict;
    # capability gate: the task name is accepted, but only generic feature checks run.
    support: str = "validated"
    evidence: str = ""


_VALIDATED = (
    "Planted-structure fixtures with negative controls for every module; public tabular, image and "
    "activity-recognition datasets."
)

ADAPTERS = {
    "regression": Adapter("regression", "regression", True, ROW_MODULES, evidence=_VALIDATED),
    "classification": Adapter("classification", "classification", True, ROW_MODULES, evidence=_VALIDATED),
    "unsupervised": Adapter(
        "unsupervised",
        "unsupervised",
        False,
        ROW_MODULES,
        not_assessed=("predictive sufficiency", "true cluster labels"),
        note="Distributions, geometry, support and representation sensitivity only; nothing about prediction.",
        evidence="Target-blind fixtures (duplicates, scale, redundancy, view changes) with negative controls.",
    ),
    "forecasting": Adapter(
        "forecasting",
        "regression",
        True,
        ROW_MODULES,
        needs=("time",),
        not_assessed=("forecast accuracy", "optimal horizon or model"),
        note="Regression statistics on forward partitions, plus label horizon, calendar support and serial "
        "dependence checks.",
        evidence="As-of time contract tests (delayed and unknown label availability, origin versus time); the "
        "regression evidence applies on forward partitions.",
    ),
    "recommendation": Adapter(
        "recommendation",
        None,
        False,
        ("integrity", "missingness", "interactions"),
        needs=("user", "item"),
        not_assessed=("ranking quality", "exposure-adjusted preference", "geometry and target-contrast diagnostics"),
        note="Observed feedback only: a missing interaction is not a negative, and exposure is unknown.",
        support="coverage-only",
        evidence="Distinct-pair density, repeat and cold-start regime counts checked on constructed logs.",
    ),
    "ranking": Adapter(
        "ranking",
        None,
        False,
        ("integrity", "missingness", "interactions"),
        needs=("user", "item"),
        not_assessed=(
            "ranking quality",
            "pairwise order consistency",
            "query/item relevance (no query role or relevance-grade semantics)",
            "geometry and target-contrast diagnostics",
        ),
        note="Same user/item coverage statistics as recommendation: the user key stands in for the query. "
        "Query groups with graded relevance are not implemented.",
        support="coverage-only",
        evidence="Same coverage checks as recommendation; nothing ranking-specific is validated.",
    ),
}
for _task, _why in {
    "multilabel": "label sets",
    "ordinal": "ordered label distances",
    "survival": "censoring",
    "retrieval": "query groups and relevance judgements",
    "anomaly": "rarity and unlabeled contamination",
}.items():
    ADAPTERS[_task] = Adapter(
        _task,
        "unsupervised",
        False,
        GENERIC,
        not_assessed=(f"task-specific verdicts (needs validated handling of {_why})",),
        note=f"Capability gate: generic feature checks only; no {_task} verdict is given. The target column, if "
        "supplied, is kept out of the feature set.",
        support="capability gate",
        evidence="Generic integrity, missingness and stability checks only.",
    )


def resolve(task, target):
    """Return the adapter for a task name; None and a missing target mean unsupervised."""
    if task is None:
        task = "unsupervised" if target is None else None
    if task not in ADAPTERS:
        raise ValueError(f"explicit task required; choose from {', '.join(ADAPTERS)}")
    return ADAPTERS[task]


def capabilities():
    """The capability matrix as a DataFrame, without running an audit.

    ``support`` is validated (verdicts checked against planted structure and negative controls), coverage-only
    (descriptive coverage statistics, no task-specific verdict) or capability gate (generic checks only).
    """
    import pandas as pd

    return pd.DataFrame(capability_rows())


def capability_rows():
    """The capability matrix shipped with every report and in the documentation."""
    return [
        {
            "task": a.name,
            "support": a.support,
            "engine": a.engine or "interactions",
            "needs_target": a.needs_target,
            "required_roles": ", ".join(a.needs) or "none",
            "modules": ", ".join(a.modules),
            "not_assessed": "; ".join(a.not_assessed) or "none",
            "note": a.note,
            "evidence": a.evidence,
        }
        for a in ADAPTERS.values()
    ]

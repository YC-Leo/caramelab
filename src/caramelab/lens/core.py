"""Audit orchestration. No predictive models; descriptive evidence only."""

from __future__ import annotations
from dataclasses import asdict, replace
import time
import numpy as np
import pandas as pd
from .. import __version__ as HOST_VERSION
from ._version import __version__, SCHEMA_VERSION
from .assessment import RULE_VERSION
from .report import Report
from .config import Budget, Split, Calibration, Ambiguity, Representation, Sensitivity, Stability, EntityScope
from .entity_scope import audit_entity_scope
from .adapters import resolve as resolve_task, capability_rows
from .temporal import audit_temporal
from .interactions import audit_interactions
from .deployment import resolve as resolve_deployment, contract as partition_contract
from .inference import Sampling, inference_design, sampling_context
from .modules import MODULES, plan as plan_modules, coverage as module_coverage
from .sensitivity import audit_sensitivity
from .representation import audit_representation
from .ambiguity import audit_ambiguity
from .calibration import audit_calibration
from .schema import (
    numeric,
    finite,
    missing,
    cat,
    mapping,
    names,
    validate_scalar,
    datetime_values,
    validate_availability,
)
from .statistics import class_profile_contrast, loss, pooled_margin
from .geometry import encode, nearest_independent, audit_geometry
from .integrity import audit_integrity
from .missingness import audit_missingness
from .information import audit_information
from .contrast_structure import audit_contrast_structure
from .relevance import audit_relevance
from .candidates import audit_candidates
from .saturation import audit_saturation
from .stress import audit_noise_stress
from .ablation import audit_ablation
from .splitting import choose_split

# What the p-value columns mean: randomization inference conditional on the observed rows and the declared sampling
# basis (which assignments were possible), Monte Carlo over a finite number of permutations. Nothing here is a
# population-level test, and descriptive effects carry no p-value.
INFERENCE_BASE = (
    "descriptive effects; conditional randomization (permutation) p-values only where a column says so: stability "
    "shift bounds (family_adjusted_p, missing_gap_adjusted_p: single-step maxT, Monte Carlo), candidate and context "
    "held-out nulls drawn on the declared sampling unit (inference_design; withheld for crossed or scarce units, "
    "decisions follow the plus-one p-value); no population-level inference"
)


# Defaults are frozen dataclasses, so one shared instance is safe; None disables an engine.
_AMBIGUITY, _REPRESENTATION, _SENSITIVITY, _STABILITY = Ambiguity(), Representation(), Sensitivity(), Stability()
_ENTITY_SCOPE = EntityScope()


def audit(
    frame,
    *,
    target=None,
    task=None,
    roles=None,
    split=None,
    candidate_features=None,
    candidate_groups=None,
    availability=None,
    candidate_availability=None,
    candidate_origin=None,
    require_availability=False,
    stress_noise=False,
    calibration=None,
    ambiguity=_AMBIGUITY,
    representation=_REPRESENTATION,
    representations=None,
    sensitivity=_SENSITIVITY,
    stability=_STABILITY,
    entity_scope=_ENTITY_SCOPE,
    deployment=None,
    modules=None,
    budget=None,
    title="CarameLens statistical audit",
):
    """Run a descriptive, statistics-only audit and return a versioned Report.

    Availability is optional; unknown provenance is explicitly reported. With
    require_availability=True, combined diagnostics abstain on unknown observed
    provenance and candidate groups abstain on unknown candidate provenance.
    """
    start = time.perf_counter()
    requested, executed = plan_modules(modules)
    supported = None
    applicable = {"integrity", "missingness", "relevance", "stability", "geometry", "sensitivity"}

    def on(name):
        return name in executed

    def done():
        cov = module_coverage(requested, executed, applicable, supported)
        # A module that ran but produced only unsupported or inconclusive evidence was not assessed; say so.
        statuses = {}
        for f in r.findings:
            for m, spec in MODULES.items():
                if f.engine in spec["engines"]:
                    statuses.setdefault(m, set()).add(f.status)
        for c in cov:
            st = statuses.get(c["module"])
            if c["status"] in ("requested", "prerequisite") and st and st <= {"unsupported", "inconclusive"}:
                c["status"] += "; not assessed (see findings)"
        r.table("module_coverage", pd.DataFrame(cov))
        r.metadata["modules_requested"] = list(requested) if requested is not None else "all"
        r.metadata["modules_executed"] = [
            c["module"] for c in cov if c["status"].split(";")[0] in ("requested", "prerequisite")
        ]
        r.metadata["modules_skipped"] = [c["module"] for c in cov if c["status"].startswith("skipped")]
        r.metadata["report_mode"] = "comprehensive" if requested is None else "modular"
        return r.finish(start)

    budget = Budget() if budget is None else budget
    split = Split() if split is None else split
    if not isinstance(budget, Budget) or not isinstance(split, Split):
        raise ValueError("budget and split must be Budget and Split instances")
    if (
        not isinstance(frame, pd.DataFrame)
        or not frame.columns.is_unique
        or (not all((isinstance(c, str) and c for c in frame.columns)))
        or (len(frame) < 3)
    ):
        raise ValueError("DataFrame, unique nonempty string columns and at least 3 rows required")
    if not isinstance(require_availability, bool):
        raise ValueError("require_availability must be boolean")
    if not isinstance(stress_noise, bool):
        raise ValueError("stress_noise must be boolean")
    if ambiguity is not None and not isinstance(ambiguity, Ambiguity):
        raise ValueError("ambiguity must be Ambiguity or None")
    if calibration is not None and not isinstance(calibration, Calibration):
        raise ValueError("calibration must be Calibration or None")
    if representation is not None and not isinstance(representation, Representation):
        raise ValueError("representation must be Representation or None")
    if sensitivity is not None and not isinstance(sensitivity, Sensitivity):
        raise ValueError("sensitivity must be Sensitivity or None")
    if not isinstance(title, str):
        raise ValueError("title must be text")
    df = frame.copy(deep=False)
    roles = mapping(roles, "roles")
    availability = mapping(availability, "availability")
    candidate_availability = mapping(candidate_availability, "candidate_availability")
    if target is not None and (not isinstance(target, str) or target not in df):
        raise ValueError("unknown target")
    adapter = resolve_task(task, target)
    held_target = None  # a target the adapter keeps out of features but does not analyse as a target
    if adapter.engine is None or (adapter.engine == "unsupervised" and adapter.name != "unsupervised"):
        held_target, target = target, None
    task = adapter.engine or "unsupervised"
    if adapter.needs_target and target is None:
        raise ValueError(f"task '{adapter.name}' requires a target")
    if (target is None) != (task == "unsupervised"):
        raise ValueError("explicit task required when target supplied")
    if adapter.name == "forecasting" and not (roles.get("time") or roles.get("origin")):
        raise ValueError("forecasting requires a time or origin role")
    if adapter.engine is None and not (roles.get("user") and roles.get("item")):
        raise ValueError(f"task '{adapter.name}' requires user and item roles")
    supported = set(adapter.modules)
    executed = tuple(m for m in executed if m in supported)
    variants = mapping(representations, "representations")
    if variants and (target is not None or representation is None or require_availability):
        raise ValueError(
            "alternate views require an enabled unsupervised audit without strict provenance; alternate views have "
            "no provenance contract"
        )
    if variants:
        if len(variants) > representation.max_variants or not df.index.is_unique:
            raise ValueError("too many views or nonunique baseline index")
        for name, view in variants.items():
            if not isinstance(name, str) or not name or name == "baseline":
                raise ValueError("view name must be nonempty text and not baseline")
            if (
                not isinstance(view, pd.DataFrame)
                or not view.index.equals(df.index)
                or not view.columns.is_unique
                or not len(view.columns)
                or not all(isinstance(c, str) and c for c in view)
            ):
                raise ValueError(
                    "view must be a feature-only DataFrame with identical unique row index and unique nonempty string columns"
                )
            for c in view:
                validate_scalar(view[c], c)
    if task == "regression" and (not numeric(df[target])):
        raise ValueError("numeric regression target required")
    if not isinstance(entity_scope, EntityScope):
        raise ValueError("entity_scope must be an EntityScope instance")
    if not isinstance(stability, Stability):
        raise ValueError("stability must be a Stability instance")
    if not set(roles) <= {"time", "entity", "metadata", "origin", "target_available", "user", "item", "source"}:
        raise ValueError("unknown role")
    time_col = roles.get("time")
    entity = roles.get("entity")
    origin = roles.get("origin", time_col)
    meta = names(roles.get("metadata", []), "metadata")
    label_time = roles.get("target_available")
    user, item = roles.get("user"), roles.get("item")
    source = roles.get("source")
    rolecols = [
        c for c in [time_col, entity, origin, label_time, user, item, source, held_target, *meta] if c is not None
    ]
    if any((not isinstance(c, str) or c not in df for c in rolecols)) or target in rolecols:
        raise ValueError("invalid role column")
    if time_col == entity and time_col is not None:
        raise ValueError("time and entity must be different")
    origin_values = datetime_values(df[origin], origin) if origin else None
    prov = []
    for spec in availability.values():
        if not isinstance(spec, dict):
            raise ValueError("availability declarations must be mappings")
        if "available_at" in spec:
            prov.append(spec["available_at"])
    if any((not isinstance(c, str) or c not in df or c == target for c in prov)):
        raise ValueError("invalid availability timestamp column")
    cols = [c for c in df if c not in set(rolecols + prov + [target])]
    if not cols and adapter.engine is not None:
        raise ValueError("no feature columns")
    availability = validate_availability(availability, cols, set(prov), df, origin, "availability")
    for name in cols:
        validate_scalar(df[name], name)
    if target is not None:
        validate_scalar(df[target], target, label=True)
    if task == "classification" and df[target].nunique() > budget.max_classes:
        raise ValueError("classification label count exceeds max_classes; check task or explicitly raise budget")
    if candidate_features is not None:
        if task == "unsupervised":
            raise ValueError("candidate restoration requires target")
        if (
            not isinstance(candidate_features, pd.DataFrame)
            or not candidate_features.index.equals(df.index)
            or (not df.index.is_unique)
            or (not candidate_features.columns.is_unique)
            or (not all((isinstance(n, str) and n for n in candidate_features)))
            or set(candidate_features) & set(df)
        ):
            raise ValueError("candidate frame must have identical unique index and disjoint string columns")
        cprov = []
        for spec in candidate_availability.values():
            if not isinstance(spec, dict):
                raise ValueError("candidate availability declarations must be mappings")
            if "available_at" in spec:
                cprov.append(spec["available_at"])
        if any((not isinstance(n, str) or n not in candidate_features for n in cprov)):
            raise ValueError("invalid candidate available_at column")
        ccols = [n for n in candidate_features if n not in cprov]
        candidate_availability = validate_availability(
            candidate_availability, ccols, set(cprov), candidate_features, origin, "candidate_availability"
        )
        cg = mapping(candidate_groups, "candidate_groups") if candidate_groups is not None else {n: [n] for n in ccols}
        if not cg or len(cg) > budget.max_candidate_groups:
            raise ValueError("empty or excessive candidate groups")
        cg = {k: names(v, "candidate group") for k, v in cg.items()}
        if any((not isinstance(k, str) or not k or (not v) or any((n not in ccols for n in v)) for k, v in cg.items())):
            raise ValueError("invalid candidate groups")
        for n in ccols:
            validate_scalar(candidate_features[n], n)
        if candidate_origin is not None:
            from .candidates import ORIGINS

            if not isinstance(candidate_origin, dict) or any(
                k not in cg or v not in ORIGINS for k, v in candidate_origin.items()
            ):
                raise ValueError(f"candidate_origin maps candidate group names to one of {', '.join(ORIGINS)}")
    elif candidate_groups is not None or candidate_availability or candidate_origin:
        raise ValueError("candidate groups/provenance/origin require candidate_features")
    split_used, order, split_entity, deployment_name, declared = resolve_deployment(
        deployment, split, time_col, origin, entity
    )
    if order and not time_col and deployment_name == "future":
        time_col = order  # forward partitions ordered by the decision origin
    descriptive = deployment_name == "descriptive"
    decision = None if descriptive else order  # decision time: origin role when declared, else time role
    source_codes = None
    if source:
        codes = pd.factorize(df[source], use_na_sentinel=True)[0]
        source_codes = np.where(codes < 0, -1, codes)
    # A declared source group (copies, augmentations, repeated measurements of one record) is one unit: with no
    # entity, time or explicit partitions, whole source groups are assigned to partitions at random.
    source_split = (
        source_codes is not None
        and not descriptive
        and split_used.reference is None
        and split_used.mode in ("iid", "auto")
        and not entity
        and not order
    )
    if source_split:
        skey = source_codes.copy()
        skey[skey < 0] = skey.max(initial=-1) + 1 + np.arange(int((skey < 0).sum()))
        groups, _ = choose_split(pd.DataFrame({"__source__": skey}), Split("group"), None, "__source__", budget)
        mode = "source_group"
    else:
        groups, mode = choose_split(
            df, split_used, None if descriptive else order, None if descriptive else split_entity, budget
        )
    r = Report(
        title,
        {
            "task": task,
            "target": target,
            "rows": len(df),
            "features": len(cols),
            "split_mode": mode,
            "split_rows": list(map(len, groups)),
            "unassigned_rows": len(df) - sum(map(len, groups)),
            "budget": asdict(budget),
            "predictors_trained": 0,
            "prediction_origin": origin,
            "split_embargo": split.embargo,
            "require_availability": require_availability,
            "inference": INFERENCE_BASE
            + ("; explicit held-out calibration permutation family" if calibration is not None else ""),
            "calibration": asdict(calibration) if calibration is not None else None,
            "ambiguity": asdict(ambiguity) if ambiguity is not None else None,
        },
    )
    if ambiguity is not None and ambiguity.bootstrap_reps:
        r.metadata["inference"] += "; optional conditional query-bootstrap interval"
    r.metadata["product"] = "CarameLens"
    r.metadata["package_version"] = __version__
    r.metadata["lens_version"] = __version__
    r.metadata["host_package"] = "caramelab " + HOST_VERSION
    r.metadata["schema_version"] = SCHEMA_VERSION
    r.metadata["rules_version"] = RULE_VERSION
    r.metadata["sensitivity"] = asdict(sensitivity) if sensitivity is not None else None
    r.metadata["representation"] = asdict(representation) if target is None and representation is not None else None
    if target is None and representation is not None and representation.permutations:
        r.metadata["inference"] = (
            "descriptive diagnostics plus optional separate IID joint-shift permutation family, subject to eligibility"
        )
    groups, contract_table, contract = partition_contract(
        df,
        cols,
        groups,
        mode,
        None if descriptive else order,
        entity,
        label_time,
        deployment_name,
        declared,
        budget.max_bytes,
        source,
    )
    r.metadata["split_rows"] = list(map(len, groups))
    r.metadata["unassigned_rows"] = len(df) - sum(map(len, groups))
    r.metadata["deployment"] = contract["deployment"]
    r.table("partition_contract", contract_table)
    caveat = ("Deployment not declared; " if not declared else "") + (
        "descriptive only: partitions ignore roles and support no deployment claim. " if descriptive else ""
    )
    r.add(
        "split",
        "deployment_contract",
        "measured",
        "warning" if descriptive or contract["chronology_verified"] is False else "review" if not declared else "info",
        f"Partitions imitate the '{contract['deployment']}' deployment ({mode} split).",
        contract,
        "partition_contract",
        None,
        caveat + "A split answers one deployment question; it does not cover other regimes (for example, a forward "
        "split of known entities says nothing about new entities). Unknown feature or label availability is not "
        "verified safe.",
    )
    if source_split:
        sampling = Sampling("source_randomized", skey)
    else:
        sampling = sampling_context(df, split_used, mode, entity, None if descriptive else order, stability.time_blocks)
    design = inference_design(
        df,
        entity,
        source_codes,
        None if descriptive else decision,
        descriptive,
        rows=np.concatenate(groups),
        serial=bool(time_col or origin),
    )
    r.metadata["inference_design"] = {
        "unit": design.unit,
        "nested_unit": design.inner,
        "withheld": design.withheld,
        "description": design.note,
        "input_note": design.input_note,
    }
    if descriptive and (entity or source or time_col or origin):
        # CarameLens's own random row assignment keeps the stability permutations exact, but rows the roles declare
        # dependent cannot be resampled one by one for a standard error.
        sampling = replace(sampling, dependence="descriptive deployment with declared dependence roles")
    else:
        assigned = np.concatenate(groups)
        unknown = [
            name
            for name, values in (("entity", df[entity] if entity else None), ("source", df[source] if source else None))
            if values is not None and values.iloc[assigned].isna().any()
        ]
        if unknown:
            # A missing ID is not an independent unit: no unit bootstrap may treat those rows as singletons.
            sampling = replace(sampling, dependence=f"assigned rows with no {' or '.join(unknown)} ID")
    r.metadata["sampling_basis"] = sampling.basis
    r.metadata["stability"] = asdict(stability)
    a, b, c = groups
    r.table(
        "split_positions",
        pd.DataFrame(
            [(name, int(i)) for name, arr in zip(["reference", "discovery", "evaluation"], groups) for i in arr],
            columns=["split", "row_position"],
        ),
    )
    r.metadata["task_adapter"] = adapter.name
    r.table("capability_matrix", pd.DataFrame(capability_rows()))
    if adapter.engine is None:
        applicable.add("interactions")
        audit_interactions(r, df, user, item, held_target, time_col or origin, budget)
        if not cols:
            applicable.intersection_update({"integrity", "interactions"})
            return done()
    if adapter.name == "forecasting":
        applicable.add("temporal")
        if on("temporal"):
            audit_temporal(r, df, target, time_col or order, origin, label_time, entity, groups)
    unsafe, unknown, cav = audit_integrity(
        r,
        df,
        cols,
        target,
        time_col,
        entity,
        availability,
        origin_values,
        require_availability,
        candidate_features,
        ccols if candidate_features is not None else [],
        candidate_availability,
    )
    if on("missingness"):
        audit_missingness(r, df, cols, target, task, a, c)
    if on("relevance") or on("stability"):
        audit_relevance(
            r,
            df,
            cols,
            target,
            task,
            a,
            c,
            sampling,
            stability,
            budget,
            shift=on("stability"),
            relevance=on("relevance"),
        )
    # Which modules apply follows from the task and roles, not from whether the budget lets them run: a module the
    # budget or blocked provenance stops is reported as requested but not assessed, never as not applicable.
    if calibration is not None:
        applicable.add("calibration")
    if target is None:
        applicable.add("representation")
    else:
        applicable.add("ambiguity")
        if task == "classification":
            applicable.add("label_integrity")
        if candidate_features is not None:
            applicable.add("candidates")
    if entity:
        applicable.add("entity_scope")
    if unsafe or (require_availability and unknown):
        for engine in ["geometry", "sufficiency", "label_integrity", "candidate_information", "information"]:
            r.add(
                engine,
                "unsafe_availability",
                "unsupported",
                "warning",
                "Unsafe or required-but-unknown feature provenance: combined geometry and target-pair diagnostics "
                "withheld. Resolve or explicitly remove offending input before re-audit.",
            )
        if sensitivity is not None:
            r.add(
                "sensitivity",
                "matched_grid",
                "unsupported",
                "info",
                "Sensitivity withheld: base geometry unavailable or blocked.",
            )
        if target is None and representation is not None:
            r.add(
                "representation",
                "audit_unavailable",
                "unsupported",
                "info",
                "Target-blind representation diagnostic withheld: base geometry unavailable or blocked.",
            )
        if calibration is not None:
            r.add(
                "calibration",
                "heldout_family",
                "unsupported",
                "info",
                "Calibration withheld because combined provenance is blocked.",
            )
        if target:
            r.add(
                "ambiguity",
                "two_panel",
                "unsupported",
                "info",
                "Ambiguity withheld because combined provenance is blocked.",
            )
            if task == "classification":
                r.add(
                    "label_integrity", "provenance", "unsupported", "info", "Label review withheld: provenance blocked."
                )
        if entity:
            r.add("entity_scope", "provenance", "unsupported", "info", "Entity scope withheld: provenance blocked.")
        return done()
    if len(cols) > budget.max_features:
        why = (
            f"Not assessed: {len(cols):,} features exceed Budget.max_features ({budget.max_features:,}). Integrity, "
            "missingness, relevance and stability tables are complete; raise Budget(max_features=...) or select "
            "features to assess geometry and target structure."
        )
        for engine in ["geometry", "sufficiency", "label_integrity", "candidate_information", "information"]:
            r.add(engine, "budget", "unsupported", "review", why)
        if sensitivity is not None:
            r.add(
                "sensitivity",
                "matched_grid",
                "unsupported",
                "info",
                "Sensitivity withheld: base geometry unavailable or blocked.",
            )
        if target is None and representation is not None:
            r.add(
                "representation",
                "audit_unavailable",
                "unsupported",
                "info",
                "Target-blind representation diagnostic withheld: base geometry unavailable or blocked.",
            )
        if calibration is not None:
            r.add(
                "calibration",
                "heldout_family",
                "unsupported",
                "info",
                "Feature budget exceeded; no partial calibrated family.",
            )
        if target:
            r.add("ambiguity", "two_panel", "unsupported", "info", why)
        if entity:
            r.add("entity_scope", "budget", "unsupported", "review", why)
        return done()
    if on("relevance"):
        audit_information(r, df, cols, target, task, a, b, c, budget)
    if on("calibration"):
        audit_calibration(
            r, df, cols, target, task, groups, mode, time_col or origin, entity, budget, calibration, source
        )
    if not on("geometry"):
        return done()
    X, valid, spec, err = encode(df, cols, a, budget)
    r.encoding = spec
    if err:
        for engine in ["geometry", "sufficiency", "label_integrity", "candidate_information"]:
            r.add(engine, "geometry_unavailable", "unsupported", "info", err)
        if sensitivity is not None:
            r.add(
                "sensitivity",
                "matched_grid",
                "unsupported",
                "info",
                "Sensitivity withheld: base geometry unavailable or blocked.",
            )
        if target is None and representation is not None:
            r.add(
                "representation",
                "audit_unavailable",
                "unsupported",
                "info",
                "Target-blind representation diagnostic withheld: base geometry unavailable or blocked.",
            )
        if ambiguity is not None and target:
            r.add("ambiguity", "two_panel", "unsupported", "info", err)
        return done()
    rng = np.random.default_rng(budget.seed)

    def sample(ii, cap):
        return np.sort(rng.choice(ii, cap, replace=False)) if len(ii) > cap else ii

    gr = [sample(i[valid[i]], cap) for i, cap in zip(groups, [budget.reference, budget.discovery, budget.evaluation])]
    r.metadata["geometry_complete_rows"] = [int(valid[i].sum()) for i in groups]
    r.metadata["geometry_sample_rows"] = list(map(len, gr))
    coverage = pd.DataFrame(
        {
            "partition": ["reference", "discovery", "evaluation"],
            "input_rows": [len(i) for i in groups],
            "eligible_rows": r.metadata["geometry_complete_rows"],
            "sampled_rows": list(map(len, gr)),
        }
    )
    coverage["eligible_fraction"] = coverage.eligible_rows / coverage.input_rows
    r.table("geometry_coverage", coverage)
    low = bool(coverage.eligible_fraction.lt(0.8).any())
    r.add(
        "geometry",
        "eligible_coverage",
        "measured",
        "warning" if low else "info",
        "Complete reference-supported geometry coverage by partition.",
        {"minimum_eligible_fraction": float(coverage.eligible_fraction.min()), "review_threshold": 0.8},
        "geometry_coverage",
        "coverage_bar",
        "Coverage includes missingness and reference-unsupported values. Low coverage can make downstream contrasts "
        "unrepresentative; 80% is a review heuristic, not a statistical validity threshold.",
    )

    r.metadata["encoded_dimensions"] = X.shape[1]
    audit_geometry(r, df, X, gr, spec, budget, sample)
    audit_ablation(r, X, gr, spec, df, target, task, budget)
    if on("sensitivity"):
        audit_sensitivity(r, X, gr, df, target, task, sensitivity, budget)
    if stress_noise and on("sensitivity"):
        audit_noise_stress(r, X, gr, df, target, task, budget)
    if entity and on("entity_scope"):
        audit_entity_scope(
            r,
            df,
            cols,
            X,
            valid,
            groups,
            target,
            task,
            entity,
            decision,
            label_time,
            deployment_name,
            entity_scope,
            budget,
            source_codes,
            serial=bool(time_col or origin),
            entity_caveat=(
                "entity intervals resample whole entities as independent units, but "
                + design.withheld.split(":")[0].replace("descriptive deployment", "the deployment is descriptive")
                + "; treat them as approximate"
                if design.withheld and not descriptive
                else None
            ),
        )
    if not target:
        if on("representation"):
            audit_representation(
                r,
                df,
                X,
                valid,
                spec,
                groups,
                gr,
                variants,
                representation,
                budget,
                mode,
                time_col or origin,
                entity or source,
            )
        for engine in ["sufficiency", "label_integrity", "candidate_information"]:
            r.add(engine, "no_target", "not_applicable", "info", "Target not supplied.")
        return done()
    if not (on("ambiguity") or on("label_integrity") or on("candidates")):
        return done()
    ym = missing(df[target])
    y = finite(df[target]) if task == "regression" else cat(df[target]).to_numpy()
    gr = [i[~ym[i]] for i in gr]
    ref, dis, ev = gr
    scale = float(np.std(y[ref])) if task == "regression" and len(ref) else 1.0
    r.metadata["target_complete_sample_rows"] = list(map(len, gr))
    if (
        min(map(len, gr)) < 30
        or (task == "regression" and (not np.isfinite(scale) or scale <= 1e-10))
        or (task == "classification" and len(np.unique(y[ref])) < 2)
    ):
        for engine in ["sufficiency", "label_integrity", "candidate_information"]:
            r.add(
                engine,
                "insufficient_support",
                "inconclusive",
                "info",
                "Insufficient complete labeled rows or collapsed reference target.",
            )
        if ambiguity is not None:
            r.add(
                "ambiguity",
                "two_panel",
                "inconclusive",
                "info",
                "Insufficient complete labeled reference, discovery or evaluation support.",
            )
        return done()
    k = min(50, len(ref))
    batch = max(1, min(budget.batch, budget.max_bytes // max(24 * len(ref), 1)))
    # Exact duplicates of a query and rows of its declared source group are not independent evidence: they are
    # excluded from the reference pool before matching, and a query left without k + 1 eligible rows abstains.
    jd, dd, xd = nearest_independent(X, ref, dis, min(k + 1, len(ref)), batch, source_codes)
    je, de, xe = nearest_independent(X, ref, ev, min(k + 1, len(ref)), batch, source_codes)
    md, me = np.isfinite(dd).all(1), np.isfinite(de).all(1)

    def distinct_sources(j, m):
        """Distinct source groups among each matched query's k neighbours (a row without a source is its own)."""
        if source_codes is None or not m.any():
            return None
        jj = j[m][:, :k]
        codes = source_codes[jj].astype(np.int64)
        codes = np.where(codes < 0, -1 - jj, codes)  # unique negative code per source-less row
        codes.sort(axis=1)
        return 1 + (np.diff(codes, axis=1) != 0).sum(1)

    rows_ni = []
    for name, j, m, x in (("discovery", jd, md, xd), ("evaluation", je, me, xe)):
        row = {
            "panel": name,
            "queries": len(m),
            "queries_with_excluded_rows": int((x > 0).sum()),
            "excluded_pool_rows": int(x.sum()),
            "unmatched_queries": int((~m).sum()),
            "matched_queries": int(m.sum()),
            "neighbours_per_query": k,
        }
        ds = distinct_sources(j, m)
        if ds is not None:
            row.update(
                median_distinct_sources=float(np.median(ds)),
                min_distinct_sources=int(ds.min()),
                queries_below_half_k_sources=int((ds < k / 2).sum()),
            )
        rows_ni.append(row)
    r.table("neighbour_independence", pd.DataFrame(rows_ni))
    dis, jd, dd, ev, je, de = dis[md], jd[md], dd[md], ev[me], je[me], de[me]
    if min(len(dis), len(ev)) < 30:
        for engine in ["sufficiency", "label_integrity", "candidate_information"]:
            r.add(
                engine,
                "insufficient_support",
                "inconclusive",
                "info",
                "Too few queries keep enough independent reference neighbours after excluding exact duplicates and "
                "same-source rows.",
                None,
                "neighbour_independence",
            )
        return done()
    ties = np.isclose(de[:, 4], de[:, 5], rtol=1e-09, atol=1e-12)
    discovery_ties = np.isclose(dd[:, 4], dd[:, 5], rtol=1e-09, atol=1e-12)
    label_ties = (
        np.isclose(de[:, k - 1], de[:, k], rtol=1e-09, atol=1e-12) if de.shape[1] > k else np.zeros(len(ev), bool)
    )
    jd, dd, je, de = (jd[:, :k], dd[:, :k], je[:, :k], de[:, :k])
    yd = loss(y, dis, jd, task, scale)
    ye = loss(y, ev, je, task, scale)
    if not (np.isfinite(yd).all() and np.isfinite(ye).all()):
        for engine in ["sufficiency", "label_integrity", "candidate_information"]:
            r.add(
                engine,
                "nonfinite_contrast",
                "inconclusive",
                "warning",
                "Pair contrasts overflowed; explicitly rescale numeric target.",
            )
        if ambiguity is not None:
            r.add(
                "ambiguity", "two_panel", "inconclusive", "info", "Nonfinite target contrast; explicitly rescale input."
            )
        return done()
    base = ye[:, :5].mean(1)
    dist = de[:, :5].mean(1)
    cut = float(np.quantile(dd[:, :5].mean(1), 0.95))
    unsupported = dist > cut
    if on("ambiguity"):
        anchors = pd.DataFrame(
            {
                "row_position": ev,
                "pair_loss": base,
                "visible_distance": dist,
                "outside_discovery_support": unsupported,
                "pair_boundary_tie": ties,
            }
        )
        if time_col:
            anchors["hour"] = datetime_values(df[time_col].iloc[ev], time_col).dt.hour.to_numpy()
        if task == "classification":
            anchors["recorded_class"] = y[ev]
        bounds = np.unique(np.quantile(dd[:, :5].mean(1), [0.25, 0.5, 0.75]))
        anchors["distance_band"] = np.digitize(dist, bounds)
        r.table("local_contrasts", anchors)
        context = "hour" if time_col else "recorded_class" if task == "classification" else "distance_band"
        h = (
            anchors.groupby(context, sort=True)
            .agg(
                n=("pair_loss", "size"),
                mean_pair_loss=("pair_loss", "mean"),
                outside_support=("outside_discovery_support", "mean"),
            )
            .reset_index()
            .rename(columns={context: "context"})
        )
        r.table("contrast_hotspots", h)
        r.add(
            "sufficiency",
            "unresolved_contrasts",
            "descriptive",
            "warning" if unsupported.mean() > 0.1 else "review",
            f"Mean local pair loss {base.mean():.4f}; {unsupported.mean():.1%} anchors exceed discovery distance support.",
            {
                "pair_loss": float(base.mean()),
                "loss_definition": "class mismatch fraction"
                if task == "classification"
                else "half squared difference / reference target variance",
                "query_n": len(ev),
                "outside_support_fraction": float(unsupported.mean()),
                "neighbors": 5,
                "reference_n": len(ref),
                "boundary_tie_fraction": float(ties.mean()),
            },
            "contrast_hotspots",
            "hotspots",
            "Inspect concentrated contradictions. Pair loss is not prediction error, irreducible noise or "
            "missing-feature proof. Stable reference-order ties reported; tied matches may depend on input order.",
        )
        audit_contrast_structure(
            r, df, cols, a, dis, ev, yd[:, :5].mean(1), base, dd[:, :5].mean(1), dist, discovery_ties, ties, time_col
        )
        audit_ambiguity(
            r,
            df,
            cols,
            X,
            groups,
            ref,
            dis,
            ev,
            y,
            ~ym,
            task,
            scale,
            mode,
            time_col,
            entity,
            budget,
            ambiguity,
            source_codes,
            design,
        )
    if on("label_integrity"):
        if task == "classification":
            classes = np.unique(np.r_[y[ref], y[ev]])
            margin, alternatives, unseen = pooled_margin(y, ref, ev, je)
            profile, profile_alt = class_profile_contrast(X, y, ref, ev, source_codes)
            rank = np.argsort(np.where(unseen, np.inf, -margin), kind="stable")
            margin_rank = pd.Series(np.where(np.isnan(margin), -np.inf, margin)).rank(ascending=False, method="min")
            profile_rank = pd.Series(np.where(np.isnan(profile), -np.inf, profile)).rank(ascending=False, method="min")
            r.table(
                "label_review",
                pd.DataFrame(
                    {
                        "row_position": ev[rank],
                        "row_id": df.index[ev[rank]],
                        "recorded": y[ev[rank]],
                        "alternative": alternatives[rank],
                        "margin": margin[rank],
                        "profile_contrast": profile[rank],
                        "profile_alternative": profile_alt[rank],
                        "margin_rank": margin_rank.to_numpy()[rank].astype(int),
                        "profile_rank": profile_rank.to_numpy()[rank].astype(int),
                        "outside_discovery_support": unsupported[rank],
                        "unseen_reference_class": unseen[rank],
                        "vote_boundary_tie": label_ties[rank],
                    }
                ),
            )
            ref_counts = pd.Series(y[ref]).value_counts()
            mpos, ppos = np.nan_to_num(margin, nan=-1) > 0, np.nan_to_num(profile, nan=-1) > 0
            by_class = (
                pd.DataFrame({"recorded": y[ev], "flagged": mpos, "pflag": ppos})
                .groupby("recorded")
                .agg(
                    evaluated=("flagged", "size"), positive_margin=("flagged", "sum"), positive_profile=("pflag", "sum")
                )
                .reindex(classes, fill_value=0)
            )
            by_class["positive_margin_share"] = by_class.positive_margin / by_class.evaluated.where(
                by_class.evaluated > 0
            )
            by_class["reference_rows"] = ref_counts.reindex(classes, fill_value=0).to_numpy()
            lr = r.tables["label_review"]
            r.table(
                "label_review_by_profile",
                lr[lr.profile_contrast.notna()]
                .sort_values("profile_contrast", ascending=False, kind="stable")
                .head(50),
            )
            r.table("label_review_by_class", by_class.reset_index(names="recorded"))
            r.table(
                "label_review_cues",
                pd.DataFrame(
                    [
                        {"cues": "both", "rows": int((mpos & ppos).sum())},
                        {"cues": "neighbour margin only", "rows": int((mpos & ~ppos).sum())},
                        {"cues": "class profile only", "rows": int((~mpos & ppos).sum())},
                        {"cues": "neither", "rows": int((~mpos & ~ppos).sum())},
                    ]
                ).assign(evaluated=len(ev), share=lambda t: t.rows / max(len(ev), 1)),
            )
            mat = pd.crosstab(np.repeat(y[ev], 5), y[je[:, :5]].ravel(), normalize="index").reindex(
                index=classes, columns=classes, fill_value=0
            )
            mat.columns = ["class:" + str(v) for v in mat.columns]
            r.table("label_pair_matrix", mat.reset_index(names="recorded"))
            r.add(
                "label_integrity",
                "pooled_margin",
                "descriptive",
                "review",
                f"{int((margin > 0).sum())} of {len(ev)} held-out rows have more neighbour support for another class; "
                f"{int((profile > 0).sum())} sit closer to another class profile; {int(((margin > 0) & (profile > 0)).sum())} "
                "show both.",
                {
                    "positive_margin_rows": int((margin > 0).sum()),
                    "positive_profile_rows": int((profile > 0).sum()),
                    "both_cues_rows": int(((margin > 0) & (profile > 0)).sum()),
                    "neighbors": k,
                    "evaluated": len(ev),
                    "unseen_reference_class_rows": int(unseen.sum()),
                    "vote_boundary_tie_fraction": float(label_ties.mean()),
                    "profile_unavailable_rows": int(np.isnan(profile).sum()),
                    "source_declared": source_codes is not None,
                },
                "label_pair_matrix",
                "pair_heatmap",
                "Two cues, both from reference rows and no fitted model. Neighbour margin (local): share of the 50 "
                "nearest reference rows carrying the best other class minus the recorded class; strongest for isolated "
                "errors and near class boundaries, weaker when the same error repeats in a cluster of similar rows "
                "(systematic or source-specific labelling policies), because those rows vote for each other. Profile "
                "contrast (global): distance to the recorded class's reference mean minus distance to the nearest other "
                "class mean, on reference-standardized features; robust to clustered errors, blind to multi-modal "
                "classes. Both cues leave out the query's own source group and its exact copies; they use the same "
                "reference rows, so agreement between them is not independent confirmation. Neighbour support is "
                "row-weighted (several neighbours can come from one source group; see neighbour_independence). The "
                "stored table is in margin order with both ranks; report.label_review(k, by='margin' | 'profile' | "
                "'both') lists either cue first. Do not automatically correct labels; omitted features may explain "
                "disagreement.",
            )
        else:
            r.add(
                "label_integrity",
                "pooled_margin",
                "not_applicable",
                "info",
                "Categorical label review does not apply to regression.",
            )
    if on("candidates"):
        if candidate_features is None:
            r.add(
                "candidate_information",
                "restoration",
                "not_applicable",
                "info",
                "No separately measured candidate feature groups supplied.",
            )
            return done()
        audit_candidates(
            r,
            candidate_features,
            cg,
            cav,
            require_availability,
            a,
            ref,
            dis,
            ev,
            budget,
            sample,
            batch,
            jd,
            dd,
            je,
            de,
            yd,
            ye,
            y,
            task,
            visible=X,
            design=design,
            origin=candidate_origin,
        )
        audit_saturation(r, X, df, candidate_features, cg, a, ref, dis, ev, y, task, scale, budget, time_col)
    return done()

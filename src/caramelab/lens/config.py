"""Validated controls for statistical audit resource use and split policy."""

from dataclasses import dataclass
from numbers import Integral


@dataclass(frozen=True)
class Budget:
    """Approximate work-array limits; input DataFrames and report tables remain in memory."""

    reference: int = 5000
    discovery: int = 2500
    evaluation: int = 3500
    geometry: int = 600
    batch: int = 96
    max_features: int = 750
    max_encoded: int = 1500
    seed: int = 912
    max_working_mb: int = 256
    max_classes: int = 100
    max_candidate_groups: int = 100
    max_interaction_pairs: int = 20000
    interaction_top: int = 12
    saturation_reference: int = 1200
    saturation_queries: int = 600
    saturation_groups: int = 6
    saturation_steps: int = 4
    ablation_groups: int = 6
    max_permutation_cells: int = 400_000_000

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"Budget.{name} must be an integer")
        if (
            min(
                self.reference,
                self.discovery,
                self.evaluation,
                self.geometry,
                self.saturation_reference,
                self.saturation_queries,
            )
            < 30
        ):
            raise ValueError("sample budgets must be at least 30")
        if (
            min(
                self.batch,
                self.max_features,
                self.max_encoded,
                self.max_working_mb,
                self.max_candidate_groups,
                self.max_interaction_pairs,
                self.interaction_top,
                self.saturation_groups,
                self.saturation_steps,
                self.ablation_groups,
                self.max_permutation_cells,
            )
            < 1
        ):
            raise ValueError("work limits must be positive")
        if self.max_classes < 2 or self.seed < 0:
            raise ValueError("invalid class limit or seed")

    @property
    def max_bytes(self) -> int:
        return self.max_working_mb * 1024**2


@dataclass(frozen=True)
class Split:
    """Positions, not index labels. 'group_forward' requires explicit partitions."""

    mode: str = "auto"
    reference: object = None
    discovery: object = None
    evaluation: object = None
    embargo: str | None = None


@dataclass(frozen=True)
class Calibration:
    """Opt-in held-out permutation family; user must assert exchangeability.

    iid: exchangeable rows; blocks: equal-length, exchangeable time blocks;
    groups: exchangeable equal-length entity trajectories with aligned time order.
    Assumptions apply conditional on screening partitions; not inferred by code.
    """

    mode: str = "iid"
    assume_exchangeable: bool = False
    permutations: int = 999
    alpha: float = 0.05
    marginal_top: int = 12
    missing_top: int = 4
    pair_top: int = 4
    block_size: int = 24

    def __post_init__(self):
        if self.mode not in ("iid", "blocks", "groups"):
            raise ValueError("Calibration.mode must be iid, blocks or groups")
        if not isinstance(self.assume_exchangeable, bool):
            raise ValueError("assume_exchangeable must be boolean")
        for name in ("permutations", "marginal_top", "missing_top", "pair_top", "block_size"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < 0:
                raise ValueError("Calibration." + name + " must be a nonnegative integer")
        if not 99 <= self.permutations <= 99999 or not 0 < self.alpha < 1 or isinstance(self.alpha, bool):
            raise ValueError("invalid permutation count or alpha")
        if not 1 <= self.marginal_top + self.missing_top + self.pair_top <= 100 or self.block_size < 2:
            raise ValueError("family size must be 1–100; block_size >= 2")


@dataclass(frozen=True)
class Ambiguity:
    """Two disjoint reference panels, fixed discovery support, descriptive audit.

    Bootstrap, if requested, assumes IID evaluation queries conditional on
    fixed reference/discovery partitions. It is disabled for temporal/entity roles.
    """

    neighbors: int = 10
    min_stratum: int = 10
    bootstrap_reps: int = 0
    assume_iid_queries: bool = False
    missing_mask: bool = True
    replicate_reference: bool = True

    def __post_init__(self):
        for k in ("neighbors", "min_stratum", "bootstrap_reps"):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, Integral):
                raise ValueError("Ambiguity." + k + " must be integer")
        if (
            not 5 <= self.neighbors <= 25
            or not 5 <= self.min_stratum <= 100
            or not (self.bootstrap_reps == 0 or 199 <= self.bootstrap_reps <= 9999)
        ):
            raise ValueError("Invalid ambiguity neighborhood, stratum support or bootstrap count")
        if (
            not isinstance(self.assume_iid_queries, bool)
            or not isinstance(self.missing_mask, bool)
            or not isinstance(self.replicate_reference, bool)
        ):
            raise ValueError("Ambiguity switches must be boolean")


@dataclass(frozen=True)
class Representation:
    """Target-blind geometry, paired comparisons, optional IID two-sample tests."""

    graph_rows: int = 300
    mmd_rows: int = 200
    permutations: int = 0
    assume_iid: bool = False
    alpha: float = 0.05
    product_controls: int = 3
    max_variants: int = 8

    def __post_init__(self):
        for name in ("graph_rows", "mmd_rows", "permutations", "product_controls", "max_variants"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral):
                raise ValueError("Representation." + name + " must be integer")
        if (
            not 30 <= self.graph_rows <= 1000
            or not 30 <= self.mmd_rows <= 500
            or not 0 <= self.product_controls <= 10
            or not 1 <= self.max_variants <= 12
        ):
            raise ValueError("Invalid representation sampling or variant count")
        if (
            not (self.permutations == 0 or 99 <= self.permutations <= 9999)
            or not 0 < self.alpha < 1
            or isinstance(self.alpha, bool)
            or not isinstance(self.assume_iid, bool)
        ):
            raise ValueError("Invalid representation permutation settings")


@dataclass(frozen=True)
class Sensitivity:
    """Fixed metric/scale/reference-panel sensitivity, not a confidence interval."""

    reference_per_panel: int = 300
    query_rows: int = 200
    panels: int = 2
    metrics: tuple = ("euclidean", "cityblock", "cosine")
    neighbors: tuple = (5, 10, 20)
    contrast_spread_review: float = 0.10
    overlap_review: float = 0.60
    contrast_present: float = 0.10

    def __post_init__(self):
        for name in ("reference_per_panel", "query_rows", "panels"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral):
                raise ValueError("Sensitivity." + name + " must be integer")
        if not 30 <= self.reference_per_panel <= 1000 or not 30 <= self.query_rows <= 1000 or not 2 <= self.panels <= 4:
            raise ValueError("invalid sensitivity sample limits")
        if (
            not isinstance(self.metrics, tuple)
            or len(self.metrics) < 2
            or len(set(self.metrics)) != len(self.metrics)
            or not set(self.metrics) <= set(("euclidean", "cityblock", "cosine"))
            or self.metrics[0] != "euclidean"
        ):
            raise ValueError("fixed metrics must be unique, supported, and begin with euclidean")
        if (
            not isinstance(self.neighbors, tuple)
            or not 1 <= len(self.neighbors) <= 6
            or any(isinstance(k, bool) or not isinstance(k, Integral) or not 2 <= k <= 25 for k in self.neighbors)
            or tuple(sorted(set(self.neighbors))) != self.neighbors
        ):
            raise ValueError("neighbors must be unique, increasing integers between 2 and 25")
        if (
            not 0 < self.contrast_spread_review <= 1
            or not 0 < self.overlap_review <= 1
            or not 0 < self.contrast_present <= 1
        ):
            raise ValueError("invalid descriptive review threshold")


@dataclass(frozen=True)
class Stability:
    """Shift and relationship-change cues: practical thresholds, plus a sampling yardstick named by its basis.

    The yardstick is a single-step maxT permutation family (permutation-studentized statistics) over all eligible
    cues (exact when CarameLens randomized the partitions, approximate for time blocks, withheld when the sampling
    unit is not declared) and, for relationship changes, a unit-resampling bootstrap bound (approximate).
    """

    threshold: float = 0.2
    missing_gap_threshold: float = 0.1
    family_level: float = 0.05
    permutations: int = 199
    time_blocks: int = 20
    min_assignments: int = 1000
    bootstrap_reps: int = 200
    min_units: int = 20

    def __post_init__(self):
        for name in ("permutations", "time_blocks", "min_assignments", "bootstrap_reps", "min_units"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral):
                raise ValueError("Stability." + name + " must be integer")
        if not 0 < self.threshold <= 1 or not 0 < self.missing_gap_threshold <= 1:
            raise ValueError("Stability thresholds must be in (0, 1]")
        if not 0 < self.family_level < 0.5:
            raise ValueError("Stability.family_level must be in (0, 0.5)")
        if not 19 <= self.permutations <= 9999 or not 4 <= self.time_blocks <= 200:
            raise ValueError("Stability.permutations must be 19-9999 and time_blocks 4-200")
        if self.min_assignments < 20 or self.bootstrap_reps < 50 or self.min_units < 5:
            raise ValueError("Stability resolution limits too small")


@dataclass(frozen=True)
class EntityScope:
    """Entity learning scope: sampling limits, matched-pool sizes and the descriptive decision margin."""

    min_rows: int = 5
    min_entities: int = 20
    max_entities: int = 2000
    neighbors: int = 5
    queries_per_entity: int = 10
    max_pool: int = 200
    top_features: int = 20
    bootstrap_reps: int = 200
    null_reps: int = 50
    local_margin: float = 0.10

    def __post_init__(self):
        for name in (
            "min_rows",
            "min_entities",
            "max_entities",
            "neighbors",
            "queries_per_entity",
            "max_pool",
            "top_features",
            "bootstrap_reps",
            "null_reps",
        ):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < 1:
                raise ValueError("EntityScope." + name + " must be a positive integer")
        if self.min_rows < 2 or self.min_entities < 5 or self.neighbors >= self.min_rows + 1 + self.max_pool:
            raise ValueError("EntityScope limits too small")
        if self.neighbors > self.min_rows:
            raise ValueError("EntityScope.neighbors must not exceed min_rows")
        if not 0 < self.local_margin < 1:
            raise ValueError("EntityScope.local_margin must be in (0, 1)")

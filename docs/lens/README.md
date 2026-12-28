# CarameLens (beta)

CarameLens audits a dataset **before any model is trained**. It reports statistical evidence: data contract and
integrity, missingness, relevance, stability between partitions, feature geometry, unexplained target structure,
label review candidates, and whether structure is shared across entities. It fits no predictive model, gives no
overall quality score and never changes your data.

```bash
pip install "caramelab[lens]"
```

```python
from caramelab import lens

report = lens.audit(df, target="y", task="regression", roles={"entity": "store", "time": "date"},
                    deployment="known_entity_future")
report                    # notebook summary: state, top of the review plan, sections
report.show()             # the full report in the cell
report.to_bundle("audit") # offline HTML report + CSV tables + evidence.json + review_plan.csv
```

CarameLens has its own version (`lens.__version__`, 0.1.0) and evidence schema (`lens.SCHEMA_VERSION`, 1.0),
independent of the caramelab version.

## Describe the deployment

Statistics about "the future" or "new customers" depend on how partitions imitate the deployment. Say how the model
will be used:

| `deployment=` | Partitions | Sampling basis for shift bounds |
|:--|:--|:--|
| `"exchangeable"` | random rows (no `time`, `origin` or `entity` role) | `row_randomized` (exact) |
| `"future"` | forward in time (needs `time` or `origin`) | `time_blocks` (approximate) |
| `"new_entity"` | whole entities held out (needs `entity`) | `entity_randomized` (exact) |
| `"known_entity_future"` | later periods of the same entities | `time_blocks` (approximate) |
| `"new_entity_future"` | later periods of unseen entities; needs explicit partitions (`Split(reference=..., discovery=..., evaluation=...)`) | `entity_declared` (approximate) |
| `"descriptive"` | random rows; roles ignored for splitting and labelled as supporting no deployment claim | `row_randomized` (exact for the row assignment; no row-bootstrap range when roles are declared) |

With `time` and `entity` roles together, a deployment must be given. Explicit partitions (`Split(reference=...,
evaluation=...)`) without a declared sampling unit get descriptive effects only: the sampling bound is **withheld**,
which is not evidence of stability.

**Time contract.** Every decision is made at one time: the `origin` role when given, otherwise the `time` role. A
`target_available` role says when each label becomes known; without it a label is taken to be known just after its
row's decision time. A label is usable at time *t* when it is known at or before *t* (a label known exactly at a
boundary counts as usable), the same rule as for feature availability. Reference labels must be usable at the
discovery start and discovery labels at the evaluation start; rows that fail, and rows with an unknown (missing)
availability time, are dropped and counted in `deployment_contract`. Entity-scope neighbours are matched only to rows
whose labels were usable at the query's decision time.

## Roles

`target`, and in `roles=`: `time`, `origin` (forecast issue time), `entity`, `target_available`, `user`, `item`,
`source` and `metadata` (kept out of the features). `source` names rows that come from one original record (an
augmented copy, a crop, a repeated measurement): neighbour searches never match a row to its own source, and exact
duplicates are always excluded, so no neighbour statistic is inflated by copies. Unmatched queries abstain and are
counted in `neighbour_independence`, which also reports how many distinct sources the k neighbours of a query come
from (median, minimum, and the queries with fewer than k/2): neighbour statistics are row-weighted, and k neighbours
from one other source are not k independent pieces of evidence. With a `source` role and no time, entity or explicit
partitions, whole sources are assigned to partitions at random (`source_randomized`), so no source spans reference
and evaluation; the IID calibration mode abstains when a source is declared.

**Missing IDs.** A row with no `entity` or `source` ID is not taken to be an independent unit. `deployment_contract`
counts such rows in each partition (`rows_missing_role_ids`, and per partition in the `partition_contract` table), the
descriptive statistics keep them, and every permutation null that depends on that unit is withheld. To declare each
such row its own group, fill the missing IDs yourself before the audit, for example
`df["source"] = df["source"].fillna("row-" + df.index.astype(str))`.

## Tasks

| `task=` | Support | Needs | What is assessed | Not assessed |
|:--|:--|:--|:--|:--|
| `regression`, `classification` | validated | target | every module | model performance |
| `unsupervised` | validated | — | distributions, geometry, support, representation, entity geometry | anything about prediction |
| `forecasting` | validated | target, `time` or `origin` | regression modules on forward partitions, plus label horizon, calendar support, serial dependence | forecast accuracy, best horizon or model |
| `recommendation`, `ranking` | coverage-only | `user`, `item` | distinct-pair density, repeats, popularity concentration, cold-start regimes | ranking quality; pairwise order; exposure-adjusted preference |
| `multilabel`, `ordinal`, `survival`, `retrieval`, `anomaly` | capability gate | — | generic feature checks only | any task-specific verdict |

*Validated*: the verdicts were checked against data with planted structure and against negative controls.
*Coverage-only*: descriptive coverage statistics with no task-specific verdict; `ranking` uses the same user/item keys
as `recommendation` (the user stands in for the query), and query groups with graded relevance are not implemented.
*Capability gate*: the task is accepted so the target stays out of the features, but only generic checks run.
`lens.capabilities()` returns this matrix without running an audit, and every report carries it
(`report.frame("capability_matrix")`).

## Modules

`modules=None` (default) runs every module that applies: a **comprehensive** report. `modules=["entity_scope"]`
runs those modules plus their prerequisites: a **modular** report. A modular report opens with one sentence on its
scope, lists the requested module's issues first, and tags issues from prerequisite modules as such. Module status
keeps three things apart:

- *skipped (not requested)*: your choice; the module did not run, and *skipped never means passed*;
- *not supported for this task*: a capability limit of the task adapter;
- *not assessed*: the module ran but abstained (a budget, blocked provenance, too little support); the findings say why.

| Module | What it reports |
|:--|:--|
| `integrity` | schema, missing and duplicate entries, identifier-like columns, provenance, deployment contract |
| `missingness` | missingness patterns, overlap, association with the target |
| `relevance` | reference-only marginal effects, joint information, interaction discovery |
| `stability` | reference-versus-evaluation shifts with a family-wise sampling bound (single-step maxT on permutation-studentized statistics) |
| `calibration` | opt-in permutation family under an explicit exchangeability assertion |
| `geometry` | reference-standardized geometry, coverage, redundancy, block ablation |
| `sensitivity` | fixed metric, scale and reference-panel sensitivity |
| `representation` | target-blind distribution and structure comparisons |
| `ambiguity` | where similar observed features carry conflicting targets |
| `label_integrity` | labels that disagree with their neighbourhood (review candidates only) |
| `candidates` | incremental contrast from candidate feature groups |
| `entity_scope` | whether structure is shared across entities or local to entities |
| `temporal` | forecasting contract checks |
| `interactions` | user-item coverage and cold-start regimes |

### Entity learning scope

With an `entity` role, CarameLens asks whether a global model, a global model with entity context, cohort models or
local models is the better first hypothesis. Each reference query is compared with its `neighbors` nearest rows from
the **same** entity and from **other** entities (size-matched pools, as-of label times, duplicates and same-source
rows excluded). Separate channels keep the entity prior apart from feature association:

| Quantity | Meaning |
|:--|:--|
| `entity_level` | how much knowing the entity alone helps: 1 − loss(same-entity pool) / loss(other-entity pool) |
| `within_association` | how much the nearest same-entity rows help beyond the same-entity pool |
| `cross_transfer` | how much the nearest other-entity rows help, after removing each entity's as-of level |
| `within_minus_cross` | the gap between the two |
| `cross_transfer_raw` | the same transfer without level removal (what a cold-start model sees) |

Intervals resample entities. A separate relationship check measures each feature's within-entity Spearman
correlation with the target (for categorical features and each class of a multiclass target, one contrast per level)
and calls a direction *consistent* when its interval excludes zero, its median is at least 0.1 and at least 80% of
entities agree in sign, and *conflicting* when at least 20% of entities are significantly positive and 20%
significantly negative; conflicts must persist on discovery rows. For each regime it reports one category:

- `shared`: other entities transfer as well as the same entity, within `local_margin` (an interval inside the
  margin, not merely an overlap; candidate global model);
- `shared_heterogeneous`: shared structure, but entity levels or relationship strength differ (global model with
  entity context, cohorts or hierarchical pooling);
- `localized`: same-entity association clearly exceeds cross-entity transfer (candidate local or cohort models);
- `entity_level_only`: entities differ in level or class prior, but no feature association beyond it is resolved
  (start with an entity offset or encoding);
- `insufficient`: too few entities or rows per entity;
- `inconclusive`: intervals overlap the decision margins.

Known entities and new entities (cold start) are separate regimes. The cold-start panel uses the same neighbour count
and pool size as the known-entity panel, needs at least `min_entities` unseen entities, and compares its transfer with
the known entities' raw transfer; it abstains (insufficient or inconclusive) rather than guess. Work is bounded by
`max_entities`, `queries_per_entity` and `max_pool`. The section also reports entity sizes, between-entity shares of
each variable, pooled-versus-within relationships (Simpson reversals) and features that nearly identify the entity.
These are statistical hypotheses about scope; no model is fitted and none is guaranteed optimal.

A consistent direction says that entities move the same way, not that they share one function. With a decision time or
a source declared, within-entity intervals treat rows as independent and are labelled approximate. The synthesis
table's `evidence_strength` says whether a category rests on discovery-verified relationships, on geometry channels
only, or on an unverified (exploratory) direction.

### Null gates and p-values

Descriptive effects carry no p-value. A p-value column appears only where a randomization null was run, and the
report's `inference` metadata names them.

**One inference design.** The roles and the split fix one sampling unit for every null of a value attached to rows
(candidate values, context labels), reported in `report.metadata["inference_design"]` and in each finding's
`null_basis`. The design is judged on the **assigned rows** (reference, discovery and evaluation) only: rows outside
the partitions never change it, and a role problem that exists only on those rows is reported as `input_note`.

| Roles on the assigned rows | Value attached to rows | Null draw |
|:--|:--|:--|
| none | any | values permuted within each partition |
| `entity` or `source` | constant within each unit | whole units swapped |
| | varies within units | shifted in decision-time order (or permuted) within each unit and partition: tests information beyond unit membership |
| `time` or `origin` only | any | circular shift in decision-time order within each partition |
| `source` nested in `entity` (or `entity` nested in `source`) | constant within the outer unit | whole outer units swapped |
| | varies within the outer unit, constant within the inner unit | **withheld** (no nested-group permutation in this version) |
| | varies within the inner unit | shifted (or permuted) within each inner unit and partition |
| `entity` and `source` crossed | any | withheld |
| any dependence role (`time`, `origin`, `entity`, `source`) under `deployment="descriptive"` | any | withheld |
| an `entity` or `source` ID missing on any assigned row | any | withheld |

Only the rows the statistic uses are ever drawn; unused, missing or unseen rows never enter the null. A null needs at
least 1,000 **distinct arrangements of the values**: permuting labelled rows whose values repeat (seven units, six
with the same value) gives far fewer distinct nulls than labelled permutations (7 against 5,040). Both counts are
reported (`log10_distinct_assignments`, `log10_labeled_permutations`); below the floor the null is withheld. A
withheld null leaves the effect as description, with its denominators and the reason, and no p-value, no decision and
no inferential wording. Every p-value is p = (1 + #{null ≥ observed}) / (R + 1), with ties and undefined draws counted
against the claim; "beyond null" means p ≤ 0.05 and a positive effect, so the decision always agrees with the p-value.
A result that is not beyond its null is not evidence that the value carries no information. The 95th null percentile
is shown as description only. Each p comes with R, the smallest attainable p and its Monte Carlo error.

Other resampling paths follow the same roles:

- stability permutations re-run the random row, entity or source assignment that CarameLens itself made, so they stay
  exact for that assignment in every deployment (descriptive included); they describe the partition assignment, not
  a population;
- relationship-change ranges resample units with a bootstrap; under `deployment="descriptive"` with dependence roles,
  or when assigned rows have no entity or source ID, they are withheld (`bound_withheld_reason`), because those rows
  cannot be resampled as independent units;
- the four-panel reference replication and the optional query bootstrap of the ambiguity module require rows with
  no declared dependence (no `time`, `origin`, `entity` or `source`), even under explicit IID partitions;
- entity-scope intervals resample whole entities; when the design is withheld for crossed or missing IDs, or a time
  or source role makes within-entity rows dependent, the finding says the intervals are approximate.

- stability: `family_adjusted_p` and `missing_gap_adjusted_p`, single-step maxT over permutation-studentized
  statistics; each finding states the permutation count, the smallest attainable p-value and the Monte Carlo error;
- candidate features: a held-out gain counts as restoration only if it is beyond its null (49 permutations;
  `heldout_permutation_p`). A candidate almost identical to a visible feature (|Spearman| ≥ 0.95, a monotone screen
  only) is reported as re-weighting. `candidate_origin={"group": "external" | "derived" | "unknown"}` (default
  unknown) names the kind of restoration: an external measurement, a representation derived from visible features
  (no newly measured information; the finding stays inconclusive), or unknown origin (it may be a transformation of
  visible features);
- context finder: within-band null on the same design (199 permutations). The decision (*replicated* or not) and the
  effect-size tier (*large* needs a standardized held-out gap of at least 0.8, otherwise *modest*) are separate.
  Modest replications are common under the null; act on the large tier. With too few units the context is
  *exploratory (no valid null)*.

All are conditional on the observed rows and the declared sampling basis; none is a population-level test.

### Label review

Label review ranks rows whose recorded label has less local support than an alternative label (the neighbour
margin) and adds a second cue, the class-profile contrast: whether the row's features sit closer to the alternative
class's reference profile than to its recorded class. The margin is stronger near class boundaries; the profile cue
is stronger for systematic or source-wide mistakes. With a `source` role, each query's class profiles leave out its own
source and its exact copies; a class with no remaining reference rows is unavailable for that query. The cues are not
combined into one score: `label_review_cues` counts rows flagged by both, by one, or by neither (with the evaluated
denominator), and the table carries each cue's rank. `report.label_review(k=20, by="margin")` returns the top rows by
the neighbour margin; `by="profile"` ranks by the class profile, `by="both"` keeps rows flagged by both cues. It returns the top rows with their row ids (the input frame's index), recorded and
alternative labels and both cues; pass `thumbnail=` (a function from row id to an image array or PNG bytes, called
only for the rows shown) to see the original records beside them. Nothing is relabelled. `label_review_by_class` gives per-class counts with
their denominators.

## Reports and notebooks

The statistics, the evidence and the presentation are separate. A `Report` holds findings and tables; every view
renders the same values.

| Call | Returns |
|:--|:--|
| `report` (in a notebook) | summary: state, top issues, sections (no images, cheap to redisplay) |
| `report.show(sections=None)` | the full report, or chosen sections, in the cell; a text summary outside notebooks |
| `report.sections()` | DataFrame of sections with coverage status |
| `report.section("stability")` | one section: `.findings`, `.tables`, `.frame(name)`, `.figures()`; renders in a cell |
| `report.findings_frame()` | every finding as a DataFrame |
| `report.frame("stability")` | a copy of one evidence table |
| `report.figure("e007")` | a matplotlib `Figure` for a finding (not registered with pyplot) |
| `report.to_html(path, mode=, sections=, view=)` | offline HTML: `mode="comprehensive"` or `"modular"`, `view="guided"` or `"full"` |
| `report.to_bundle(directory)` | HTML, CSV tables, `evidence.json`, `assessment.json`, `review_plan.csv` |

Notebook display needs IPython; Jupyter Notebook, JupyterLab and other notebook front ends that render HTML
output show it. Nothing else is required. Importing CarameLens does not change the matplotlib backend or style.

Notebooks on public data (downloaded and checked by [`lens_data.py`](https://github.com/YC-Leo/caramelab/blob/main/docs/lens/lens_data.py)):
[a comprehensive report](https://github.com/YC-Leo/caramelab/blob/main/docs/lens/comprehensive.ipynb) on UCI Human Activity Recognition (561 features, 30 subjects),
[modular reports](https://github.com/YC-Leo/caramelab/blob/main/docs/lens/modular.ipynb) (entity scope; MovieLens recommendation), and
[exploring one diagnostic](https://github.com/YC-Leo/caramelab/blob/main/docs/lens/explore.ipynb) (Beijing multi-site air quality, forecasting). They are stored without
outputs; run them to see the reports.

## Command line

```bash
python -m caramelab.lens data.csv --target y --task regression --entity store --time date \
    --deployment known_entity_future --modules stability entity_scope --out audit
```

## Budgets

`Budget(...)` bounds work arrays: `max_features` (750), `max_encoded` (1,500 encoded dimensions), `max_working_mb`
(256), `max_permutation_cells` (400 million) and others. Exceeding a budget is reported as *not assessed* with the
limit and how to raise it; it never silently skips or passes a check. The permutation budget stays at 400 million
cells: a large audit (for example UCI HAR with `new_entity`, which needs about 871 million) reports the permutation
checks as not assessed, and `Budget(max_permutation_cells=1_000_000_000)` runs them. Measured on 4,000 rows: 512 features take about
8 s and 0.45 GB with the defaults; 1,024 and 2,048 features need `max_features` and `max_encoded` raised (about 10 s and
0.6 GB, and 20 s and 1.1 GB).

## Limits

- Statistics only. No claim about model accuracy, and no automatic relabelling, imputation or feature removal.
- Shift bounds are exact only when CarameLens randomized the partitions; time-block bounds assume exchangeable blocks.
- Relationship-change ranges are approximate (unit bootstrap, Bonferroni normal bound).
- Crossed user-item data has no single independent unit: interaction summaries carry no intervals.
- Entity-scope categories need at least `EntityScope.min_entities` (20) entities with `min_rows` (5) rows each;
  with fewer, the answer is `insufficient`, by design.
- Permutation nulls are exact only under the stated exchangeability of the declared unit; serial and within-unit
  shifts are approximate. Crossed entity and source designs, a value that varies only between sources nested in an
  entity, descriptive deployments with dependence roles, missing unit IDs and designs with fewer than 1,000 distinct
  value arrangements get no p-value.
- Label review finds candidates, not errors: precision depends on how separable the classes are, and labels that
  are wrong in a way the features cannot see are not found.
- Serial (time-ordered) nulls use circular shifts and assume approximate stationarity. In the pre-declared synthetic
  checks for this release the serial null exceeded its 10% false-positive limit (6 of 40 null runs, 15%). Treat serial
  p-values as approximate and exploratory, not as exact for arbitrary time series. Modest context replications also
  occur under the null; act on the large tier.
- Entity-scope intervals assume independent entities, and per-entity significance is approximate with time or source
  roles. With crossed or missing source IDs the intervals are caveated, not withheld: treat those conclusions as
  exploratory. Shared, localized or transfer categories are hypotheses to validate, not promises of transfer.
- `insufficient`, `inconclusive`, withheld and "not beyond its null" are not negative verdicts: they mean the data or
  design cannot answer the question, not that the effect is absent.
- Filling missing entity or source IDs with unique values is a declared assumption, not recovered provenance.
- Recommendation and ranking support describes interaction structure (coverage, sparsity, popularity, cold start),
  not ranking or prediction quality.
- CarameLens is not a feature-sufficiency certificate, an estimate of irreducible error or an upper bound on model
  performance, a causal feature detector, an automatic label corrector, or evidence that a global or local model is
  better. Performance is measured up to the sizes in Budgets; there is no tested guarantee for millions of entities,
  every data type or every notebook front end.

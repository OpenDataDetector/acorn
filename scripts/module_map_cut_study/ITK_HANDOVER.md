# ITk module-map pooling and bounds optimization handover

Prepared for Benjamin on 2026-10-02 from the ColliderML/ODD study. This is a
research handover, not a validated ITk configuration. No ITk optimization has
been run as part of this work.

## Objective and recommended first experiment

Find module maps that reduce the number of graph edges at controlled target-edge
efficiency. Produce separate Pareto fronts for the existing ten cuts and for all
fourteen cuts. The old-cut arm is useful because its ROOT maps need no new-cut
support in the inference software. Measure latency separately: fewer edges do
not necessarily mean faster graph construction.

Start with a reproducible ITk production baseline and a fixed 100-event tuning
sample. Validate the geometry symmetries and coordinate transformations before
pooling statistics. Compare local and pooled bounds before expensive parameter
search. Freeze candidates before evaluating a disjoint confirmation sample of
at least 200 events; reserve a genuinely untouched sample for final claims.

## What the ColliderML study established

These numbers use the same fixed 100-event sample and target-truth denominator.
Efficiency is absolute target-edge efficiency, in percent; edges are the mean
per event. They are exploratory tuning results, not ITk forecasts.

| Map / working point | Efficiency (%) | Mean edges/event |
|---|---:|---:|
| Original production, old cuts, unpooled 4RMS | 99.663618 | 2,208,398 |
| Best old-only at least original efficiency | 99.664763 | 1,999,005 |
| Best full14 at least original efficiency | 99.667529 | 1,644,158 |
| Best old-only at least 99.6% | 99.605805 | 1,900,645 |
| Selected full14 near 99.6% | 99.611625 | 1,547,744 |
| Best old-only at least 99.4% | 99.406800 | 1,578,035 |
| Best full14 at least 99.4% | 99.414623 | 1,296,231 |
| Best old-only at least 99.2% | 99.212088 | 1,476,092 |
| Best full14 at least 99.2% | 99.212660 | 1,151,611 |
| Best old-only at least 99.0% | 99.014418 | 1,364,283 |
| Best full14 at least 99.0% | 99.014227 | 1,046,201 |

At original efficiency, edge reductions were approximately 9.5% for old cuts and
25.5% for full14. The selected full14 99.6% map reduces edges by about 29.9% from
production. An unpooled full14 4RMS map had 1,358,953 edges (about 38.5% fewer),
but lower absolute efficiency, 99.412429%. These are different working points.

The adaptive search did **not** improve the previously found full14
99.6% / 1.548M-edge point. Its gains were mainly in the old-only arm and the
lower-efficiency full14 region. Do not confuse the benefit of new cuts with an
improvement from the optimizer. No search here proves a global optimum.

The selected 99.6% recipe uses:

- Combined symmetry pooling, 4RMS, and a one-local-sigma expansion cap for the
  old cuts, except dphi on both legs, which remains local 4RMS.
- Local 6RMS for circle_d0 and delta_curvature.
- Local 4RMS for curvature and z_residual.
- All fourteen cuts enabled; original training topology before cleaning.

On one 20-event latency study, full graph construction was about 71.37 ms with
this map versus 51.89 ms for the old baseline. Extra triplet physics outweighed
the smaller output graph in that measurement. This is hardware/sample-specific;
it does not measure downstream GNN savings or the Python-cleaned map.

## Statistical meaning of the bounds

For each module triplet and coordinate, retain sufficient statistics
`count, min, max, sum, sumSq`. Pool those statistics in canonical coordinates;
do not average already clipped intervals or average RMS values.

The study's so-called RMS window is an intersection:

```text
mu = sum / count
sigma = sqrt(max(0, sumSq / count - mu*mu))
L = max(observed_min, mu - N*sigma)
U = min(observed_max, mu + N*sigma)
```

Here sigma is a population standard deviation about the mean, not an RMS about
zero or an unbiased sample-standard-deviation estimator. Preserve exact
arithmetic conventions when reproducing a baseline; floating-point boundaries
can change a few accepted edges. Empty/invalid physics statistics require an
explicit policy; the new physics cuts pass nonfinite coordinates in this study.

Pooling increases observations per symmetry class, not necessarily independent
observations. Multiple observations can share events/particles. Pooling can
widen extrema, shift means and change sigma simultaneously. It can therefore
increase or decrease graph size and efficiency. It does not mechanically improve
both. Exact geometric symmetry also does not prove identical hit populations,
acceptance, reconstruction effects or numerical distributions.

An extrema-bound interval is not evidence by itself of non-convergence or a bad
distribution. Bounded distributions can remain extrema-bound even with abundant
statistics. Heavy tails are another possibility, but min/max dominance does not
establish them. Test training-size dependence with nested event subsets and
inspect coordinate tails and subpopulations before drawing that conclusion.

Expansion caps limit widening relative to the local window at the same N:

```text
L_final = max(L_pooled, L_local - cap * sigma_local)
U_final = min(U_pooled, U_local + cap * sigma_local)
```

Caps still allow tightening and shifted/disjoint intersections. An empty window
must reject the triplet, never be silently swapped into an accepting interval.
Rebuild doublet envelopes after changing triplet windows or removing rows.

## Cheap diagnostics before optimization

1. Match identical module-triplet keys in local and pooled maps. Keep topology
   fixed initially so added connections cannot confound bound effects.
2. For every cut, histogram lower and upper shifts separately (2 x N panels).
   Define positive widening as `L_local - L_pooled` for lower bounds and
   `U_pooled - U_local` for upper bounds. Show raw units and local-sigma-normalized
   shifts; handle zero sigma separately instead of dividing by zero.
3. Label the active limiter on each side: extrema or mean +/- N*sigma. Report
   extrema-to-extrema, extrema-to-RMS, RMS-to-extrema, RMS-to-RMS transitions,
   including ties/unchanged bounds. State whether percentages count entries or
   sum widening magnitudes; these answer different questions.
4. Attribute effects to actual hit-graph edges. Counting module triplets is not
   enough: some produce no edges and others produce many. An edge may have many
   supporting triplets, so overlapping category counts are not additive. Use
   edge-union or leave-one-category-out evaluations for net effects.
5. Compare counts, tails, limiter activity and graph behavior across nested
   training sizes. Bootstrap whole events for evaluation uncertainties.

## ITk adaptation gates: do not copy ODD assumptions

The current geometry reader is ODD-specific: CSV columns, volume-to-technology
mapping, sensor bounds types 6/7, packed module identifiers and candidate rotation
enumeration. Replace/adapt these explicitly for the ITk geometry and identifiers.
Confirm the geometry corresponds to the data, including sensor side and readout
conventions. ITk input paths, field configuration and target selection have not
been established by this handover.

Validate transformations using complete sensor footprints, local axes, sensor
technology and pitches as well as centres. Check injectivity and inverse mapping.
Require one common transform for all three modules of a triplet. Do not pool
independently matched modules as though they formed a rigidly transformed triplet.
Do not relax geometric tolerances just to increase pooling coverage without a
separate approximation study. Original ODD tolerances were 0.001 mm in position
and 1e-5 for axis comparison; these are not automatically ITk requirements.

Verify feature transformations using transformed hit coordinates and the exact
feature implementation. In the ODD convention, z reflection reverses z0_12,
z0_23, deta_12, deta_23, diff_dzdr and z_residual. Reversing a coordinate changes
sum's sign and maps extrema to `[-max, -min]`; sumSq is unchanged.
`diff_dydx` is not invariant under arbitrary transverse rotation: the existing
implementation uses restricted `*_xy` symmetry groups for it. Preserve that
feature-specific restriction. Audit angular wrapping and beamspot conventions.

Virtual symmetry rows may connect orbits for pooling; the initial study exports
only original topology rows. Topology expansion should be a separate experiment.
Deduplicate contributing original rows within an orbit so statistics are not
counted repeatedly through multiple transformation paths.

## Search strategy

Establish simple seeds first: original production, local min/max, local RMS
variations, rotation-only, reflection-only, combined pooling, and capped pooled
windows. Include a local-dphi override. Run old10 and full14 separately and
preserve baseline software compatibility for old10 exports (omit new branches).

We used **Optuna 4.5 TPESampler**, multivariate and group modes, conditional
parameters, seed 20261001. This is a package implementation, not a custom Bayesian
optimizer. TPE divides observed trials into preferred and other outcomes, fits
parameter distributions and proposes candidates favored by their density ratio.
The multiobjective implementation accounts for feasibility and Pareto quality.
There is no differentiable graph-size/efficiency model and no optimality proof.

The implemented search space was:

| Knob | Range / choices |
|---|---|
| Old-cut pooling | none, rotation, reflection, combined |
| Old RMS multipliers | continuous 2–6 for six families |
| Six old families | z0, dphi, phiSlope, deta (shared between legs), diff_dydx, diff_dzdr |
| Local dphi override | conditional boolean when old pooling is enabled |
| Pooled-old expansion cap | none, 0.5, 1, 1.5, 2, 4 local sigma |
| New-cut pooling | one separate shared choice among the same four modes |
| New RMS multipliers | independent continuous 2–12 for each of four new cuts |

This is a restricted search space, not the whole space of possible maps. It does
not optimize individual module-triplet parameters, arbitrary asymmetric windows,
quantiles or per-cut independent pooling choices. Expand only when diagnostics
justify the added dimensions. ITk parameter ranges need initial sensitivity
checks; boundary optima are a reason to reconsider the ranges.

Objectives were mean edges and efficiency deficit relative to the original
production efficiency, with the deficit clipped at zero above that reference.
Feasibility required at least 99.0% absolute efficiency. Trials above production
efficiency therefore received no extra efficiency reward in the objective.
State that convention in every frontier interpretation.

We ran 128 new trials per arm, in addition to 71 old-only and 222 full14 compatible
historical seeds. Export and inference both used cached sufficient statistics;
there was no map-statistics retraining per trial. Persistent SQLite, frozen
parameters and per-event checkpoints allowed restart. Use equal budgets per arm;
report seed counts as well as new evaluations. Suggested stopping rules for ITk:
an agreed budget and/or a predeclared practical improvement threshold over several
batches. These are operational stopping rules, not a convergence certificate.

## Evaluation and publication

Freeze event IDs and hashes, map training provenance, target selection, module
IDs, numerical backend and reference map. Check exact original edge reproduction
before searching. Compare candidate and reference on identical events, hits and
target denominators. Report absolute efficiency, baseline-relative retention,
percentage-point loss and relative edge reduction with explicit references.

The ColliderML target was primary non-electrons, pT >= 1 GeV, >=3 hits,
production radius 0–260 mm, |d0| <= 2 mm, |z0| <= 150 mm, |eta| <= 3.
Agree an ITk target selection; do not silently inherit this one. Measure regional
and pT/eta efficiency, graph-size distributions and tail events, not only means.
These are graph metrics, not reconstructed-track efficiency.

Use 100 events for rapid trends, then evaluate frozen candidates on disjoint
200+ events. Our 200-event sample had been inspected previously, so it is a
confirmation sample, not a blind test. Recompute Pareto fronts on confirmation
data but do not retune there. Preserve candidates that become dominated as faint
points. Show original production and separate old/new fronts, label sample size,
and use uncertainty estimates where differences are small.

The ongoing ColliderML 200-event run selects 35 old-only and 75 full14 candidates.
Check `agent_doc/module_map_research_20261001/adaptive/confirmation/complete.json`
before claiming it finished; publication code writes timestamped and latest plots
under `~/slides/colliderml_gnn/mm_study_100ev`. Its status was still running when
this handover was prepared.

## Cleaning: an important provenance trap

MMG's Python `clean_module_map(filter=True)` removes occurrence <=1 and any row
with zero observed width in **any of the ten original cuts**. The native
`remove_unique_occurence()` instead removes occurrence ==1 or rows where **all
ten** old widths are zero. These are different filters. The original ColliderML
production topology exactly matched the Python filter on raw training statistics.

Inference-only generated maps have zero placeholder occurrence counts. Never
run the occurrence filter directly on them. Determine eligibility from original
unpooled training statistics, match module-triplet keys, retain the selected
inference bounds and regenerate doublet envelopes. Clean before statistics are
discarded, or preserve enough provenance to reproduce this key-based operation.
State whether filtering happens before or after pooling: they are different
experiments. Our deployment cleanup uses original-statistics eligibility after
the selected pooled bounds have already been computed.

For the selected full14 map (1,353,135 entries): native prefilter removes 304,080;
Python filter removes 318,922, leaving 1,034,213. Native prefiltering changed no
edges or target efficiency in the fixed100 test. The stricter Python filter
reduced efficiency from 99.611625% to **99.571938%** (416 fewer target edges across
100 events; a loss of 0.039687 percentage points). Mean edges fell from
1,547,744.17 to **1,545,541.15**, about 0.14%. The ROOT pair shrank from
299,928,839 to 225,096,439 bytes, about 25%. Latency after cleaning has not been
measured. These results show why removing a large fraction of map entries does
not imply comparable graph reduction, and why the stricter filter needs its own
efficiency check. Benjamin requested this cleaned map for deployment; the
uncleaned version remains available. Full-dataset inference has not been started.

Native cycle cleaning is separate. It removes triplets with reversed module-pair
directions according to occurrence priority. The original implementation has
invalid iterator handling reproduced on a two-triplet example; its repair and
impact study were still pending at handover time. The production map itself has
588 reverse-pair conflicts. Pair-conflict elimination does not prove a DAG:
longer cycles can remain, and module-level conflicts need not become hit cycles.
Do not enable cycle cleaning by default based on these entry counts alone.

## Implementation and resource lessons

- Use the production native builder for final measurements. Python/reference
  filtering needs exact edge-union parity gates; CPU/GPU and float arithmetic can
  differ at boundaries. Compare serialized maps as well as formulas.
- New cuts were added to the existing CUDA triplet kernel, without new kernels.
  Keep old-cut behavior unchanged when new branches are absent. Verify installed
  PyMMG is the rebuilt version and that Acorn's actual uv environment loads it.
- Stream one event at a time. A previous attempt preloaded 100 full events into
  each of eight workers and likely caused a pod OOM/restart. Compact cached arrays
  and one worker per search arm reduced observed RSS to roughly 2.3–2.6 GB/worker.
  ITk occupancy may need more; measure a representative high-occupancy event first.
- Check cgroup memory.max/current, not host `free`. This MIG47GB pod has about
  90 GB RAM and about 225 GB allocated scratch; `df` can expose a larger backing
  filesystem. Account for page cache, exports and other users' processes too.
- Save event results atomically and trial metadata before starting evaluations.
  Persist SQLite, manifests, configs and results outside scratch. Scratch can be
  lost at pod restart. Do not repeat the prior unbounded worker multiplication.
- Keep inference ROOT pairs on local scratch if EOS reads are unreliable; retain
  hash-verified durable EOS copies and a restoration path. A prefix identifies
  both `.triplets.root` and `.doublets.root`, without either suffix.
- ROOT export uses the LCG Python/compiler environment; Acorn inference uses its
  uv Python environment. The existing ROOT_COMMAND launcher captures the working
  setup. Overwriting PYTHONPATH after ROOT setup can break ROOT imports.
- Graph output size does not scale directly with edges because stored hit
  features contribute substantially. Removing unused map entries can shrink map
  files without changing graph files. Benchmark load time and inference latency
  rather than predicting them from removed-row counts.

## Reusable code and artifacts

Repository paths below are from this pod; preserve durable artifacts before
moving to a new one. Several research drivers contain ColliderML-specific paths,
references and selections; parameterize them for ITk before running.

| Purpose | Location |
|---|---|
| Acorn checkout | `/shared/acorndev/colliderml` |
| MMG fork with new cuts/generator | `/shared/ModuleMapGraph`, branch `feature/colliderml-native-cuts` |
| Acorn native integration / bounded search commits | `e58c5d2b`, `a50532d9`, `6f263695`, `b8db4bc4`, `a02be687` |
| MMG generator revision used for selected map | `20ef7e1d6af1d1a29cfe74452852b8b4dd2863e8` |
| PyMMG rebuilt checkout | `/shared/acorndev/pymmg-native-cuts`, revision `9ae3a7a3d` |
| Geometry/orbit validation | MMG `python/module_map/map_recipe/{geometry,groups}.py` |
| Pooling and bounds | MMG `python/module_map/map_recipe/statistics.py` |
| YAML-consuming map generator | MMG `python/module_map/generate_module_map.py` |
| Adaptive search | Acorn `scripts/module_map_cut_study/adaptive_map_search.py` |
| Old-only seed study | `old_only_scan.py`, `old_only_report.py` in that directory |
| Bound diagnostics | `symmetry_bound_activity.py`, `symmetry_bound_changes.py`, `symmetry_bound_change_plots.py` |
| Edge attribution / refinement | `map_research_edge_sources.py`, `map_research_refine.py` |
| Fixed-candidate confirmation/publication | `adaptive_confirmation.py` |
| Regression tests | Acorn `tests/stages/graph_construction/test_{module_map_symmetry,symmetry_bound_changes,map_research,pymmg_native_cuts}.py` |
| MMG statistics/recipe/physics tests | MMG `CI/CPU/test_map_recipe.py`, `test_scalar_statistics.cpp`, `test_triplet_physics.cpp` |

Local study state is under
`agent_doc/module_map_research_20261001`: `refinement/` has aligned modules/bounds,
`adaptive/` has cached moments, SQLite, recipes and trial results, and
`adaptive/event_inputs/` has compact event inputs. Raw sufficient statistics are
under `agent_doc/module_map_extra_cuts/study_20260928/native_80k_20260929/merged/through_1000.triplets.root`.
These ignored local artifacts are not supplied by a Git clone. Consult
`PROGRESS.md` for recovery details; never commit that file.

Selected cleaned deployment artifacts use EOS base
`/eos/project-i01/n/ngt2-4/gnn_colliderml/full_odd_14cuts_996`:

- Map prefix: `module_maps/selected_996_python_clean`.
- Cut settings/provenance: adjacent `.resolved.yaml` and `.cleaning.yaml`.
  Cleaning is a documented postprocessing step; the current generator alone
  does not replay it merely from the extra metadata.
- Validation: adjacent `.validation.json` (fixed100 evaluation completed).
- Inference config: `configs/module_map_new_cuts_infer.yaml`; graph output is
  `/eos/project-i01/n/ngt2-4/gnn_colliderml/full_odd_new_cuts/graph_construction`.
- Publication hashes: `configs/python_clean_inference_manifest.json`.
- Runtime prefix: `/scratch/bhuth-colliderml-module-maps/selected_996_python_clean`.
- Local cleaning reproducer:
  `agent_doc/module_map_research_20261001/cleaning/publish_python_clean.py` and
  `run_python_clean.py`; the latter runs export, fixed100 evaluation, then publish.

## Next-session checklist

1. Read project instructions and inspect existing ITk map-generation and cleaning
   provenance. Agree target selection and data roles with Benjamin.
2. Inventory raw statistics, geometry, baseline map and native runtime. Establish
   exact baseline parity and a one-event memory/latency probe.
3. Add tests for ITk geometry IDs, sensor matching, feature transforms, pooling,
   empty windows, map export and old/new kernel parity before adapting code.
4. Run the bound-difference and edge-attribution diagnostics on fixed100.
5. Run simple old-only/full14 seeds, then equal-budget resumable TPE searches.
6. Freeze selected candidates, confirm on disjoint events and publish both fronts,
   eta/pT efficiencies, graph-size distributions and latency.
7. Apply the agreed cleaning policy, re-evaluate the exact exported artifact,
   archive configs/hashes and copy the validated ROOT pair locally for inference.

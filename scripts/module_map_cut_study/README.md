# Frozen-map extra-cut study

This study measures graph-edge reduction at independently calibrated target-edge
retention. It keeps the existing 80,000-event meanrms4 map fixed. New windows and
classifiers are trained using its accepted graphs; none of the original windows
or module connections are retuned.

## Dataset and population

`manifest.py` freezes 2,000 training events (including a nested 200-event pilot),
200 model-validation events, 200 threshold-calibration events and 1,000 final test
events. Training comes from the map's original trainset. The other roles are
disjoint from all 80,000 map-training events and from each other. Selection uses
seed 42. The historical first 1,000 lexicographically sorted test files and the
numerical-development validation event are excluded.

Map-training provenance was confirmed by Benjamin against
`eos-space/data_reading/dataset_split.csv` on 2026-09-28. The manifest records map
and split hashes. This confirmation is not a recovered original build manifest.

Target truth requires primary, non-electron particles with pT >= 1 GeV, at least
three hits, production radius 0–260 mm, |d0| <= 2 mm, |z0| <= 150 mm and |eta| <= 3.
A true triplet must have two consecutive truth edges with the same particle ID;
both must meet the target selection to be a target triplet. Other truth is
retained for evaluation and excluded from classifier loss.

## What is measured

All two-edge paths are matched to the frozen module-triplet map and its ten
existing cuts. Their edge union must reproduce every saved baseline edge;
otherwise processing stops. For saved PyMMG graphs, use `--kernel` with PTX
extracted from the installed library: its hit constants and doublet calculations
preserve cut-boundary behavior that CPU math or recompiling the formulas can
change. The PTX hash is frozen with the training cache and checkpoints. The CPU
implementation remains available for tests and numerical diagnostics.
Edge-union agreement is a
required consistency check, not proof of bitwise agreement for every triplet.

Training caches contain all truth and a deterministic Bernoulli sample of fakes
(default probability 0.005). Sampling probabilities accompany every example.
Validation loss uses inverse-sampling weights; total positive and negative loss
weights are balanced separately. Calibration and test always reconstruct complete
triplet support, without fake sampling. An edge survives if any surviving triplet
supports it. Calibration chooses inclusive score thresholds by exact target-edge
order statistics, at nominal retentions 99.99%, 99.9%, 99.5% and 99%.
An edge passing a new doublet cut can still disappear if all of its supporting
triplets fail on their other leg. Standalone doublet rejection and final supported
graph reduction therefore measure different things.

For a pixel study, cuts affect only all-pixel triplets. Other triplets continue to
support their edges. Calibration uses pixel target edges; reports distinguish
pixel-scope retention/reduction from full-graph reduction and absolute efficiency.

## Comparisons

- New doublet variables: delta-r, mean-r times delta-phi/delta-r, delta-z/delta-r,
  signed line impact parameter, and strip-endpoint widths/closest-to-zero values
  of z0, phi slope, mean-r times phi slope and line impact parameter.
- New triplet variables: signed transverse-circle impact parameter, signed
  curvature, difference of beamspot-constrained doublet curvatures, and middle-hit
  z residual against transverse-arc interpolation. Invalid circle coordinates are
  kept uncut by windows and receive imputation plus missing-value flags for MLPs.
- New-variable windows use module groups with >=32 target examples from >=5
  training events, falling back to layer groups, then volume groups. Unsupported
  groups remain uncut. Module-pair groups are used for doublets; module-triplet
  groups for triplets. Training 0.5%/99.5% quantiles define centres and scales.
  Calibration adjusts the common width. Lower-only, upper-only, symmetric windows
  and joint cuts are all evaluated; these are heuristic families, not optimal-cut
  or achievable-rejection upper bounds.
- Geometry-only MLP, linear existing-input model, existing-input MLP, and
  existing-plus-physics MLP. All share one-hot volume/layer context. Existing ten
  inputs are normalized by the frozen map bounds; additional preprocessing is fit
  on training events only. Unseen geometry categories have an explicit unknown
  category. No truth identifier is an input.
- MLPs have two 32-unit ReLU layers, Adam at 0.001, batch size 4096, at most 30
  epochs, validation patience 5, and seeds 42/43/44. Model selection uses validation
  loss. Calibration does not select models. Test outcomes do not select thresholds.

For ordered transverse hits, the signed circle variable is
`d0 = sign(curvature) * (radius - distance(centre, beamspot))` in mm. Curvature and
the difference of the two beamspot-constrained curvatures have units 1/mm; using
curvature avoids divergent momentum estimates near straight doublets. The z
residual is the middle hit's z minus the endpoint interpolation in transverse
arc length, in mm. These coordinates receive learned truth windows: the study
does not impose zero d0 or equal beamspot-constrained doublet momenta. Augmented
MLP gains include information from the explicit invalid-coordinate flags.

Reports include absolute target/all-truth efficiency, baseline-relative retention,
graph/fake reduction, triplet retention, kinematic efficiency and regional
efficiency/rejection breakdowns, invalid
physics and fallback counts, and largest target-truth connected-component sizes.
The support audit counts target edges without a genuine target triplet, including
whether an out-of-scope triplet protects them. Otherwise, keeping these edges
requires retaining triplets outside the positive training class; this is not an
inevitable loss.
Uncertainty resamples whole final-test events; seeds are shown separately. These
intervals do not include variability from choosing different training or
calibration event splits. None of these
measures is downstream GNN or reconstructed-track performance.

## Running

Run commands from the checkout root using `uv run --no-sync python -m
scripts.module_map_cut_study.<module>`. Each module provides `--help`.

1. `manifest`: requires `--split`, `--graphs`, `--map`, `--output`.
   Optionally use `stage --manifest ... --output ... --budget-gb ...` to copy the
   selected compressed graphs in event order, recording content hashes. The budget
   must account for the pod quota and existing scratch usage; `df` is insufficient.
2. `dataset`: requires `--manifest`, `--output`, `--role pilot|train|validation`.
   Use `--limit 1` for a cache-cost probe and `--workers 1|2` for extraction.
   Add `--graphs` to use a completed staged copy. Evaluation accepts it too.
   Pass `--kernel /path/to/pybindmmg.1.sm_52.ptx` for the installed GPU arithmetic.
   Extract the PTX in an empty artifact directory with `cuobjdump -xptx all
   /absolute/path/to/pymmg/libs/pybindmmg.so`; retain the source-library hash.
   This requires CUDA and CuPy. Evaluation reuses the recorded kernel automatically.
3. `train`: requires `--manifest`, `--samples`, `--output`, `--scope pixel|full`;
   add `--pilot` for the 200-event pilot. `--device cuda` is the default.
4. `graph_evaluation`: requires `--manifest`, `--models`, `--output`,
   `--role calibration|test`; calibration must complete first. Pilot models are
   prohibited from accessing final test events. Optional `--workers 2|4` evaluates
   independent events in spawned processes; each worker holds its own map, models
   and event scores. Allow roughly 6 GB RAM per worker in addition to other work.
5. `report`: requires `--manifest`, `--evaluation`; all final test events must exist.
6. `differential_report`: requires `--summary` (the saved report JSON) and
   `--output`. Writes all-method tables at every operating point and a CSV with
   regional graph/fake rejection, kinematic target retention, counts and intervals.
   Region and kinematic projections are marginal, not joint distributions.

For architecture studies, `fit_classifier(..., hidden_sizes=(8,))` selects one
eight-neuron hidden layer; `(8, 8)` selects two. The default remains `(32, 32)`.
Checkpoints record the widths, and `Classifier` also loads older checkpoints
without that field using the original architecture. Keep the training population,
preprocessing and optimization protocol fixed when comparing network sizes.
Comparisons reusing previously inspected test events are exploratory; reserve a
fresh holdout before making final claims about a model selected from those results.

Use separate model/evaluation directories for pilot-pixel, full-training pixel,
and full-detector runs. Cache directories are resumable under the same sampling
configuration. Keep all run artifacts under ignored local study directories.

The pixel pilot is a methodology/implementation gate. It may inspect validation
and calibration, but cannot support final generalization claims. Freeze changes
before evaluating final test events. Run all final model families before using
test results to draw comparisons; do not tune on the test report.

Training may use `ssh bhuth-mig47gb-1@ngt.cern.ch` or
`ssh bhuth-mig47gb-2@ngt.cern.ch` when the local GPU is occupied. Check partition
occupancy first; the checkout, environment and EOS inputs are shared. Benjamin
authorized this fallback. Do not submit scheduler jobs. Extended local CPU/I/O
extraction still requires the requested compute approval.

Run targeted tests with:

```bash
uv run --no-sync python -m pytest -q tests/stages/graph_construction/test_cut_study.py
```

Strip corners do not solve joint feasible strip positions, and material/measurement
uncertainty is not modeled explicitly. These remain possible follow-up studies.
The balanced triplet loss is also not an optimization of graph-edge rejection at
fixed efficiency. Hard-negative mining, tail-focused losses and training through
the edge-support union are further open comparisons.
Production CUDA integration, GPU graph-building speedups, GNN retraining, final
track reconstruction and a slide deck are outside this initial report.

## Fixed native scalar bounds

`native_scalar` evaluates min/max and capped mean +/- N*RMS (N=2,3,4) from a
single ModuleMapGraph native training pass. It does not calibrate N. It applies
the four additional triplet coordinates individually and jointly to the frozen
baseline, then reconstructs the surviving edge union. Missing module statistics
and invalid coordinates remain uncut; there is no hierarchical fallback.

Training coordinates must match the saved graph coordinates. The evaluator uses
the native `ModuleMapGraphScalarPhysics` batch library to avoid numerical
differences at min/max boundaries. Place the library at
`NATIVE_RUN/libtriplet_physics.so`, the native merged map at
`NATIVE_RUN/native_2000.triplets.root`, and converter outputs under
`NATIVE_RUN/variants/{minmax,rms2,rms3,rms4}.triplets.root`. The run also requires
the training completion/checksum manifest.

```bash
bash run_in_env.sh python -m scripts.module_map_cut_study.native_scalar \
  --study STUDY_DIRECTORY --native NATIVE_RUN --graphs VERIFIED_GRAPH_CACHE \
  --workers 2
```

The native truth-particle selection and consecutive-hit construction differ from
the earlier baseline-conditioned window study. Keep that population distinction,
sparse-module coverage, and achieved retention explicit when comparing results.
The existing MLPs do not depend on scalar-window fitting and are unchanged.

## ODD symmetry study

The symmetry study reuses raw 80k statistics, including the four new triplet
coordinates. It validates sensor footprints and readout axes under common rigid
rotations/reflections, pools each feature with its own count, and compares 4RMS
windows on the existing 1,000-event validation manifest. Existing connections and
eligible symmetry-generated connections are evaluated separately. General
rotations cannot transport `diff_dydx` moments; its groups use only exact
half-turn/reflection transformations. Added triplets requiring an unsupported
transport are excluded. All-z=0 module triplets are excluded from reflection
pooling because the chosen canonical z orientation is undefined.

Run the following in sequence, using a fresh ignored output directory:

```bash
uv run --no-sync -m scripts.module_map_cut_study.symmetry_geometry --output RUN
uv run --no-sync -m scripts.module_map_cut_study.symmetry_maps --run RUN --original ORIGINAL_80K_RUN
bash /shared/run_in_env.sh /shared/.local/bin/uv run --no-project --python /cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc13-opt/bin/python3 -m scripts.module_map_cut_study.symmetry_root_export --run RUN
uv run --no-sync -m scripts.module_map_cut_study.symmetry_audit --run RUN
bash run_in_env.sh python -m scripts.module_map_cut_study.symmetry_evaluation --run RUN --cache VERIFIED_GRAPH_CACHE --workers 2 --limit 2
```

Inspect the pilot's exact baseline and independent-build parity before repeating
the evaluation command without `--limit`. Choose concurrency from measured worker
memory and available CPU/GPU resources. Evaluations checkpoint atomic event JSONs;
changed inputs invalidate resume. Once all 1,000 events and the independent pooling
audit are available, run:

```bash
uv run --no-sync -m scripts.module_map_cut_study.symmetry_report --run RUN
```

The native export step is mandatory: MMG requires `ULong_t` module identifiers,
whereas uproot writes `ULong64_t`. These ROOT files are inference-only and contain
`Occurence=0` as a required schema placeholder. Actual feature-wise statistics are
in `statistics/*.npz`, with rows indexed by `topology.npz`; do not recompute RMS
windows from the exported ROOT files. The candidate ROOT map encloses every
variant's bounds/topology, and the evaluator applies all four new cuts explicitly
before forming the accepted edge union.

The report includes paired event-bootstrap intervals, region/kinematic profiles
and cylindrical edge-midpoint r-z ratios. Geometry equivalence is not a claim of
full simulation-response symmetry or independent-event multiplication.

### Narrower windows from saved symmetry statistics

The 3RMS follow-up reuses `statistics/*.npz` from a completed 4RMS study.
Geometry matching and pooling are not repeated. All existing and new cuts use
3RMS, clipped to their training extrema. The validated 4RMS candidate union is
reused; narrower bounds must be contained in its windows. The original unpooled
3RMS map supplies the baseline, checked against its previous event results.

```bash
uv run --no-sync -m scripts.module_map_cut_study.symmetry_rewindow --source RMS4_RUN --run RMS3_RUN --rms 3
bash /shared/run_in_env.sh /shared/.local/bin/uv run --no-project --python /cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc13-opt/bin/python3 -m scripts.module_map_cut_study.symmetry_root_export --run RMS3_RUN
bash run_in_env.sh python -m scripts.module_map_cut_study.symmetry_evaluation --run RMS3_RUN --workers 12 --limit 100
uv run --no-sync -m scripts.module_map_cut_study.symmetry_rms_comparison --run RMS3_RUN --events 100
bash run_in_env.sh python -m scripts.module_map_cut_study.symmetry_evaluation --run RMS3_RUN --workers 12
uv run --no-sync -m scripts.module_map_cut_study.symmetry_rms_comparison --run RMS3_RUN --events 1000
```

Choose worker count for the available resources. The full evaluation reuses the
first 100 results. Reports under `report_100` and `report_1000` compare identical
events at both RMS settings, including existing and expanded topology separately.
The first event independently checks graph identities for all variants; every
event checks that 3RMS edge/truth/triplet counts do not exceed the corresponding
4RMS counts. A fresh output directory and several GB of free disk are required;
the compressed derived arrays do not duplicate the pooled statistics.

### Active-bound audit

```bash
uv run --no-sync -m scripts.module_map_cut_study.symmetry_bound_activity --run RMS4_RUN --output BOUND_AUDIT
```

This reads the original and saved pooled moments without evaluating events.
For 3RMS and 4RMS it classifies each lower/upper bound as RMS-limited,
extremum-limited, or tied. It compares the same original module triplets, using
equal-row and original-occurrence weights, and separately reports connections
with at least 100 original observations. JSON output includes endpoint transitions
and RMS-ratio quantiles. These weights do not measure candidate-edge rejection.

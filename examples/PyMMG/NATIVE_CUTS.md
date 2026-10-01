# Native ColliderML triplet cuts

Use `native_triplet_cuts.yaml` with a PyMMG build that advertises
`circle_d0`, `curvature`, `delta_curvature`, and `z_residual` in
`pymmg.supported_triplet_cuts`. Acorn checks the ROOT branches and backend
capability in the main process and in each worker. An older backend raises an
error instead of silently ignoring the additional cuts.

Build PyMMG against the selected ModuleMapGraph checkout using its
`MMG_SOURCE_DIR` CMake option. The generator belongs to ModuleMapGraph:

```bash
python /path/to/ModuleMapGraph/python/module_map/generate_module_map.py \
  --config /path/to/selected.yaml
acorn infer examples/PyMMG/native_triplet_cuts.yaml
```

Edit the example's input/output directories and `module_map_pattern_path` first.
That pattern is the generated prefix, without `.triplets.root` or `.doublets.root`.
Both ROOT files are required. Keep `<prefix>.resolved.yaml` beside them.

The generator **consumes** a YAML recipe, original training statistics, and
geometry when symmetry pooling is enabled. It writes inference bounds plus an
expanded provenance copy; it does not modify the input YAML. MMG's
`python/module_map/examples/selected_996.yaml` reproduces the slide deck's
roughly 99.6% working point. Examples also cover 99.4/99.2/99.0%, unpooled fourteen
cuts at 4 RMS, and the near-original-efficiency candidate.

All four new cuts execute in the existing triplet kernel before edge reduction.
Bounds are inclusive and non-finite new coordinates pass their own cut. Legacy
maps without these branches retain ten-cut behavior. CPU and CUDA math can
round differently at exact extrema; the validation report records these rare
edge differences separately from target-edge efficiency.

For the local study checkout, `bash run_in_env.sh acorn infer CONFIG.yaml`
loads the matching CUDA/ROOT/compiler environment. Run the generator in a
Python environment with PyROOT, NumPy, SciPy, pandas, Numba, uproot and PyYAML.
The MMG documentation contains the full recipe schema and benchmark commands.

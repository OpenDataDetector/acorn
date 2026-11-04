# ColliderML strip centroid parity

The ODD gen1 digital centroid grid supplies three optional node features:

| Feature | Active detector | Meaning of 1 |
| --- | --- | --- |
| `hit_long_strip_u_parity` | Long strip | Local u strip centre |
| `hit_short_strip_u_parity` | Short strip | Local u cell centre |
| `hit_short_strip_v_parity` | Short strip | Local v cell centre |

Zero means midpoint on the active component. Inactive components, including all
three features on pixels, are zero. An off-grid component is encoded as `0.5`,
while other valid components retain their parity. These are centroid-phase features, not exact
cluster sizes. Short-strip bits describe separate coordinate components rather
than total cell-count parity.

For GNN training on existing graphs, append the desired names to `node_features`
and append a scale of `1.` for each to `node_scales`. Set:

```yaml
strip_parity_detector_path: /eos/user/b/bhuth/odd-json/odd-gen1-detectors.csv
```

`GraphDataset` calculates missing features before scaling, using stored
`hit_x`, `hit_y`, `hit_z` (mm) and composite `hit_module_id`. Geometry is cached
per dataset/worker. Existing feature tensors take precedence. No graph files or
edges are changed, and raw parquet data is not needed. Calculation repeats on
each load; no event-level cache is retained.

For new graphs from `ColliderMLReader`, set `detector_path` to the same CSV and
include the names in `feature_sets.hit_features`.

The fixed pitches and origins match the ODD gen1 segmentation used in the
strip-cluster-size study. Local positions are recovered in float64. Unknown
strip modules, unsupported volumes, and nonfinite strip coordinates raise errors.
Residuals above 0.0002 mm from the half-pitch grid produce `0.5`: merging or
noncontiguous occupied bins can invalidate the half-pitch assumption. A different geometry or
digitization requires revalidation of these constants.

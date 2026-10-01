"""Verify exported native maps against exact edge sets from the common envelope."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import map_research_evaluate as e
from .map_research_mapped import initialize
from .manifest import sha256


def encoded(edges, n):
    return np.sort(edges[0].astype(np.int64) * n + edges[1])


def main():
    from pymmg import GraphBuilder

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--ids", nargs="+", type=int, required=True)
    p.add_argument(
        "--cache",
        type=Path,
        default=Path("/scratch/bhuth-native80k-validation-20260930"),
    )
    a = p.parse_args()
    initialize(str(a.run.resolve()))
    names = e.CFG["selected_methods"]
    records = []
    for event_id in a.ids:
        event = e.load_event(a.cache / f"event{event_id}.pyg.gz")
        xyz = np.column_stack(
            [getattr(event, "hit_" + c).numpy() for c in "xyz"]
        ).astype(float)
        edges = e.build_edges(e.BUILDER, e.INDEX, event)
        graphs = np.zeros((len(names), edges.shape[1]), dtype=bool)
        for batch in e.reconstruct(
            edges, event.hit_module_id.numpy(), xyz, e.INDEX, geometry=e.GEOMETRY
        ):
            values = np.column_stack((batch["features"], e.PHYSICS(xyz[batch["hits"]])))
            passes = np.column_stack(
                [e.pack_passes(values, b[batch["map_index"]]) for b in e.BOUNDS]
            )
            for j, name in enumerate(names):
                keep = e.accept_groups(passes, e.GROUPS[e.ALIASES[name]])
                graphs[j, batch["supports"][keep].ravel()] = True
        for j, name in enumerate(names):
            prefix = a.run / "maps" / name
            index = e.MapIndex.read(str(prefix) + ".triplets.root")
            builder = GraphBuilder(str(prefix))
            direct = e.build_edges(builder, index, event)
            with np.load(str(prefix) + ".npz") as source:
                modules, bounds = source["modules"], source["bounds"]
            np.testing.assert_array_equal(
                index.keys, index.encode(np.searchsorted(index.modules, modules))
            )
            selected = np.zeros(direct.shape[1], dtype=bool)
            supported = np.zeros_like(selected)
            for batch in e.reconstruct(
                direct, event.hit_module_id.numpy(), xyz, index, geometry=e.GEOMETRY
            ):
                supported[batch["supports"].ravel()] = True
                values = e.PHYSICS(xyz[batch["hits"]])
                b = bounds[batch["map_index"], 10:]
                keep = (
                    ((values >= b[:, :, 0]) & (values <= b[:, :, 1]))
                    | ~np.isfinite(values)
                ).all(axis=1)
                selected[batch["supports"][keep].ravel()] = True
            assert supported.all(), (event_id, name, "unreconstructed native support")
            expected = encoded(edges[:, graphs[j]], len(xyz))
            actual = encoded(direct[:, selected], len(xyz))
            np.testing.assert_array_equal(
                actual, expected, err_msg=f"{event_id}:{name}"
            )
            records.append(
                dict(
                    event=event_id,
                    method=name,
                    edges=len(actual),
                    native_candidate_edges=len(selected),
                    exact_edge_identity=True,
                    map_sha256=sha256(str(prefix) + ".triplets.root"),
                )
            )
            print(json.dumps(records[-1]), flush=True)
            del builder
    (a.run / "native_identity.json").write_text(
        json.dumps(dict(checks=records, code_sha256=sha256(Path(__file__))), indent=2)
    )


if __name__ == "__main__":
    main()

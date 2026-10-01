"""Freeze selected recipes and disjoint validation IDs; export inference maps."""
import argparse
import json
from pathlib import Path
import numpy as np
import uproot
from .manifest import sha256
from .symmetry_maps import FEATURES, write_maps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--controls", nargs="*", default=["u3", "u35", "u5", "u6", "u8"])
    p.add_argument("--split", type=Path, required=True)
    p.add_argument(
        "--extra-run",
        type=Path,
        help="Earlier NPZ-bound sweep supplying additional selected recipes",
    )
    a = p.parse_args()
    assert not a.output.exists(), "Use a new output directory for each frozen selection"
    cfg = json.loads((a.run / "study.json").read_text())
    split = json.loads(a.split.read_text())
    ids = split["confirmation_ids"]
    assert not set(ids) & set(cfg["ids"])
    assert len(ids) == len(set(ids))
    names = list(
        dict.fromkeys(
            [
                "u4",
                "uminmax",
                "r4",
                "f4",
                "c4",
                *[f"u4_newmask{i}" for i in range(16)],
                *a.methods,
                *a.controls,
            ]
        )
    )
    modules = np.load(a.run / "modules.npy")
    source = np.load(a.run / "bounds_sorted.npy", mmap_mode="r")
    extra, extra_bounds, extra_order = None, None, None
    if a.extra_run:
        extra = json.loads((a.extra_run / "study.json").read_text())
        assert extra["ids"] == cfg["ids"]
        with np.load(a.extra_run / "bounds.npz") as f:
            extra_modules, extra_bounds = f["modules"], f["bounds"]
        extra_order = np.lexsort(extra_modules.T[::-1])
        np.testing.assert_array_equal(extra_modules[extra_order], modules)
    recipes_by_name, extra_used = {}, set()
    for name in names:
        origin = cfg if name in cfg["methods"] else extra
        assert origin is not None, name
        recipe = [
            origin["option_names"][i] if i >= 0 else None
            for i in origin["methods"][name]
        ]
        recipes_by_name[name] = recipe
        if origin is extra:
            extra_used.update(x for x in recipe if x is not None)
    options = list(
        dict.fromkeys(
            x for recipe in recipes_by_name.values() for x in recipe if x is not None
        )
    )
    choices = {
        n: [options.index(x) if x is not None else -1 for x in recipe]
        for n, recipe in recipes_by_name.items()
    }
    a.output.mkdir(parents=True)
    (a.output / "maps").mkdir()
    out = np.lib.format.open_memmap(
        a.output / "bounds_sorted.npy",
        mode="w+",
        dtype=np.float64,
        shape=(len(options), len(modules), 14, 2),
    )
    low = np.full((len(modules), 14), np.inf)
    high = np.full_like(low, -np.inf)
    for new, option in enumerate(options):
        if option in cfg["option_names"]:
            bound = source[cfg["option_names"].index(option)]
            if option in extra_used:
                np.testing.assert_array_equal(
                    bound,
                    extra_bounds[extra["option_names"].index(option)][extra_order],
                )
        else:
            bound = extra_bounds[extra["option_names"].index(option)][extra_order]
        out[new] = bound
        columns = [j for j in range(14) if any(c[j] == new for c in choices.values())]
        low[:, columns] = np.minimum(low[:, columns], bound[:, columns, 0])
        high[:, columns] = np.maximum(high[:, columns], bound[:, columns, 1])
    out.flush()
    np.save(a.output / "modules.npy", modules)
    with uproot.open(a.run / "maps/candidate.triplets.root") as f:
        version = f["TreeModuleTriplet"]["MMG_min_version"].array(
            library="np", entry_stop=1
        )[0]
    write_maps(a.output / "maps/candidate", modules, low, high, version)
    recipes = {}
    for name in a.methods:
        bounds = np.tile([-np.inf, np.inf], (len(modules), 14, 1))
        for j, i in enumerate(choices[name]):
            if i >= 0:
                bounds[:, j] = out[i, :, j]
        valid = (bounds[:, :10, 0] <= bounds[:, :10, 1]).all(axis=1)
        write_maps(
            a.output / "maps" / name,
            modules[valid],
            bounds[valid, :, 0],
            bounds[valid, :, 1],
            version,
        )
        np.savez_compressed(
            a.output / "maps" / f"{name}.npz",
            modules=modules[valid],
            bounds=bounds[valid],
        )
        recipes[name] = dict(
            zip(FEATURES, [options[i] if i >= 0 else "off" for i in choices[name]])
        )
    del out
    metadata = dict(
        cfg,
        ids=ids,
        methods=choices,
        option_names=options,
        selection_source=str(a.run.resolve()),
        selection_source_sha256=sha256(a.run / "study.json"),
        additional_source=str(a.extra_run.resolve()) if a.extra_run else None,
        additional_source_sha256=sha256(a.extra_run / "study.json")
        if a.extra_run
        else None,
        split_sha256=sha256(a.split),
        bounds_sha256=sha256(a.output / "bounds_sorted.npy"),
        code_sha256=sha256(Path(__file__)),
        selected_methods=a.methods,
        sample_role="Disjoint validation confirmation; not the untouched test set",
    )
    (a.output / "study.json").write_text(json.dumps(metadata, indent=2))
    (a.output / "selection.json").write_text(
        json.dumps(
            dict(
                methods=recipes,
                ids=ids,
                tuning_ids=cfg["ids"],
                sample_role=metadata["sample_role"],
                native_export_required=True,
                extra_physics="Four new cuts require the validated triplet filter in addition to native ten-cut GPU inference",
            ),
            indent=2,
        )
    )
    print(
        "Frozen",
        len(a.methods),
        "selected methods;",
        len(names),
        "including controls;",
        len(ids),
        "confirmation events",
        flush=True,
    )


if __name__ == "__main__":
    main()

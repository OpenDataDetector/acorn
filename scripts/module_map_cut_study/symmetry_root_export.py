"""Convert inference-only maps to the exact ROOT types required by native MMG."""

import argparse
from pathlib import Path


def validate_native_schema(path):
    import uproot

    with uproot.open(path) as source:
        tree = source[source.keys()[0]]
        for name in ("Module1", "Module2", "Module3"):
            if name in tree and tree[name].member("fLeaves")[0].classname != "TLeafG":
                raise ValueError(
                    f"Run native ROOT export before evaluation: {path}: {name}"
                )
        if "Module3" in tree and "Occurence" not in tree:
            raise ValueError(
                f"Run native ROOT export before evaluation: {path}: Occurence"
            )


def convert(path):
    import numpy as np
    import ROOT

    tree = "TreeModuleTriplet" if ".triplets." in path.name else "TreeModuleDoublet"
    values = ROOT.RDataFrame(tree, str(path)).AsNumpy()
    if tree == "TreeModuleTriplet":
        # Inference maps have no shared statistical population across features.
        values["Occurence"] = np.zeros(len(values["Module1"]), dtype=np.uint32)
    frame = ROOT.RDF.FromNumpy(values)
    for name in ("Module1", "Module2", "Module3"):
        if name in values:
            frame = frame.Redefine(name, f"static_cast<ULong_t>({name})")
    temporary = path.with_suffix(".native.root")
    frame.Snapshot(tree, str(temporary))
    source = ROOT.TFile.Open(str(temporary))
    data = source.Get(tree)
    for name in ("Module1", "Module2", "Module3"):
        if name in values:
            assert data.GetLeaf(name).GetTypeName() == "ULong_t"
    assert data.GetEntries() == len(values["Module1"])
    source.Close()
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    for path in sorted((args.run / "maps").glob("*.root")):
        if not path.name.endswith(".native.root"):
            convert(path)
            print("Converted and checked", path.name, flush=True)


if __name__ == "__main__":
    main()

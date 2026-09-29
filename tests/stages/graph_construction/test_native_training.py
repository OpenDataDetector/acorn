import numpy as np
import pytest
import uproot

from scripts.module_map_cut_study.native_training import (
    audit_merge,
    inspect_root,
    verify_event_partition,
)


def test_integrity_rejects_empty_and_truncated_root(tmp_path):
    empty = tmp_path / "empty.root"
    with uproot.recreate(empty):
        pass
    with pytest.raises(ValueError, match="No trees"):
        inspect_root(empty)
    good = tmp_path / "good.root"
    with uproot.recreate(good) as output:
        output["Tree"] = {"count": np.array([1, 2], dtype=np.uint64)}
    assert inspect_root(good)["Tree"]["entries"] == 2
    broken = tmp_path / "broken.root"
    broken.write_bytes(good.read_bytes()[:200])
    with pytest.raises(Exception):
        inspect_root(broken)


def test_partition_rejects_duplicates_and_missing_events():
    verify_event_partition([1, 2, 3], [[1], [2, 3]])
    with pytest.raises(ValueError):
        verify_event_partition([1, 2, 3], [[1, 2], [2, 3]])
    with pytest.raises(ValueError):
        verify_event_partition([1, 2, 3], [[1, 2]])


def test_merge_audit_checks_moments_and_module_alignment(tmp_path):
    def save(name, modules, counts, sums):
        path = tmp_path / name
        with uproot.recreate(path) as root:
            root["TreeModuleTriplet"] = {
                "Module1": np.array(modules, dtype=np.uint64),
                "Module2": np.ones(len(modules), dtype=np.uint64),
                "Module3": np.full(len(modules), 2, dtype=np.uint64),
                "Occurence": np.array(counts, dtype=np.uint64),
                "circle_d0_sum": np.array(sums, dtype=np.float64),
            }
        return path

    first = save("first.root", [8, 4], [2, 1], [3, 1])
    second = save("second.root", [8], [1], [5])
    merged = save("merged.root", [4, 8], [1, 3], [1, 8])
    assert audit_merge(merged, [first, second])["module_triplets"] == 2
    wrong = save("wrong.root", [4, 8], [1, 3], [1, 7])
    with pytest.raises(AssertionError):
        audit_merge(wrong, [first, second])

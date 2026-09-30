import pytest

from scripts.module_map_cut_study.symmetry_rms_comparison import paired_changes


def row(event, total, kept, edges):
    return dict(
        event=event,
        methods={"baseline": dict(target_total=total, target_kept=kept, edges=edges)},
    )


def test_paired_changes_use_same_events_and_sum_truth_denominators():
    small = [row(1, 10, 5, 50), row(2, 90, 80, 150)]
    wide = [row(1, 10, 6, 100), row(2, 90, 89, 300)]
    result = paired_changes(small, wide)["baseline"]
    assert result["efficiency_change_pp"] == -10
    assert result["edge_ratio"] == 0.5
    assert result["edge_ratio_ci95"] == [0.5, 0.5]


def test_pairing_rejects_different_events_or_truth_populations():
    with pytest.raises(ValueError, match="events"):
        paired_changes([row(1, 10, 5, 50)], [row(2, 10, 6, 100)])
    with pytest.raises(ValueError, match="truth"):
        paired_changes([row(1, 10, 5, 50)], [row(1, 11, 6, 100)])

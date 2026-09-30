from scripts.module_map_cut_study.symmetry_report import aggregate


def test_report_pools_truth_denominators_and_uses_paired_comparisons():
    rows = []
    for total, kept, edges in [(10, 5, 100), (90, 90, 300)]:
        data = dict(
            edges=edges,
            target_kept=kept,
            target_total=total,
            efficiency_profiles={
                name: dict(edges=[0, 1], total=[total], kept=[kept])
                for name in ("eta", "pt")
            },
            bins={
                name: dict(total=[total], kept=[kept], graph_kept=edges)
                for name in ("pixel", "shortstrip", "longstrip", "barrel", "endcap")
            },
        )
        rows.append(dict(methods={"baseline": data, "same": data}))
    summary = aggregate(rows)
    result = summary["methods"]["same"]
    assert result["efficiency"] == 95
    assert result["mean_edges"] == 200
    assert result["efficiency_change_ci95"] == [0, 0]
    assert result["graph_ratio_ci95"] == [1, 1]

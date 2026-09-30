"""Summarize all new-cut subsets relative to the fixed existing 4 RMS cuts."""

import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import bootstrap_ratio
from .manifest import sha256
from .native_scalar import ROOT_NAMES


def comparison_metrics(edges, kept, total, reference_edges, reference_kept):
    return dict(
        edge_efficiency=bootstrap_ratio(kept, total),
        efficiency_loss=bootstrap_ratio(reference_kept - kept, total),
        graph_reduction=bootstrap_ratio(reference_edges - edges, reference_edges),
        mean_edges=bootstrap_ratio(edges, np.ones(len(edges))),
    )


def summarize(run):
    output = run / "combinations_rms4"
    config = json.loads((output / "config.json").read_text())
    complete = json.loads((output / "complete.json").read_text())
    if complete["ids"] != config["ids"] or complete["events"] != 1000:
        raise ValueError("Incomplete validation sample")
    if (
        sha256(Path(__file__).with_name("cut_combinations.py"))
        != config["source_sha256"]
    ):
        raise ValueError("Combination evaluator changed")
    if sha256(run / "comparison.json") != config["comparison_sha256"]:
        raise ValueError("Validation manifest changed")
    if sha256(run / "evaluation/config.json") != config["original_evaluation_sha256"]:
        raise ValueError("Original evaluation configuration changed")
    original = json.loads((run / "evaluation/config.json").read_text())
    for path, expected in original["maps"].items():
        if sha256(path) != expected:
            raise ValueError(f"Changed map: {path}")
    for name, expected in original["sources"].items():
        if sha256(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"Changed original source: {name}")
    if sha256(config["kernel"]["path"]) != config["kernel"]["sha256"]:
        raise ValueError("Changed geometry kernel")
    if (
        sha256(run.parent / "native_scalar_measured_20260929/libtriplet_physics.so")
        != original["physics_sha256"]
    ):
        raise ValueError("Changed native geometry library")
    paths = [output / "events" / f"{event}.json" for event in config["ids"]]
    events = [json.loads(path.read_text()) for path in paths]
    old_events = [
        json.loads((run / "evaluation/events" / f"{event}.json").read_text())
        for event in config["ids"]
    ]
    for event, previous, expected_id in zip(events, old_events, config["ids"]):
        assert event["event"] == previous["event"] == expected_id
        assert (
            event["candidate_support_verified"]
            and event["all_four_parity"]
            and event["nested_graphs"]
        )
        assert set(event["methods"]) == set(map(str, range(16)))
        for key in (
            "edges",
            "target_kept",
            "target_total",
            "efficiency_profiles",
            "triplets_kept",
        ):
            assert event["methods"]["15"][key] == previous["methods"]["rms4"][key]
        for subset in range(16):
            row = event["methods"][str(subset)]
            assert (
                row["target_total"] == previous["methods"]["old_rms4"]["target_total"]
            )
            for bit in range(4):
                if subset & (1 << bit):
                    parent = event["methods"][str(subset ^ (1 << bit))]
                    assert (
                        row["edges"] <= parent["edges"]
                        and row["target_kept"] <= parent["target_kept"]
                    )

    def counts(subset, key):
        return np.array([event["methods"][str(subset)][key] for event in events])

    total = counts(0, "target_total")
    reference_edges, reference_kept = counts(0, "edges"), counts(0, "target_kept")
    old_edges = np.array(
        [event["methods"]["old_rms4"]["edges"] for event in old_events]
    )
    old_kept = np.array(
        [event["methods"]["old_rms4"]["target_kept"] for event in old_events]
    )
    summary = dict(
        events=len(events),
        training_events=80000,
        cut_order=list(ROOT_NAMES),
        reference=config["reference"],
        bounds="4 RMS only",
        subsets={},
        leave_one_out={},
    )
    summary["existing_only_vs_old"] = comparison_metrics(
        reference_edges, reference_kept, total, old_edges, old_kept
    )
    summary["all_four_vs_old"] = comparison_metrics(
        counts(15, "edges"), counts(15, "target_kept"), total, old_edges, old_kept
    )
    for subset in range(16):
        result = comparison_metrics(
            counts(subset, "edges"),
            counts(subset, "target_kept"),
            total,
            reference_edges,
            reference_kept,
        )
        result["cuts"] = [
            name for bit, name in enumerate(ROOT_NAMES) if subset & (1 << bit)
        ]
        result["counts"] = {
            key: int(counts(subset, key).sum())
            for key in ("edges", "target_kept", "target_total")
        }
        result["profiles"] = {}
        for variable in ("eta", "pt"):
            profiles = [
                event["methods"][str(subset)]["efficiency_profiles"][variable]
                for event in events
            ]
            refs = [
                event["methods"]["0"]["efficiency_profiles"][variable]
                for event in events
            ]
            result["profiles"][variable] = dict(
                edges=profiles[0]["edges"], efficiency=[], loss=[]
            )
            for bin_id in range(len(profiles[0]["total"])):
                den = np.array([p["total"][bin_id] for p in profiles])
                num = np.array([p["kept"][bin_id] for p in profiles])
                ref = np.array([p["kept"][bin_id] for p in refs])
                result["profiles"][variable]["efficiency"].append(
                    bootstrap_ratio(num, den)
                )
                result["profiles"][variable]["loss"].append(
                    bootstrap_ratio(ref - num, den)
                )
        summary["subsets"][str(subset)] = result
    for bit, name in enumerate(ROOT_NAMES):
        without = 15 ^ (1 << bit)
        summary["leave_one_out"][name] = dict(
            efficiency_cost=bootstrap_ratio(
                counts(without, "target_kept") - counts(15, "target_kept"), total
            ),
            graph_reduction=bootstrap_ratio(
                counts(without, "edges") - counts(15, "edges"), reference_edges
            ),
            without_subset=without,
        )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        "# New 4 RMS cut combinations",
        "",
        "All 16 subsets on the same 1,000 validation events; 80,000 training events. Existing new-map 4 RMS cuts stay fixed. Each subset requires its cuts on the same triplet before the union of supporting graph edges. No retraining or window recalibration.",
        "",
        "Matrix reference: the new map with existing cuts only (subset 0). Efficiency loss is absolute percentage points using all target truth edges; graph reduction is a percentage of reference graph edges. Intervals are paired 95% event-bootstrap intervals (1,000 draws); they do not cover training-sample variation.",
        "",
        "| Subset | Cuts | Edge efficiency [%] | Efficiency loss [pp] | Graph reduction [%] | Mean edges |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for subset, row in summary["subsets"].items():
        lines.append(
            f"| {subset} | {', '.join(row['cuts']) or 'Existing only'} | {100*row['edge_efficiency']['value']:.5f} | {100*row['efficiency_loss']['value']:.5f} | {100*row['graph_reduction']['value']:.3f} | {row['mean_edges']['value']:.0f} |"
        )
    lines += [
        "",
        "## Incremental effect with the other three cuts present",
        "",
        "Adding the named cut to the other three; graph reduction is normalized to the same existing-only reference. These effects are not additive.",
        "",
        "| Cut | Extra efficiency cost [pp] | Extra graph reduction [% of reference] |",
        "|---|---:|---:|",
    ]
    for name, row in summary["leave_one_out"].items():
        lines.append(
            f"| {name} | {100*row['efficiency_cost']['value']:.5f} | {100*row['graph_reduction']['value']:.3f} |"
        )
    lines += ["", "## Link to the published comparison", ""]
    for label, key in [
        ("New existing cuts only vs old 4 RMS", "existing_only_vs_old"),
        ("All four new cuts vs old 4 RMS", "all_four_vs_old"),
    ]:
        row = summary[key]
        lines.append(
            f"{label}: efficiency loss {100*row['efficiency_loss']['value']:.5f} pp; graph reduction {100*row['graph_reduction']['value']:.3f}%."
        )
    lines += [
        "",
        "All-four counts, fine efficiency profiles and triplet counts reproduce the published evaluation on every event. Candidate support and all subset graph-mask nesting checks pass. This evaluates graph edges; it is not a downstream tracking or CUDA timing benchmark.",
        "",
        "Source geometry: ModuleMapGraph/CPU/include/MMG/triplet_physics.hpp. The implemented signed circle coordinate is sign(curvature)*(R-|centre|). Longitudinal residual uses transverse arc lengths. Windows are module-specific mean +/- 4 standard deviations clipped to training extrema; invalid geometry remains uncut.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")
    (output / "audit.json").write_text(
        json.dumps(
            dict(
                events=1000,
                all_four_parity_events=1000,
                nested_graph_events=1000,
                candidate_support_events=1000,
                provenance_verified=True,
                event_sha256={str(path): sha256(path) for path in paths},
                summary_sha256=sha256(output / "summary.json"),
            ),
            indent=2,
        )
        + "\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    summarize(args.run)
    print("4 RMS combination report ready", flush=True)


if __name__ == "__main__":
    main()

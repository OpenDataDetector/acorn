"""Audit the frozen native-cut consolidation and summarize serial latency runs."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

NAMES = [
    "old_rms4",
    "u4",
    "cap1_shapeu6_dphiu4",
    "lowgrid_u4_du5_gu3",
    "lowgrid_u3_du4_gu4",
    "lowgrid_u3_du3_gu3",
    "cap2_shapeu8_dphiu4",
]
EXPECTED_DIFFERENCES = {
    (18723, "cap1_shapeu6_dphiu4"),
    (18723, "cap2_shapeu8_dphiu4"),
    (26777, "cap1_shapeu6_dphiu4"),
    (26777, "cap2_shapeu8_dphiu4"),
    (33804, "cap1_shapeu6_dphiu4"),
    (33804, "cap2_shapeu8_dphiu4"),
    (33804, "u4"),
    (33804, "lowgrid_u4_du5_gu3"),
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for part in iter(lambda: source.read(8 * 1024**2), b""):
            h.update(part)
    return h.hexdigest()


def audit(run):
    ids = json.loads((run / "native200/complete.json").read_text())["ids"]
    assert len(ids) == len(set(ids)) == 200
    for folder in ("reference200", "installed200"):
        assert json.loads((run / folder / "complete.json").read_text())["ids"] == ids
    reference, native, installed = [
        {
            i: json.loads((run / folder / f"{i}.json").read_text())["methods"]
            for i in ids
        }
        for folder in ("reference200", "native200", "installed200")
    ]
    differences, summary = [], {}
    for name in NAMES:
        old, new = [
            np.array(
                [
                    [r[i][name][k] for k in ("edges", "target_kept", "target_total")]
                    for i in ids
                ]
            )
            for r in (reference, native)
        ]
        np.testing.assert_array_equal(old[:, 1:], new[:, 1:])
        for i in ids:
            assert native[i][name] == installed[i][name], (
                i,
                name,
                "installed wheel differs",
            )
            if (
                reference[i][name]["edge_set_sha256"]
                != native[i][name]["edge_set_sha256"]
            ):
                differences.append(
                    dict(
                        event=i,
                        method=name,
                        edge_delta=native[i][name]["edges"]
                        - reference[i][name]["edges"],
                    )
                )
        summary[name] = dict(
            mean_edges=float(new[:, 0].mean()),
            efficiency_percent=float(100 * new[:, 1].sum() / new[:, 2].sum()),
            target_kept=int(new[:, 1].sum()),
            target_total=int(new[:, 2].sum()),
            total_edge_delta=int((new[:, 0] - old[:, 0]).sum()),
        )
    assert {(x["event"], x["method"]) for x in differences} == EXPECTED_DIFFERENCES
    assert all(
        x["edge_delta"] == (-2 if x["event"] == 33804 else -1) for x in differences
    )
    assert all(
        x["exact"]
        for x in json.loads((run / "original_recovery_audit.json").read_text())
    )
    generator = json.loads((run / "generator_audit.json").read_text())
    assert len(generator) == 6 and all(x["exact"] for x in generator.values())
    acorn = json.loads((run / "acorn_installed_audit.json").read_text())
    assert len(acorn) == 2 and all(x["exact"] for x in acorn)
    provenance = json.loads((run / "provenance_audit.json").read_text())
    assert len(provenance) == 6 and all(
        x["outputs_verified"] and x["inputs_verified"] and x["generator_verified"]
        for x in provenance.values()
    )
    assert "CUDA error:" not in (run / "gpu_tests_final.log").read_text()
    result = dict(
        events=200,
        maps=len(NAMES),
        exact_edge_set_comparisons=200 * len(NAMES) - len(differences),
        all_target_counts_exact=True,
        installed_wheel_matches_native=True,
        differences=differences,
        methods=summary,
        generator=generator,
        acorn=acorn,
    )
    (run / "validation_audit.json").write_text(json.dumps(result, indent=2))
    return result


def latency(run):
    files = sorted((run / "latency").glob("*.json"))
    if not files:
        return None
    data = {p.stem: json.loads(p.read_text()) for p in files}
    assert len(data) == 8
    for name in ("original", "selected"):
        path = run / "installed_latency" / f"{name}.json"
        data["installed_" + name] = json.loads(path.read_text())
        files.append(path)
    result = {}
    events = None
    for name, case in data.items():
        ids = [r["event"] for r in case["events"]]
        assert len(ids) == 20
        if events is None:
            events = ids
        assert ids == events
        metrics = list(case["events"][0]["measurements"][0])
        result[name] = {}
        for metric in metrics:
            medians = np.array(
                [
                    np.median([r[metric] for r in e["measurements"]])
                    for e in case["events"]
                ]
            )
            result[name][metric] = dict(
                mean=float(medians.mean()),
                median=float(np.median(medians)),
                p90=float(np.quantile(medians, 0.9)),
                per_event_medians=medians.tolist(),
            )
    for event in range(20):
        for a, b in (
            ("original_baseline", "original_native"),
            ("original_native", "original_profile"),
            ("selected_baseline", "selected_disabled"),
            ("selected_disabled", "selected_compute"),
            ("selected_native", "selected_enforce"),
            ("original_native", "installed_original"),
            ("selected_native", "installed_selected"),
        ):
            assert (
                data[a]["events"][event]["edge_set_sha256"]
                == data[b]["events"][event]["edge_set_sha256"]
            ), (a, b, event)
    output = dict(
        events=events,
        repeats=20,
        warmups=5,
        aggregation="median of repeats per event; then descriptive mean/median/p90 over twenty hit-multiplicity ranks",
        cases=result,
        input_sha256={str(p.relative_to(run)): sha256(p) for p in files},
        generated=datetime.now().isoformat(),
    )
    (run / "latency_summary.json").write_text(json.dumps(output, indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, default=Path("agent_doc/mmg_native_20261001")
    )
    args = parser.parse_args()
    print(json.dumps(audit(args.run), indent=2))
    result = latency(args.run)
    if result:
        print(
            json.dumps(
                {
                    name: {k: v["median"] for k, v in metrics.items()}
                    for name, metrics in result["cases"].items()
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()

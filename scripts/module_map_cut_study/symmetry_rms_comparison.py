"""Compare narrower symmetry maps with saved 4RMS results on identical events."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from .symmetry_report import aggregate, plt, stamp, LABELS


def paired_changes(rows, wider):
    if not rows or [r["event"] for r in rows] != [r["event"] for r in wider]:
        raise ValueError("Paired comparison requires identical ordered events")
    draws = np.random.default_rng(42).integers(len(rows), size=(1000, len(rows)))
    result = {}
    for method in rows[0]["methods"]:
        a, b = [[r["methods"][method] for r in sample] for sample in (rows, wider)]
        total = np.array([r["target_total"] for r in a])
        if not np.array_equal(total, [r["target_total"] for r in b]):
            raise ValueError("Paired comparison requires identical truth denominators")
        delta = np.array([x["target_kept"] - y["target_kept"] for x, y in zip(a, b)])
        edges, reference_edges = [
            np.array([r["edges"] for r in sample]) for sample in (a, b)
        ]
        result[method] = dict(
            efficiency_change_pp=100 * float(delta.sum() / total.sum()),
            efficiency_change_ci95=np.quantile(
                100 * delta[draws].sum(axis=1) / total[draws].sum(axis=1),
                [0.025, 0.975],
            ).tolist(),
            edge_ratio=float(edges.sum() / reference_edges.sum()),
            edge_ratio_ci95=np.quantile(
                edges[draws].sum(axis=1) / reference_edges[draws].sum(axis=1),
                [0.025, 0.975],
            ).tolist(),
        )
    return result


def comparison_plots(output, summaries, events):
    for mode in ("rotation", "reflection", "combined"):
        for suffix in ("", "_expanded"):
            name = mode + suffix
            curves = [
                (summaries["rms4"]["methods"]["old_rms4"], "Current 4RMS", "0.65"),
                (summaries["rms4"]["methods"]["baseline"], "Unpooled 4RMS", "black"),
                (summaries["rms3"]["methods"]["baseline"], "Unpooled 3RMS", "C2"),
                (summaries["rms4"]["methods"][name], "Pooled 4RMS", "C0"),
                (summaries["rms3"]["methods"][name], "Pooled 3RMS", "C3"),
            ]
            fig, axes = plt.subplots(1, 3, figsize=(17, 5))
            for ax, variable in zip(axes[:2], ("eta", "pt")):
                for data, label, color in curves:
                    profile = data["profiles"][variable]
                    edges, total, kept = [
                        np.asarray(profile[k]) for k in ("edges", "total", "kept")
                    ]
                    value = np.divide(
                        kept,
                        total,
                        out=np.full_like(kept, np.nan, dtype=float),
                        where=total > 0,
                    )
                    lo = np.where(kept > 0, beta.ppf(0.025, kept, total - kept + 1), 0)
                    hi = np.where(
                        kept < total, beta.ppf(0.975, kept + 1, total - kept), 1
                    )
                    ax.errorbar(
                        (edges[:-1] + edges[1:]) / 2,
                        100 * value,
                        xerr=np.diff(edges) / 2,
                        yerr=100 * np.maximum(0, np.stack((value - lo, hi - value))),
                        fmt="none",
                        color=color,
                        label=label,
                    )
                ax.set_xlabel(
                    r"Particle $\eta$" if variable == "eta" else r"Particle $p_T$ [GeV]"
                )
                ax.set_ylabel("Target-edge efficiency [%]")
                ax.set_xlim(edges[0], edges[-1])
                if variable == "pt":
                    ax.set_xscale("log")
                stamp(ax, events)
                if ax.get_legend() is not None:
                    ax.get_legend().remove()
            limits = [ax.get_ylim() for ax in axes[:2]]
            axes[1].sharey(axes[0])
            axes[0].set_ylim(min(a[0] for a in limits), max(a[1] for a in limits))
            all_edges = np.concatenate([data["edges"] for data, _, _ in curves])
            boundaries = np.linspace(all_edges.min() * 0.95, all_edges.max() * 1.05, 41)
            for data, label, color in curves:
                axes[2].stairs(
                    np.histogram(data["edges"], boundaries)[0],
                    boundaries / 1e6,
                    label=label,
                    color=color,
                )
            axes[2].set_xlabel(r"Graph edges [$10^6$]")
            axes[2].set_ylabel("Events")
            stamp(axes[2], events)
            if axes[2].get_legend() is not None:
                axes[2].get_legend().remove()
            handles, labels = axes[2].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", ncol=5)
            fig.suptitle(LABELS[name], y=0.99)
            fig.subplots_adjust(bottom=0.22, top=0.88, wspace=0.3)
            fig.savefig(output / f"{name}.png", dpi=160)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--events", type=int, choices=(100, 1000), required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    specification = json.loads((run / "maps.json").read_text())
    if specification["rms_n"] != 3:
        raise ValueError("This report compares 3RMS and 4RMS")
    ids = json.loads((Path(specification["original"]) / "comparison.json").read_text())[
        "ids"
    ][: args.events]
    samples = []
    for folder in (run, Path(specification["wider_run"])):
        rows = [
            json.loads((folder / "evaluation/events" / f"{i}.json").read_text())
            for i in ids
        ]
        assert [r["event"] for r in rows] == ids and rows[0]["direct_checked"]
        samples.append(rows)
    changes = paired_changes(*samples)
    summaries = {name: aggregate(rows) for name, rows in zip(("rms3", "rms4"), samples)}
    output = run / f"report_{args.events}"
    output.mkdir(exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(
            dict(events=args.events, ids=ids, changes=changes, **summaries), indent=2
        )
    )
    lines = [
        "# Symmetry: 3RMS versus 4RMS",
        "",
        f"Same {args.events:,} validation events for every row. Pooled statistics from 80,000 training events; no retraining. All existing and four new cuts use the stated RMS multiplier, clipped to training extrema.",
        "",
        "The 100-event result is a preliminary estimate from the first 100 entries of the fixed validation manifest. The 1,000-event result includes those same events.",
        "",
        "| Map | 4RMS efficiency [%] | 3RMS efficiency [%] | Change [pp, paired 95% CI] | 4RMS edges/event | 3RMS edges/event | Edge reduction [%] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in summaries["rms3"]["methods"]:
        a, b = [summaries[n]["methods"][method] for n in ("rms3", "rms4")]
        if method == "old_rms4":
            continue
        change = changes[method]
        lo, hi = change["efficiency_change_ci95"]
        label = "Unpooled" if method == "baseline" else LABELS[method]
        lines.append(
            f"| {label} | {b['efficiency']:.5f} | {a['efficiency']:.5f} | {change['efficiency_change_pp']:+.5f} [{lo:+.5f}, {hi:+.5f}] | {b['mean_edges']:,.0f} | {a['mean_edges']:,.0f} | {100*(1-change['edge_ratio']):.2f} |"
        )
    old = summaries["rms4"]["methods"]["old_rms4"]
    reference = summaries["rms4"]["methods"]["baseline"]
    pooled = [
        data
        for name, data in summaries["rms3"]["methods"].items()
        if name not in ("baseline", "old_rms4")
    ]
    if all(
        data["efficiency"] < reference["efficiency"]
        and data["mean_edges"] > reference["mean_edges"]
        for data in pooled
    ):
        lines += [
            "",
            f"On these events, every pooled 3RMS variant has lower aggregate efficiency and more graph edges than unpooled 4RMS ({reference['efficiency']:.5f}%, {reference['mean_edges']:,.0f} edges/event). Uniform 3RMS symmetry pooling therefore does not improve this measured aggregate tradeoff. This does not exclude a benefit from other window settings or selective pooling; those remain untested.",
        ]
    lines += [
        "",
        f"Current-map reference on these events: {old['efficiency']:.5f}% efficiency; {old['mean_edges']:,.0f} edges/event.",
        "",
        "Intervals use 1,000 paired event-bootstrap resamples (seed 42). Profile error bars are marginal binomial Clopper-Pearson 95% intervals and do not model within-event correlations. This is a fixed-window comparison, not a matched-efficiency comparison.",
        "",
        "The original geometry restrictions, feature transformations and diff_dydx expansion limits are unchanged. Saved 3RMS bounds are contained in their 4RMS bounds; only tolerance-level floating-point differences are clipped to the source bounds. The unpooled 3RMS counts reproduce the previous study. Every variant has an independent first-event graph-identity check and event-wise count monotonicity checks against 4RMS.",
        "",
    ]
    for name in ("rotation", "reflection", "combined"):
        for suffix in ("", "_expanded"):
            lines += [f"![{LABELS[name+suffix]}]({name+suffix}.png)", ""]
    (output / "REPORT.md").write_text("\n".join(lines))
    comparison_plots(output, summaries, args.events)
    print(output / "REPORT.md", flush=True)


if __name__ == "__main__":
    main()

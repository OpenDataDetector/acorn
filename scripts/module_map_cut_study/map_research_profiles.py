"""Publish matched 200-event profiles for six frozen module-map candidates."""
import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from atlasify import atlasify
import numpy as np

from .manifest import sha256


ROOT = Path("agent_doc/module_map_research_20261001/confirmation")
DEST = Path.home() / "slides/colliderml_gnn/mm_study_100ev"
CANDIDATES = [
    ("old_rms4", r"Original: 10 cuts, unpooled $4\sigma$", "#222222", "s", "-"),
    ("u4", r"14 cuts, unpooled $4\sigma$", "#888888", "X", "--"),
    ("cap1_shapeu6_dphiu4", "Selected at 99.6%", "#0072B2", "o", "-"),
    ("lowgrid_u4_du5_gu3", "Selected at 99.4%", "#009E73", "^", "-"),
    ("lowgrid_u3_du4_gu4", "Selected at 99.2%", "#E69F00", "D", "-"),
    ("lowgrid_u3_du3_gu3", "Selected at 99.0%", "#CC79A7", "v", "-"),
]
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
    }
)


def summarize(run=ROOT):
    cfg = json.loads((run / "study.json").read_text())
    ids = cfg["ids"]
    assert len(ids) == len(set(ids)) == 200
    assert (run / "evaluation/complete.json").exists()
    files = [run / "evaluation/events" / f"{i}.json" for i in ids]
    rows = [json.loads(p.read_text()) for p in files]
    assert [r["event"] for r in rows] == ids
    assert all(r["baseline_parity"] for r in rows)
    selection = json.loads((run / "selection.json").read_text())
    assert not set(ids) & set(selection["tuning_ids"])
    n = len(rows)
    seed, replicates = 20261001, 4000
    weights = np.random.default_rng(seed).multinomial(
        n, np.full(n, 1 / n), size=replicates
    )
    methods = {}
    max_edges = max(
        r["methods"][name]["edges"] for r in rows for name, *_ in CANDIDATES
    )
    histogram_edges = np.linspace(0, np.ceil(max_edges / 250000) * 250000, 21)
    profile_lows = []
    for name, label, color, marker, linestyle in CANDIDATES:
        values = [r["methods"][name] for r in rows]
        total = np.array([v["target_total"] for v in values])
        kept = np.array([v["target_kept"] for v in values])
        edges = np.array([v["edges"] for v in values])
        np.testing.assert_array_equal(
            total, [r["methods"]["old_rms4"]["target_total"] for r in rows]
        )
        profiles = {}
        for variable in ("eta", "pt"):
            parts = [v["efficiency_profiles"][variable] for v in values]
            bins = np.array(parts[0]["edges"])
            for part in parts:
                np.testing.assert_array_equal(bins, part["edges"])
            num = np.array([p["kept"] for p in parts])
            den = np.array([p["total"] for p in parts])
            np.testing.assert_array_equal(
                den,
                [
                    r["methods"]["old_rms4"]["efficiency_profiles"][variable]["total"]
                    for r in rows
                ],
            )
            # Rebin existing sufficient statistics; never interpolate efficiencies.
            boundaries = (
                list(range(len(bins)))
                if variable == "eta"
                else [0, 2, 4, 6, 8, 10, 12, 14, 16, 20]
            )
            rebinned_num = np.stack(
                [num[:, a:b].sum(axis=1) for a, b in zip(boundaries, boundaries[1:])],
                axis=1,
            )
            rebinned_den = np.stack(
                [den[:, a:b].sum(axis=1) for a, b in zip(boundaries, boundaries[1:])],
                axis=1,
            )
            np.testing.assert_array_equal(num.sum(axis=1), rebinned_num.sum(axis=1))
            np.testing.assert_array_equal(den.sum(axis=1), rebinned_den.sum(axis=1))
            boot_den = weights @ rebinned_den
            assert (boot_den > 0).all()
            interval = np.quantile(
                100 * (weights @ rebinned_num) / boot_den, [0.025, 0.975], axis=0
            )
            profile_lows.extend(interval[0])
            profiles[variable] = dict(
                edges=bins[boundaries].tolist(),
                kept=rebinned_num.sum(axis=0).tolist(),
                total=rebinned_den.sum(axis=0).tolist(),
                contributing_events=(rebinned_den > 0).sum(axis=0).tolist(),
                efficiency=(
                    100 * rebinned_num.sum(axis=0) / rebinned_den.sum(axis=0)
                ).tolist(),
                ci95=interval.T.tolist(),
                target_coverage=float(rebinned_den.sum() / total.sum()),
            )
        counts, _ = np.histogram(edges, histogram_edges)
        assert counts.sum() == n
        assignment = cfg["methods"].get(name)
        methods[name] = dict(
            label=label,
            color=color,
            marker=marker,
            linestyle=linestyle,
            efficiency=float(100 * kept.sum() / total.sum()),
            efficiency_ci95=np.quantile(
                100 * (weights @ kept) / (weights @ total), [0.025, 0.975]
            ).tolist(),
            mean_edges=float(edges.mean()),
            mean_edges_ci95=np.quantile(weights @ edges / n, [0.025, 0.975]).tolist(),
            event_counts=np.column_stack([edges, kept, total]).tolist(),
            histogram_counts=counts.tolist(),
            profiles=profiles,
            recipe=(
                [cfg["option_names"][i] if i >= 0 else "off" for i in assignment]
                if assignment is not None
                else "Original production old-only map"
            ),
        )
    return dict(
        events=n,
        ids=ids,
        methods=methods,
        histogram_edges=histogram_edges.tolist(),
        profile_ylim=[float(np.floor(min(profile_lows) * 2) / 2 - 0.2), 100.8],
        uncertainty=dict(
            type="Pointwise percentile 95% event-bootstrap intervals",
            seed=seed,
            replicates=replicates,
            common_event_resamples=True,
            note="Resampling observed events cannot quantify failures absent from the sample.",
        ),
        sample="200 disjoint confirmation events; candidates selected on fixed100",
        source_sha256={str(p): sha256(p) for p in files},
        plot_code_sha256=sha256(Path(__file__)),
    )


def stamp(ax):
    atlasify(
        "Internal",
        subtext="ColliderML validation, 200 events",
        axes=ax,
        font_size=13,
        label_font_size=11,
        sub_font_size=9,
    )
    ax.grid(alpha=0.16)


def tradeoff(ax, data):
    for name, m in data["methods"].items():
        x, y = m["mean_edges"] / 1e6, m["efficiency"]
        xi, yi = np.array(m["mean_edges_ci95"]) / 1e6, m["efficiency_ci95"]
        ax.errorbar(
            x,
            y,
            xerr=np.maximum(0, [[x - xi[0]], [xi[1] - x]]),
            yerr=np.maximum(0, [[y - yi[0]], [yi[1] - y]]),
            fmt=m["marker"],
            color=m["color"],
            label=m["label"],
            markersize=7,
            capsize=3,
        )
    ax.set_xlabel("Mean edges/event [million]")
    ax.set_ylabel("Target-edge efficiency [%]")
    ax.set_title("95% event-bootstrap intervals", loc="right", fontsize=10)
    stamp(ax)
    ax.set_ylim(98.9, 100.02)
    ax.set_xlim(0.87, 2.35)
    ax.legend(loc="lower right", frameon=False)


def profile(ax, data, variable, legend=True):
    for m in data["methods"].values():
        p = m["profiles"][variable]
        edges, y, ci = (np.array(p[k]) for k in ("edges", "efficiency", "ci95"))
        ax.errorbar(
            (edges[1:] + edges[:-1]) / 2,
            y,
            xerr=np.diff(edges) / 2,
            yerr=np.maximum(0, np.stack([y - ci[:, 0], ci[:, 1] - y])),
            fmt="none",
            color=m["color"],
            alpha=0.85,
            elinewidth=1.05,
            label=m["label"],
        )
    ax.set_xlabel(r"$\eta$" if variable == "eta" else r"$p_T$ [GeV]")
    ax.set_ylabel("Target-edge efficiency [%]")
    ax.set_title("95% event-bootstrap intervals", loc="right", fontsize=10)
    if variable == "pt":
        ax.set_xscale("log")
    ax.set_xlim(edges[0], edges[-1])
    stamp(ax)
    ax.set_ylim(*data["profile_ylim"])
    if legend:
        ax.legend(loc="lower left", frameon=False)
    elif ax.get_legend() is not None:
        ax.get_legend().remove()


def graph_histogram(ax, data, legend=True):
    for m in data["methods"].values():
        ax.stairs(
            m["histogram_counts"],
            np.array(data["histogram_edges"]) / 1e6,
            label=m["label"],
            color=m["color"],
            linestyle=m["linestyle"],
            linewidth=1.7,
        )
    ax.set_xlabel("Edges/event [million]")
    ax.set_ylabel("Events / bin")
    stamp(ax)
    ax.set_ylim(
        0, 1.45 * max(max(m["histogram_counts"]) for m in data["methods"].values())
    )
    if legend:
        ax.legend(loc="upper right", frameon=False, fontsize=8)
    elif ax.get_legend() is not None:
        ax.get_legend().remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    data = summarize(args.run)
    stamp_utc = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    args.output.mkdir(parents=True, exist_ok=True)
    data["updated_utc"] = stamp_utc
    for suffix in (stamp_utc, "latest"):
        (args.output / f"module_map_profiles_200ev_{suffix}.json").write_text(
            json.dumps(data, indent=2)
        )
    for name, draw in (
        ("tradeoff", tradeoff),
        ("eff_eta", lambda ax, d: profile(ax, d, "eta")),
        ("eff_pt", lambda ax, d: profile(ax, d, "pt")),
        ("nedges", graph_histogram),
    ):
        fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
        draw(ax, data)
        for ext in ("pdf", "png", "svg"):
            path = args.output / f"module_map_200ev_{name}_{stamp_utc}.{ext}"
            fig.savefig(path, dpi=180)
            shutil.copy2(path, args.output / f"module_map_200ev_{name}_latest.{ext}")
        plt.close(fig)
    table = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{m['efficiency']:.6f}</td>"
        f"<td>{m['mean_edges']:,.0f}</td></tr>"
        for name, m in data["methods"].items()
    )
    panels = "".join(
        f'<h2>{title}</h2><p><a href="module_map_200ev_{name}_latest.pdf">PDF</a>'
        f' · <a href="module_map_200ev_{name}_latest.svg">SVG</a></p>'
        f'<img src="module_map_200ev_{name}_latest.png" alt="{title}">'
        for name, title in (
            ("tradeoff", "Efficiency and graph size"),
            ("eff_eta", "Efficiency versus eta"),
            ("eff_pt", "Efficiency versus transverse momentum"),
            ("nedges", "Graph-size distribution"),
        )
    )
    (args.output / "profiles_200ev.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Module maps: 200 events</title>'
        "<style>body{font:16px system-ui;max-width:1100px;margin:30px auto;}"
        "img{max-width:100%}td,th{padding:6px;text-align:left}</style>"
        "<h1>Module-map comparison: 200 events</h1>"
        '<p><a href="module_map_comparison_200ev_latest.pdf">Three-slide deck</a>'
        ' · <a href="module_map_profiles_200ev_latest.json">Data and provenance</a></p>'
        "<p>All six candidates use the same 200 confirmation events. Working-point "
        "labels refer to selection on the separate 100-event sample. Efficiencies "
        "are target-edge efficiencies; sigma denotes standard deviation. The "
        "original map uses ten cuts; the other five use all fourteen.</p>"
        "<p>Error bars are pointwise 95% intervals from 4,000 whole-event bootstrap "
        "resamples. Momentum bins are merged using their counts, with a final "
        "39.81–100 GeV bin. Every graph-size histogram contains 200 events with "
        "identical bin edges. The four-new-cut triplet filter is included.</p>"
        "<table><tr><th>Configuration</th><th>Measured efficiency [%]</th>"
        f"<th>Mean edges/event</th></tr>{table}</table>{panels}"
    )
    print(args.output / "module_map_profiles_200ev_latest.json")


if __name__ == "__main__":
    main()

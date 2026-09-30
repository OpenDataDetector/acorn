"""Plot pooled spatial graph retention without turning empty bins into zeros."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
import numpy as np
from atlasify import atlasify

from .spatial_cuts import retention_ratio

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
LABELS = {
    "0": "New existing cuts only",
    "1": r"Circle $d_0$",
    "2": "Circle curvature",
    "4": "Doublet curvature difference",
    "8": "Longitudinal residual",
    "10": "Circle curvature + longitudinal residual",
    "15": "All four new cuts",
    "old_rms4": "Old/current 4 RMS",
}
MINIMUM = 100


def read(path):
    with np.load(path) as data:
        return {key: data[key].copy() for key in data.files}


def setup(ax, data, title, events):
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("r [mm]")
    ax.set_title(title, fontsize=11, pad=42)
    position = ax.get_position()
    ax.set_position(
        [position.x0, position.y0 + 0.015, position.width, position.height - 0.07]
    )
    atlasify(
        "Internal",
        subtext=f"ColliderML, {events:,} validation events",
        axes=ax,
        outside=True,
        enlarge=1.3,
        font_size=13,
        label_font_size=11,
        sub_font_size=9,
    )
    occupied = data["graph"].sum(axis=0) > 0
    r_indices, z_indices = np.nonzero(occupied)
    ax.set_xlim(
        data["z_edges"][max(0, z_indices.min() - 1)],
        data["z_edges"][min(len(data["z_edges"]) - 1, z_indices.max() + 2)],
    )
    ax.set_ylim(0, data["r_edges"][min(len(data["r_edges"]) - 1, r_indices.max() + 2)])


def heatmap(ax, data, subset, reference="0", events=1000):
    methods = list(data["methods"])
    numerator = data["graph"][methods.index(str(subset))]
    denominator = data["graph"][methods.index(reference)]
    values = retention_ratio(numerator, denominator, minimum=MINIMUM)
    cmap = plt.get_cmap("viridis" if reference == "0" else "RdBu_r").copy()
    cmap.set_bad(".88")
    norm = (
        matplotlib.colors.Normalize(0, 1)
        if reference == "0"
        else TwoSlopeNorm(vmin=0, vcenter=1, vmax=2)
    )
    mesh = ax.pcolormesh(
        data["z_edges"],
        data["r_edges"],
        values,
        cmap=cmap,
        norm=norm,
        shading="flat",
        rasterized=True,
    )
    title = LABELS[str(subset)] + "\nReference: " + LABELS[reference]
    setup(ax, data, title, events)
    maximum = values.max() if values.count() else 0
    colorbar = ax.figure.colorbar(
        mesh,
        ax=ax,
        pad=0.02,
        extend="max" if reference != "0" and maximum > 2 else "neither",
    )
    colorbar.set_label(r"$N_{\mathrm{new}}/N_{\mathrm{reference}}$")
    return values


def occupancy(ax, data, reference="0", events=1000):
    counts = data["graph"][list(data["methods"]).index(reference)]
    values = np.ma.masked_less(counts, 1)
    cmap = plt.get_cmap("cividis").copy()
    cmap.set_bad(".88")
    mesh = ax.pcolormesh(
        data["z_edges"],
        data["r_edges"],
        values,
        cmap=cmap,
        norm=LogNorm(vmin=1, vmax=max(2, counts.max())),
        shading="flat",
        rasterized=True,
    )
    setup(ax, data, "Edge midpoint counts\n" + LABELS[reference], events)
    ax.figure.colorbar(mesh, ax=ax, pad=0.02, label="Edges / bin")


def definitions(ax):
    from .cut_math_plots import table

    table(
        ax,
        [
            ["Edge location", r"$r_e=(r_i+r_j)/2,\quad z_e=(z_i+z_j)/2$"],
            [
                "Counting",
                "One entry per directed graph edge after the union of surviving triplets",
            ],
            ["Bin size", "20 mm in r; 50 mm in z; signed z retained"],
            [
                "Ratio",
                r"$\rho_{rz}=\sum_{\mathrm{events}}N_{\mathrm{new},rz}/\sum_{\mathrm{events}}N_{\mathrm{reference},rz}$",
            ],
            [
                "Cut-isolation reference",
                "New existing 4 RMS cuts only; lower ratio means stronger rejection",
            ],
            [
                "Old-map comparison",
                "All four new cuts / old-current 4 RMS; ratios above 1 are allowed",
            ],
            [
                "Grey graph-retention bins",
                f"Fewer than {MINIMUM} reference edges, including empty bins",
            ],
            [
                "Efficiency ratio",
                r"$\epsilon_{\mathrm{new}}/\epsilon_{\mathrm{current}}=N^{\mathrm{target}}_{\mathrm{new}}/N^{\mathrm{target}}_{\mathrm{current}}$ (common truth denominator)",
            ],
            [
                "Grey efficiency bins",
                f"Fewer than {MINIMUM} target truth edges, or zero current-map efficiency",
            ],
            [
                "Efficiency interpretation",
                "1 = equal efficiency; below 1 = loss; above 1 = gain (scale 0.95–1.05, overflows shown)",
            ],
            [
                "Validation",
                "1,000 events; every spatial sum checked against the published graph totals",
            ],
        ],
        ["Quantity", "Definition"],
        [0.23, 0.77],
        fontsize=11,
        scale=2.4,
    )


def standalone(data, output, events=1000):
    output.mkdir(parents=True, exist_ok=True)
    for subset, reference in [
        ("1", "0"),
        ("2", "0"),
        ("4", "0"),
        ("8", "0"),
        ("10", "0"),
        ("15", "0"),
        ("15", "old_rms4"),
    ]:
        fig, ax = plt.subplots(figsize=(12, 6.5))
        heatmap(ax, data, subset, reference, events)
        for extension in ("png", "svg"):
            fig.savefig(
                output / f"ratio_{subset}_over_{reference}.{extension}", dpi=160
            )
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 6.5))
    occupancy(ax, data, events=events)
    for extension in ("png", "svg"):
        fig.savefig(output / f"occupancy.{extension}", dpi=160)
    plt.close(fig)

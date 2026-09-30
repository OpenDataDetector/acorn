"""Subset matrices and geometric definitions of the native triplet cuts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from atlasify import atlasify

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

CUT_LABELS = [
    r"Circle $d_0$",
    "Circle curvature",
    "Doublet curvature difference",
    "Longitudinal residual",
]


def matrix_subsets():
    return np.arange(4)[:, None] | (np.arange(4)[None, :] << 2)


def combination_matrix(ax, summary):
    indices = matrix_subsets()
    reduction = np.array(
        [
            [100 * summary["subsets"][str(i)]["graph_reduction"]["value"] for i in row]
            for row in indices
        ]
    )
    loss = np.array(
        [
            [100 * summary["subsets"][str(i)]["efficiency_loss"]["value"] for i in row]
            for row in indices
        ]
    )
    mesh = ax.imshow(
        reduction, cmap="Blues", vmin=0, vmax=max(1, reduction.max()), aspect="auto"
    )
    for row in range(4):
        for column in range(4):
            ax.text(
                column,
                row,
                f"{loss[row,column]:.4f} / {reduction[row,column]:.2f}",
                ha="center",
                va="center",
                fontsize=13,
                color="white"
                if reduction[row, column] > 0.57 * max(1, reduction.max())
                else "black",
            )
    ax.set_xticks(
        range(4), ["Neither", "Curvature\ndifference", "Longitudinal\nresidual", "Both"]
    )
    ax.set_yticks(range(4), ["Neither", r"Circle $d_0$", "Circle curvature", "Both"])
    ax.set_xlabel("Additional cuts")
    ax.set_ylabel("Additional cuts")
    for boundary in np.arange(-0.5, 4, 1):
        ax.axvline(boundary, color="white", linewidth=2)
        ax.axhline(boundary, color="white", linewidth=2)
    ax.set_position([0.15, 0.16, 0.76, 0.61])
    ax.set_title(
        "Efficiency loss [percentage points] / graph-size reduction [%]", pad=44
    )
    atlasify(
        "Internal",
        subtext=f"ColliderML, {summary['events']:,} validation events",
        axes=ax,
        outside=True,
        enlarge=1.3,
        font_size=13,
        label_font_size=11,
        sub_font_size=9,
    )
    # Restore the cell extent after atlasify's generic axis expansion.
    ax.set_ylim(3.5, -0.5)
    ax.minorticks_off()
    ax.tick_params(which="both", length=0)
    ax.figure.colorbar(mesh, ax=ax, label="Graph-size reduction [%]", pad=0.025)


def cut_effect_table(ax, summary):
    ax.axis("off")
    rows = []
    for bit, (name, label) in enumerate(zip(summary["cut_order"], CUT_LABELS)):
        single = summary["subsets"][str(1 << bit)]
        marginal = summary["leave_one_out"][name]
        rows.append(
            [
                label,
                f"{100*single['efficiency_loss']['value']:.4f}",
                f"{100*single['graph_reduction']['value']:.2f}",
                f"{100*marginal['efficiency_cost']['value']:.4f}",
                f"{100*marginal['graph_reduction']['value']:.2f}",
            ]
        )
    table = ax.table(
        cellText=rows,
        colLabels=[
            "Cut",
            "Alone: loss\n[percentage points]",
            "Alone: reduction\n[%]",
            "With other 3: loss\n[percentage points]",
            "With other 3: reduction\n[%]",
        ],
        colWidths=[0.26, 0.185, 0.185, 0.185, 0.185],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 3.1)


def reference_table(ax, summary):
    ax.axis("off")
    rows = []
    for label, key in [
        ("New existing cuts only / old 4 RMS", "existing_only_vs_old"),
        ("New existing + all 4 / old 4 RMS", "all_four_vs_old"),
    ]:
        result = summary[key]
        rows.append(
            [
                label,
                f"{100*result['edge_efficiency']['value']:.4f}",
                f"{100*result['efficiency_loss']['value']:.4f}",
                f"{100*result['graph_reduction']['value']:.2f}",
            ]
        )
    result = summary["subsets"]["15"]
    rows.append(
        [
            "New existing + all 4 / new existing only",
            f"{100*result['edge_efficiency']['value']:.4f}",
            f"{100*result['efficiency_loss']['value']:.4f}",
            f"{100*result['graph_reduction']['value']:.2f}",
        ]
    )
    table = ax.table(
        cellText=rows,
        colLabels=[
            "Selection / reference",
            "Edge efficiency [%]",
            "Loss [percentage points]",
            "Graph reduction [%]",
        ],
        colWidths=[0.46, 0.18, 0.18, 0.18],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 3)


def circle_example():
    centre, radius = np.array([0.0, 300.0]), 260.0
    angles = np.deg2rad([-68.0, -40.0, -15.0])
    points = centre + radius * np.column_stack((np.cos(angles), np.sin(angles)))
    return centre, radius, angles, points


def mark_hits(ax, points):
    ax.scatter(points[:, 0], points[:, 1], color="black", s=28, zorder=5)
    for i, point in enumerate(points):
        ax.annotate(f"$P_{i+1}$", point, xytext=(7, 3), textcoords="offset points")
    ax.scatter([0], [0], marker="*", color="black", s=80, zorder=5)
    ax.annotate("Beamspot O", (0, 0), xytext=(-4, -19), textcoords="offset points")


def transverse_axes(ax):
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.spines[["top", "right"]].set_visible(False)


def circle_sketch(ax, observable):
    centre, radius, angles, points = circle_example()
    ax.add_patch(Circle(centre, radius, fill=False, color="C0", linewidth=1.5))
    trajectory = np.linspace(angles[0] - 0.1, angles[-1] + 0.1, 150)
    curve = centre + radius * np.column_stack((np.cos(trajectory), np.sin(trajectory)))
    ax.plot(curve[:, 0], curve[:, 1], color="C0", linewidth=3)
    ax.annotate(
        "", curve[-1], curve[-12], arrowprops=dict(arrowstyle="->", color="C0", lw=2)
    )
    mark_hits(ax, points)
    ax.plot(*centre, marker="+", color="0.3")
    ax.annotate("C", centre, xytext=(-17, 0), textcoords="offset points")
    ax.set_xlim(-330, 360)
    ax.set_ylim(-70, 625)
    if observable == "d0":
        closest = np.array([0.0, 40.0])
        ax.plot([0, 0], [0, 300], ls="--", color="0.6")
        ax.annotate(
            "", closest, (0, 0), arrowprops=dict(arrowstyle="<->", color="C3", lw=2)
        )
        ax.annotate(
            r"$|d_0|$",
            (0, 20),
            xytext=(-43, -1),
            textcoords="offset points",
            color="C3",
        )
        ax.annotate("", (0, 40), centre, arrowprops=dict(arrowstyle="<->", color="C0"))
        ax.text(10, 185, "R", color="C0")
        ax.set_title(
            r"Signed circle impact parameter: $d_0=\mathrm{sign}(\kappa)(R-|C|)$"
        )
    else:
        ax.annotate(
            "", points[1], centre, arrowprops=dict(arrowstyle="<->", color="C0", lw=1.5)
        )
        ax.text(75, 250, "R", color="C0")
        ax.set_title(r"Signed circle curvature: $\kappa=\pm 1/R$")
    transverse_axes(ax)


def circumcircle(points):
    first, second, third = np.asarray(points)
    matrix = 2 * np.stack((second - first, third - first))
    centre = np.linalg.solve(
        matrix,
        np.array([second @ second - first @ first, third @ third - first @ first]),
    )
    return centre, np.linalg.norm(first - centre)


def beamspot_sketch(ax):
    _, _, _, points = circle_example()
    origin = np.zeros(2)
    for i, color in enumerate(("C1", "C2")):
        fitted = np.stack((origin, points[i], points[i + 1]))
        centre, radius = circumcircle(fitted)
        angle = np.arctan2(fitted[:, 1] - centre[1], fitted[:, 0] - centre[0])
        span = (angle[-1] - angle[0] + np.pi) % (2 * np.pi) - np.pi
        samples = angle[0] + np.linspace(0, span, 150)
        curve = centre + radius * np.column_stack((np.cos(samples), np.sin(samples)))
        ax.plot(
            curve[:, 0],
            curve[:, 1],
            color=color,
            lw=2,
            label=rf"$\kappa_{{{i+1}{i+2}}}$: circle through O, $P_{i+1}$, $P_{i+2}$",
        )
    mark_hits(ax, points)
    ax.set_xlim(-45, 335)
    ax.set_ylim(-40, 320)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(
        r"Beamspot-doublet curvature difference: $\Delta\kappa=\kappa_{12}-\kappa_{23}$"
    )
    transverse_axes(ax)


def longitudinal_sketch(ax):
    _, radius, angles, _ = circle_example()
    s = radius * (angles - angles[0])
    z = np.array([30.0, 103.0, 130.0])
    predicted = z[0] + s[1] / s[2] * (z[2] - z[0])
    ax.plot([s[0], s[2]], [z[0], z[2]], color="C0", label="Constant longitudinal slope")
    ax.scatter(s, z, color="black", s=30, zorder=5)
    for i in range(3):
        ax.annotate(
            f"$P_{i+1}$", (s[i], z[i]), xytext=(6, 8), textcoords="offset points"
        )
    ax.plot([s[1], s[1]], [12, predicted], color="0.6", ls="--")
    ax.scatter([s[1]], [predicted], facecolor="white", edgecolor="C0", zorder=5)
    ax.annotate(
        "",
        (s[1], z[1]),
        (s[1], predicted),
        arrowprops=dict(arrowstyle="<->", color="C3", lw=2),
    )
    ax.text(s[1] + 9, (z[1] + predicted) / 2, r"$\delta z$", color="C3")
    for left, right, label in [(s[0], s[1], r"$s_{12}$"), (s[1], s[2], r"$s_{23}$")]:
        ax.annotate(
            "", (right, 12), (left, 12), arrowprops=dict(arrowstyle="<->", color="0.4")
        )
        ax.text((left + right) / 2, 16, label, ha="center")
    ax.set_xlim(-20, s[2] + 30)
    ax.set_ylim(0, 160)
    ax.set_xlabel("Transverse arc length from first hit [mm]")
    ax.set_ylabel("z [mm]")
    ax.set_title(
        r"Longitudinal residual: $\delta z=z_2-[z_1+\frac{s_{12}}{s_{12}+s_{23}}(z_3-z_1)]$"
    )
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)


def standalone(summary, output):
    output.mkdir(parents=True, exist_ok=True)
    panels = {
        "combination_matrix": lambda ax: combination_matrix(ax, summary),
        "cut_effects": lambda ax: cut_effect_table(ax, summary),
        "references": lambda ax: reference_table(ax, summary),
        "geometry_d0": lambda ax: circle_sketch(ax, "d0"),
        "geometry_curvature": lambda ax: circle_sketch(ax, "curvature"),
        "geometry_doublet_curvature": beamspot_sketch,
        "geometry_longitudinal": longitudinal_sketch,
    }
    for name, draw in panels.items():
        fig, ax = plt.subplots(figsize=(11, 7))
        draw(ax)
        fig.tight_layout()
        for extension in ("png", "svg"):
            fig.savefig(output / f"{name}.{extension}", dpi=150)
        plt.close(fig)

"""Paired equations and geometric illustrations for module-map cuts."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Arc

from .combination_plots import circle_sketch, circumcircle, transverse_axes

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


def equations(ax, lines, unit):
    ax.axis("off")
    top = 0.68 + 0.025 * (len(lines) - 2)
    for index, line in enumerate(lines):
        ax.text(
            0.03,
            top - 0.105 * index,
            line,
            fontsize=22 if index == 0 else 17,
            va="center",
            transform=ax.transAxes,
        )
    bottom = top - 0.105 * (len(lines) - 1)
    ax.text(
        0.03, bottom - 0.085, unit, fontsize=12, color="0.3", transform=ax.transAxes
    )
    ax.text(
        0.03,
        bottom - 0.15,
        r"$L_{M,v}\leq v\leq U_{M,v}$  (per module triplet)",
        fontsize=15,
        transform=ax.transAxes,
    )


def hits(ax, points, beamspot=False):
    ax.scatter(*np.asarray(points).T, color="black", s=36, zorder=5)
    for i, point in enumerate(points, 1):
        ax.annotate(rf"$P_{i}$", point, xytext=(7, 6), textcoords="offset points")
    if beamspot:
        ax.scatter(0, 0, marker="*", color="black", s=85, zorder=5)
        ax.annotate("Beamspot", (0, 0), xytext=(8, -19), textcoords="offset points")


def circle_geometry(ax, observable):
    circle_sketch(ax, observable)
    for label in list(ax.texts):
        if label.get_text() == "Beamspot O":
            if observable == "curvature":
                label.remove()
            else:
                label.set_text("Beamspot")
    if observable == "curvature":
        ax.collections[-1].remove()
    ax.set_title("Transverse circle through three hits (schematic)")


def doublet_geometry(ax):
    points = np.array([[120.0, 25.0], [220.0, 145.0], [120.0, 295.0]])
    for i, color in enumerate(("C1", "C2")):
        fitted = np.vstack(([0.0, 0.0], points[i : i + 2]))
        centre, radius = circumcircle(fitted)
        ax.add_patch(Circle(centre, radius, fill=False, ec=color, alpha=0.4, ls="--"))
        angle = np.unwrap(
            np.arctan2(fitted[:, 1] - centre[1], fitted[:, 0] - centre[0])
        )
        theta = np.linspace(angle[0], angle[-1], 300)
        curve = centre + radius * np.column_stack((np.cos(theta), np.sin(theta)))
        ax.plot(
            *curve.T,
            color=color,
            lw=3,
            label=rf"Circle through beamspot, $P_{i+1}, P_{i+2}$",
        )
        ax.plot(*centre, marker="+", color=color)
        ax.plot([centre[0], points[i, 0]], [centre[1], points[i, 1]], color=color, lw=1)
        midpoint = (centre + points[i]) / 2
        ax.annotate(
            rf"$R_{i+1}{i+2}$",
            midpoint,
            xytext=(-20, 5),
            textcoords="offset points",
            color=color,
        )
    hits(ax, points, beamspot=True)
    ax.set_xlim(-165, 285)
    ax.set_ylim(-40, 370)
    transverse_axes(ax)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Two circles constrained to the beamspot (schematic)")


def longitudinal_geometry(ax):
    position = ax.get_position()
    fig = ax.figure
    ax.remove()
    ax = fig.add_axes(position, projection="3d")
    theta = np.array([-0.95, 0.05, 1.05])
    radius = 120.0
    sampled = np.linspace(theta[0], theta[-1], 250)
    z = 45 + 85 * (sampled - theta[0]) / (theta[-1] - theta[0])
    ax.plot(
        radius * np.cos(sampled),
        radius * np.sin(sampled),
        z,
        color="C0",
        lw=3,
        label="Helix through $P_1$ and $P_3$",
    )
    xyz = np.column_stack(
        (radius * np.cos(theta), radius * np.sin(theta), [45, 132, 130])
    )
    prediction = 87.5
    ax.scatter(*xyz.T, color="black", s=36, depthshade=False)
    for i, point in enumerate(xyz, 1):
        ax.text(*(point + [0, 4, 6]), rf"$P_{i}$", fontsize=13)
    x, y = xyz[1, :2]
    ax.scatter(
        x, y, prediction, facecolor="white", edgecolor="C0", s=45, depthshade=False
    )
    ax.plot([x, x], [y, y], [prediction, xyz[1, 2]], color="C3", lw=3)
    ax.text(x + 5, y, 109, r"$\delta z$", color="C3", fontsize=16)
    ax.text(x + 3, y, prediction - 10, r"$\widehat{P}_2$", color="C0", fontsize=14)
    for i, color in enumerate(("C1", "C2")):
        arc = np.linspace(theta[i], theta[i + 1], 100)
        ax.plot(
            radius * np.cos(arc),
            radius * np.sin(arc),
            np.zeros_like(arc),
            color=color,
            lw=3,
        )
        mid = (theta[i] + theta[i + 1]) / 2
        ax.text(
            130 * np.cos(mid),
            130 * np.sin(mid),
            4,
            rf"$s_{i+1}{i+2}$",
            color=color,
            fontsize=14,
        )
    for point in xyz:
        ax.plot(
            [point[0]] * 2, [point[1]] * 2, [0, point[2]], color=".65", ls=":", lw=1
        )
    ax.set(xlabel="x [mm]", ylabel="y [mm]", zlabel="z [mm]", zlim=(0, 155))
    ax.set_box_aspect((1, 1.5, 1.3))
    ax.view_init(elev=23, azim=25)
    ax.set_title("Middle-hit displacement from a helix (schematic)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False


NEW_CUTS = [
    (
        r"Circle impact parameter $d_0$",
        [
            r"$d_0=\operatorname{sign}(\kappa)\,(R-|\mathbf{C}|)$",
            r"$\kappa=\pm1/R:\ \mathrm{signed\ circle\ curvature}$",
            r"$\mathbf{C}:\ \mathrm{circle\ centre},\quad R:\ \mathrm{radius}$",
            r"$|d_0|:\ \mathrm{closest\ transverse\ approach}$",
        ],
        "Signed distance [mm]",
        lambda ax: circle_geometry(ax, "d0"),
    ),
    (
        "Circle curvature",
        [
            r"$\kappa=\frac{2(a_xc_y-a_yc_x)}{\ell_{12}\ell_{23}\ell_{13}}=\pm\frac{1}{R}$",
            r"$\mathbf{a}=\mathbf{p}_2-\mathbf{p}_1,\quad \mathbf{c}=\mathbf{p}_3-\mathbf{p}_1$",
            r"$\ell_{ij}=|\mathbf{p}_j-\mathbf{p}_i|$",
            r"$\mathbf{p}_i=(x_i,y_i),\quad R:\ \mathrm{circle\ radius}$",
        ],
        r"Signed inverse radius [mm$^{-1}$]",
        lambda ax: circle_geometry(ax, "curvature"),
    ),
    (
        "Beamspot-doublet curvature difference",
        [
            r"$\Delta\kappa=\kappa^{\mathrm{BS}}_{12}-\kappa^{\mathrm{BS}}_{23}$",
            r"$\kappa^{\mathrm{BS}}_{ij}=\frac{2(x_i y_j-y_i x_j)}{r_i r_j\ell_{ij}}$",
            r"$r_i=\sqrt{x_i^2+y_i^2},\quad \ell_{ij}=|\mathbf{p}_j-\mathbf{p}_i|$",
            r"$\mathrm{BS}:\ \mathrm{beamspot}\ (x,y)=(0,0)$",
        ],
        r"Signed curvature difference [mm$^{-1}$]",
        doublet_geometry,
    ),
    (
        "Longitudinal residual",
        [
            r"$\delta z=z_2-\widehat{z}_2$",
            r"$\widehat{z}_2=z_1+\frac{s_{12}}{s_{12}+s_{23}}(z_3-z_1)$",
            r"$s_{ij}=R\,\Delta\alpha_{ij}$",
            r"$\Delta\alpha_{ij}:\ \mathrm{directed\ transverse\ angle}$",
        ],
        "Middle-hit longitudinal displacement [mm]",
        longitudinal_geometry,
    ),
]


def existing_geometry(ax, kind):
    if kind in ("z0", "dzdr"):
        points = np.array([[100, 70], [220, 145], [330, 170]])
        ax.plot(*points[:2].T, color="C0", lw=3)
        if kind == "z0":
            intercept = 70 - 100 * 75 / 120
            ax.plot([0, 100], [intercept, 70], color="C0", ls="--")
            ax.scatter(0, intercept, color="C3")
            ax.annotate(
                r"$z_0$",
                (0, intercept),
                xytext=(8, 9),
                textcoords="offset points",
                color="C3",
            )
            points = points[:2]
        else:
            ax.plot(*points[1:].T, color="C1", lw=3)
        ax.set(xlabel="r [mm]", ylabel="z [mm]", xlim=(-15, 360), ylim=(-15, 210))
    elif kind in ("phi", "phislope"):
        angles = np.deg2rad([20, 60])
        points = np.array([110, 230])[:, None] * np.column_stack(
            (np.cos(angles), np.sin(angles))
        )
        for point, color in zip(points, ("C0", "C1")):
            ax.plot([0, point[0]], [0, point[1]], color=color, ls="--")
        ax.plot(*points.T, color="black", lw=2)
        ax.add_patch(Arc((0, 0), 100, 100, theta1=20, theta2=60, color="C3", lw=2))
        ax.text(52, 37, r"$\Delta\phi$", color="C3")
        for i, point in enumerate(points):
            ax.text(*(point * 0.6), rf"$r_{i+1}$", color=f"C{i}")
        ax.set(
            xlabel="x [mm]",
            ylabel="y [mm]",
            xlim=(-20, 200),
            ylim=(-20, 250),
            aspect="equal",
        )
    elif kind == "eta":
        points = np.array([[150, 110], [280, 120]])
        for i, point in enumerate(points):
            ax.plot([0, point[0]], [0, point[1]], color=f"C{i}", lw=2)
            angle = np.rad2deg(np.arctan2(point[1], point[0]))
            ax.add_patch(
                Arc(
                    (0, 0),
                    90 + i * 35,
                    90 + i * 35,
                    theta1=0,
                    theta2=angle,
                    color=f"C{i}",
                )
            )
            ax.text(65 + i * 40, 35 - i * 20, rf"$\theta_{i+1}$", color=f"C{i}")
        ax.set(
            xlabel="z [mm]",
            ylabel="r [mm]",
            xlim=(0, 320),
            ylim=(0, 170),
            aspect="equal",
        )
    else:
        points = np.array([[60, 35], [160, 125], [290, 180]])
        ax.plot(*points[:2].T, color="C0", lw=3)
        ax.plot(*points[1:].T, color="C1", lw=3)
        ax.set(xlabel="x [mm]", ylabel="y [mm]", xlim=(0, 330), ylim=(0, 220))
    hits(ax, points)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Measured-hit geometry (schematic)")


EXISTING_CUTS = [
    (
        r"Existing cut: doublet $z_0$",
        "z0",
        [r"$z_{0,ij}=z_i-r_i\frac{z_j-z_i}{r_j-r_i}$", r"$ij\in\{12,23\}$"],
        "Beamline intercept [mm]",
    ),
    (
        r"Existing cut: $\Delta\phi$",
        "phi",
        [
            r"$\Delta\phi_{ij}=\operatorname{wrap}_{[-\pi,\pi]}(\phi_j-\phi_i)$",
            r"$\phi_i=\operatorname{atan2}(y_i,x_i)$",
            r"$ij\in\{12,23\}$",
        ],
        "Azimuthal separation [rad]",
    ),
    (
        "Existing cut: azimuthal slope",
        "phislope",
        [
            r"$\mathrm{phiSlope}_{ij}=\frac{\Delta\phi_{ij}}{r_j-r_i}$",
            r"$\Delta\phi_{ij}=\operatorname{wrap}_{[-\pi,\pi]}(\phi_j-\phi_i)$",
            r"$ij\in\{12,23\}$",
        ],
        "Azimuthal slope [rad/mm]",
    ),
    (
        r"Existing cut: $\Delta\eta$",
        "eta",
        [
            r"$\Delta\eta_{ij}=\eta_j-\eta_i$",
            r"$\eta_i=-\ln\tan(\theta_i/2)$",
            r"$\theta_i=\operatorname{atan2}(r_i,z_i)$",
        ],
        "Hit pseudorapidity difference [1]",
    ),
    (
        "Existing cut: transverse slope difference",
        "dydx",
        [r"$\mathrm{diff\_dydx}=m_{12}-m_{23}$", r"$m_{ij}=\frac{y_j-y_i}{x_j-x_i}$"],
        "Transverse slope difference [1]",
    ),
    (
        "Existing cut: longitudinal slope difference",
        "dzdr",
        [r"$\mathrm{diff\_dzdr}=m_{12}-m_{23}$", r"$m_{ij}=\frac{z_j-z_i}{r_j-r_i}$"],
        "Longitudinal slope difference [1]",
    ),
]

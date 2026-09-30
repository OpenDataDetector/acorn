"""Slide tables documenting the implemented module-map cut coordinates."""

import matplotlib.pyplot as plt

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


def table(ax, rows, headings, widths, fontsize=12, scale=3.0):
    ax.axis("off")
    artist = ax.table(
        cellText=rows,
        colLabels=headings,
        colWidths=widths,
        loc="center",
        cellLoc="left",
    )
    artist.auto_set_font_size(False)
    artist.set_fontsize(fontsize)
    for row_index, row in enumerate(rows, start=1):
        if "$" in row[1]:
            artist[row_index, 1].get_text().set_fontsize(16)
    artist.scale(1, scale)


def coordinates(ax):
    table(
        ax,
        [
            [
                "Hit coordinates",
                r"$P_i=(x_i,y_i,z_i),\quad \mathbf{p}_i=(x_i,y_i),\quad i=1,2,3$",
            ],
            [
                "Radius and azimuth",
                r"$r_i=\sqrt{x_i^2+y_i^2},\quad \phi_i=\operatorname{atan2}(y_i,x_i)$",
            ],
            [
                "Hit pseudorapidity",
                r"$t_i=z_i/\sqrt{r_i^2+z_i^2},\quad \eta_i=\frac{1}{2}\ln\!\left(\frac{1+t_i}{1-t_i}\right)$",
            ],
            ["Differences", r"$\Delta q_{ij}=q_j-q_i,\quad ij\in\{12,23\}$"],
            [
                "Transverse chords",
                r"$\mathbf{a}=\mathbf{p}_2-\mathbf{p}_1,\quad \mathbf{b}=\mathbf{p}_3-\mathbf{p}_2,\quad \mathbf{c}=\mathbf{p}_3-\mathbf{p}_1$",
            ],
            [
                "Lengths and orientation",
                r"$\ell_{12}=|\mathbf{a}|,\quad \ell_{23}=|\mathbf{b}|,\quad \ell_{13}=|\mathbf{c}|,\quad D=a_xc_y-a_yc_x$",
            ],
            [
                "Units and origin",
                "Lengths in mm; angles in radians; beamspot O = (0,0) in the transverse plane",
            ],
        ],
        ["Quantity", "Definition"],
        [0.25, 0.75],
        fontsize=12,
        scale=3.1,
    )


def existing_doublets(ax):
    table(
        ax,
        [
            [
                r"$z_{0,ij}$",
                r"$z_i-r_i\,\frac{\Delta z_{ij}}{\Delta r_{ij}}$",
                "mm",
                "1 division; multiply/subtract",
            ],
            [
                r"$\Delta\phi_{ij}$",
                r"$\operatorname{wrap}_{[-\pi,\pi]}(\phi_j-\phi_i)$",
                "rad",
                "Subtract and wrap",
            ],
            [
                r"$\mathrm{phiSlope}_{ij}$",
                r"$\frac{\Delta\phi_{ij}}{\Delta r_{ij}}$",
                "rad/mm",
                "1 division",
            ],
            [r"$\Delta\eta_{ij}$", r"$\eta_j-\eta_i$", "1", "1 subtraction"],
            [
                "Legs",
                r"$ij=12\ \mathrm{and}\ 23$",
                "8 windows",
                "Module-triplet-specific leg windows",
            ],
            [
                "Small radial separation",
                r"$|\Delta r_{ij}|\leq\epsilon:\ z_{0,ij}=\mathrm{phiSlope}_{ij}=0$",
                "",
                r"$\epsilon=10^{-12}$ mm in evaluation",
            ],
        ],
        ["Existing coordinate", "Formula", "Unit", "Arithmetic after hit constants"],
        [0.18, 0.39, 0.10, 0.33],
        fontsize=12,
        scale=3.4,
    )


def existing_triplets(ax):
    table(
        ax,
        [
            [
                r"$\mathrm{diff\_dydx}$",
                r"$\frac{y_2-y_1}{x_2-x_1}-\frac{y_3-y_2}{x_3-x_2}$",
                "2 divisions and subtraction",
            ],
            [
                r"$\mathrm{diff\_dzdr}$",
                r"$\frac{z_2-z_1}{r_2-r_1}-\frac{z_3-z_2}{r_3-r_2}$",
                "2 divisions and subtraction",
            ],
            [
                "Small denominator",
                "Individual slope set to zero at the denominator guard",
                "Both coordinates dimensionless",
            ],
            [
                "Topology",
                r"$(M_1,M_2,M_3)\in\mathrm{module\ map}$",
                "Module-triplet lookup",
            ],
            [
                "Selection",
                r"$L_{M,v}\leq v\leq U_{M,v}$",
                "Inclusive window per coordinate",
            ],
            [
                "Final graph",
                "An edge survives if any supporting triplet passes all selected cuts",
                "Union of supporting edges",
            ],
        ],
        ["Existing triplet test", "Formula / definition", "Arithmetic / scope"],
        [0.20, 0.51, 0.29],
        fontsize=12,
        scale=3.4,
    )


def window_math(ax):
    table(
        ax,
        [
            [
                "Accumulated statistics",
                r"$n,\quad S=\sum v,\quad Q=\sum v^2,\quad v_{\min},\quad v_{\max}$",
            ],
            ["Mean and spread", r"$\mu=S/n,\quad \sigma=\sqrt{\max(0,Q/n-\mu^2)}$"],
            ["Min/max window", r"$L=v_{\min},\quad U=v_{\max}$"],
            [
                "RMS window",
                r"$L=\max(v_{\min},\mu-N\sigma),\quad U=\min(v_{\max},\mu+N\sigma)$",
            ],
            [
                "Study settings",
                r"$N=2,3,4;\quad N=4\ \mathrm{for\ the\ combination\ and\ spatial\ studies}$",
            ],
            [
                "Grouping",
                "Separate statistics and bounds for each module triplet and coordinate",
            ],
            [
                "New-coordinate validity",
                "Invalid values omitted from training statistics and left uncut in evaluation",
            ],
            ["Missing new statistics", r"$n=0:\quad L=-\infty,\ U=+\infty$"],
        ],
        ["Quantity", "Definition"],
        [0.25, 0.75],
        fontsize=12,
        scale=2.9,
    )


def new_cut_math(ax):
    table(
        ax,
        [
            [
                "Circle curvature",
                r"$\kappa=\frac{2D}{\ell_{12}\ell_{23}\ell_{13}}$",
                "1/mm",
                "3 chord norms; cross product;\ndivision",
            ],
            [
                r"Circle $d_0$",
                r"$d_0=h(R-|\mathbf{C}|),\quad h=\operatorname{sign}(\kappa)$",
                "mm",
                "Circle centre and 2 norms;\nreuses chords",
            ],
            [
                "Doublet curvature\ndifference",
                r"$\Delta\kappa=\kappa^{O}_{12}-\kappa^{O}_{23},\quad \kappa^O_{ij}=\frac{2(x_i y_j-y_i x_j)}{r_i r_j\ell_{ij}}$",
                "1/mm",
                "2 cross products/divisions;\nreuses radii/chords",
            ],
            [
                "Longitudinal residual",
                r"$\delta z=z_2-\left[z_1+\frac{s_{12}}{s_{12}+s_{23}}(z_3-z_1)\right]$",
                "mm",
                "Circle centre; 2 atan2;\ninterpolation",
            ],
        ],
        ["New coordinate", "Formula", "Unit", "Main arithmetic for the coordinate"],
        [0.19, 0.49, 0.07, 0.25],
        fontsize=12,
        scale=5.0,
    )


def circle_details(ax):
    table(
        ax,
        [
            [
                "Circle centre",
                r"$\mathbf{C}=\mathbf{p}_1+\mathbf{o},\quad o_x=\frac{|\mathbf{a}|^2c_y-|\mathbf{c}|^2a_y}{2D},\quad o_y=\frac{a_x|\mathbf{c}|^2-c_x|\mathbf{a}|^2}{2D}$",
            ],
            ["Radius", r"$R=\sqrt{o_x^2+o_y^2},\quad h=\operatorname{sign}(\kappa)$"],
            [
                r"Stable $d_0$ evaluation",
                r"$d_0=h\,\frac{|\mathbf{p}_1|^2-2\mathbf{C}\cdot\mathbf{p}_1}{R+|\mathbf{C}|}$",
            ],
            [
                "Transverse arc length",
                r"$\mathbf{u}_i=\mathbf{p}_i-\mathbf{C},\quad s_{ij}=hR\operatorname{atan2}(u_{ix}u_{jy}-u_{iy}u_{jx},\mathbf{u}_i\cdot\mathbf{u}_j)$",
            ],
            [
                "Straight-line branch",
                r"$|\kappa|<10^{-12}\ \mathrm{mm}^{-1}:\quad d_0=\frac{a_y x_1-a_x y_1}{\ell_{12}},\quad s_{12}=\ell_{12},\ s_{23}=\ell_{23}$",
            ],
            [
                "Invalid geometry",
                "Nonfinite input; tiny chords/beam denominator; nonpositive directed arc lengths",
            ],
            [
                "Current native evaluator",
                "Computes all four coordinates jointly with a shared validity flag",
            ],
            [
                "Arithmetic comparison",
                "Coordinate-level operations; shared terms reusable; no production-kernel timing claim",
            ],
        ],
        ["Quantity", "Implemented definition"],
        [0.24, 0.76],
        fontsize=12,
        scale=3.0,
    )


PANELS = [
    ("Cut coordinates and shared quantities", coordinates),
    ("Existing doublet cuts on both triplet legs", existing_doublets),
    ("Existing triplet cuts and graph acceptance", existing_triplets),
    ("Module-specific min/max and RMS windows", window_math),
    ("New triplet cuts: formulas and arithmetic", new_cut_math),
    ("Circle centre, arc lengths and numerical branches", circle_details),
]

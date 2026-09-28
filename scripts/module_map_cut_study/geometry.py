"""Cut coordinates and oriented transverse-circle diagnostics (lengths in mm)."""

import numpy as np


EXISTING_NAMES = [
    f"{v}_{leg}" for leg in ("12", "23") for v in ("z0", "dphi", "phiSlope", "deta")
]
EXISTING_NAMES += ["diff_dydx", "diff_dzdr"]
PHYSICS_NAMES = ["d0", "curvature", "delta_curvature", "z_residual"]


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def safe_slope(a, b, epsilon=1e-9):
    out = np.zeros_like(a, dtype=np.float64)
    np.divide(a, b, out=out, where=np.abs(b) > epsilon)
    return out


def existing_features(xyz, cylindrical=None, epsilon=1e-9):
    xyz = np.asarray(xyz, dtype=np.float64)
    x, y, z = np.moveaxis(xyz, -1, 0)
    if cylindrical is None:
        r = np.hypot(x, y)
        phi = np.arctan2(y, x)
        eta = np.arcsinh(safe_slope(z, r))
    else:
        r, phi, eta = np.moveaxis(cylindrical, -1, 0)
    cols = []
    slopes_xy, slopes_rz = [], []
    for a, b in ((0, 1), (1, 2)):
        dr, dz = r[:, b] - r[:, a], z[:, b] - z[:, a]
        dphi = phi[:, b] - phi[:, a]
        dphi = np.where(dphi > np.pi, dphi - 2 * np.pi, dphi)
        dphi = np.where(dphi < -np.pi, dphi + 2 * np.pi, dphi)
        zr = safe_slope(dz, dr, epsilon)
        z0 = np.where(np.abs(dr) > epsilon, z[:, a] - r[:, a] * zr, 0.0)
        cols.extend((z0, dphi, safe_slope(dphi, dr, epsilon), eta[:, b] - eta[:, a]))
        slopes_xy.append(safe_slope(y[:, b] - y[:, a], x[:, b] - x[:, a], epsilon))
        slopes_rz.append(zr)
    return np.column_stack(
        cols + [slopes_xy[0] - slopes_xy[1], slopes_rz[0] - slopes_rz[1]]
    )


def circle_features(xyz):
    xyz = np.asarray(xyz, dtype=np.float64)
    p = xyz[..., :2]
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 1]
    c = p[:, 2] - p[:, 0]
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    valid = np.isfinite(xyz).all(axis=(1, 2)) & (
        np.minimum(np.minimum(la, lb), lc) > 1e-9
    )
    determinant = cross(a, c)
    curvature = safe_slope(2 * determinant, la * lb * lc, 0.0)
    straight = np.abs(curvature) < 1e-12
    r2a, r2c = (np.sum(v * v, axis=1) for v in (a, c))
    offset = np.column_stack(
        (
            safe_slope(r2a * c[:, 1] - r2c * a[:, 1], 2 * determinant, 0.0),
            safe_slope(a[:, 0] * r2c - c[:, 0] * r2a, 2 * determinant, 0.0),
        )
    )
    centre = p[:, 0] + offset
    radius = np.linalg.norm(offset, axis=1)
    centre_radius = np.linalg.norm(centre, axis=1)
    numerator = np.sum(p[:, 0] ** 2, axis=1) - 2 * np.sum(centre * p[:, 0], axis=1)
    d0 = np.sign(curvature) * safe_slope(numerator, radius + centre_radius, 0.0)
    line_d0 = safe_slope(cross(a, -p[:, 0]), la, 0.0)
    d0 = np.where(straight, line_d0, d0)
    arc_lengths = []
    for i, j, chord in ((0, 1, la), (1, 2, lb)):
        u, v = p[:, i] - centre, p[:, j] - centre
        angle = np.arctan2(cross(u, v), np.sum(u * v, axis=1)) * np.sign(curvature)
        valid &= straight | (angle > 0)
        arc_lengths.append(np.where(straight, chord, angle * radius))
    fraction = safe_slope(arc_lengths[0], arc_lengths[0] + arc_lengths[1], 0.0)
    z_residual = xyz[:, 1, 2] - (
        xyz[:, 0, 2] + fraction * (xyz[:, 2, 2] - xyz[:, 0, 2])
    )
    beam_curvatures = []
    for i, j in ((0, 1), (1, 2)):
        u, v = p[:, i], p[:, j]
        denom = (
            np.linalg.norm(u, axis=1)
            * np.linalg.norm(v, axis=1)
            * np.linalg.norm(v - u, axis=1)
        )
        valid &= denom > 1e-9
        beam_curvatures.append(safe_slope(2 * cross(u, v), denom, 0.0))
    out = dict(
        d0=d0,
        curvature=curvature,
        z_residual=z_residual,
        beam_curvature_12=beam_curvatures[0],
        beam_curvature_23=beam_curvatures[1],
        delta_curvature=beam_curvatures[0] - beam_curvatures[1],
        valid=valid,
    )
    for name in PHYSICS_NAMES:
        out[name] = np.where(valid, out[name], np.nan)
    return out

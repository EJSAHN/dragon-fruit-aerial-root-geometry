#!/usr/bin/env python3
"""
Standalone 3D Ribbed-Cylinder Cactus Spine Minkowski Accessibility Phantom.
Includes BOTH final-position spherical occupancy (P_access_3D_final) AND
exact continuous ray-to-line-segment radial-approach clearance (P_access_3D_radial;
zero radial step discretization error).
Zero local paths; pure NumPy/math deterministic kernel shared by offline-replay analyses.
"""

from __future__ import annotations
import math
import numpy as np


def build_3d_cactus_spines(
    n_ribs: int,
    stem_radius_mm: float,
    stem_length_mm: float,
    areole_spacing_mm: float,
    spines_per_areole: int,
    spine_len_mm: float,
    fan_half_angle_deg: float,
    roll_offset_rad: float = 0.0,
):
    """Generate 3D spine segments (p0, p1) radiating from spiral-staggered areoles on a ribbed stem."""
    p0_list, p1_list = [], []
    z_positions = np.arange(areole_spacing_mm * 0.5, stem_length_mm, areole_spacing_mm)
    for k in range(n_ribs):
        alpha = roll_offset_rad + 2.0 * math.pi * k / n_ribs
        z_shift = (k % 2) * 0.5 * areole_spacing_mm
        nx, ny = math.cos(alpha), math.sin(alpha)
        tx, ty = -math.sin(alpha), math.cos(alpha)
        for z0 in z_positions + z_shift:
            if z0 < 0 or z0 > stem_length_mm:
                continue
            base = np.array([stem_radius_mm * nx, stem_radius_mm * ny, z0], dtype=float)
            for j in range(spines_per_areole):
                if spines_per_areole == 1:
                    cone_tilt = 0.0
                    cone_az = 0.0
                else:
                    cone_tilt = math.radians(fan_half_angle_deg) * (0.75 + 0.25 * (j % 2))
                    cone_az = 2.0 * math.pi * j / spines_per_areole + 0.15 * k
                dn = math.cos(cone_tilt)
                dt = math.sin(cone_tilt) * math.cos(cone_az)
                dz = math.sin(cone_tilt) * math.sin(cone_az)
                dvec = np.array([dn * nx + dt * tx, dn * ny + dt * ty, dz], dtype=float)
                dvec /= np.linalg.norm(dvec)
                tip = base + spine_len_mm * dvec
                p0_list.append(base)
                p1_list.append(tip)
    return np.array(p0_list), np.array(p1_list)


def point_to_segments_min_dist(pts: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Exact minimum Euclidean distance from query points (M, D) to line segments (S, D)."""
    v = p1 - p0
    v2 = np.sum(v * v, axis=1) + 1e-12
    out = np.full(len(pts), np.inf, dtype=float)
    chunk = 256
    for i in range(0, len(pts), chunk):
        q = pts[i : i + chunk]
        w = q[:, None, :] - p0[None, :, :]
        t = np.clip(np.sum(w * v[None, :, :], axis=2) / v2[None, :], 0.0, 1.0)
        proj = p0[None, :, :] + t[:, :, None] * v[None, :, :]
        d2 = np.sum((q[:, None, :] - proj) ** 2, axis=2)
        out[i : i + chunk] = np.sqrt(np.min(d2, axis=1))
    return out


def compute_3d_and_2d_access_curves(
    morph_cfg: dict,
    probe_radii: np.ndarray,
    n_rolls: int = 10,
    compute_radial: bool = False,
):
    """
    Compare 3D spherical probe final-position occupancy P_access_3D(R) (and optionally
    exact continuous analytical ray-to-segment radial-approach clearance from infinity down
    to r_stem + R) against orthogonal 2D silhouette accessibility P_access_2D(R) averaged
    over n_rolls axial roll angles.
    """
    L = 60.0
    z_lo, z_hi = 15.0, 45.0
    r_stem = morph_cfg["stem_radius_mm"]
    l_sp = morph_cfg["spine_len_mm"]

    p3d_rolls, p2d_rolls, prad_rolls = [], [], []
    rolls = np.linspace(0.0, 2.0 * math.pi / morph_cfg["n_ribs"], n_rolls, endpoint=False)

    n_az, n_z = 36, 40
    az_grid = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)
    z_grid = np.linspace(z_lo, z_hi, n_z)
    Z_col = z_grid[:, None]
    z_2d = np.linspace(z_lo, z_hi, 120)

    for roll in rolls:
        p0, p1 = build_3d_cactus_spines(
            n_ribs=morph_cfg["n_ribs"],
            stem_radius_mm=r_stem,
            stem_length_mm=L,
            areole_spacing_mm=morph_cfg["areole_spacing_mm"],
            spines_per_areole=morph_cfg["spines_per_areole"],
            spine_len_mm=l_sp,
            fan_half_angle_deg=morph_cfg["fan_half_angle_deg"],
            roll_offset_rad=roll,
        )

        # Analytical ray-to-segment distance for BOTH final contact point (a, 0, Z) and continuous
        # outward ray {X >= a, Y = 0, Z = Z} along every azimuth theta in az_grid.
        good_final = np.zeros(len(probe_radii), dtype=float)
        good_radial = np.zeros(len(probe_radii), dtype=float)
        for th in az_grid:
            ct, st = math.cos(th), math.sin(th)
            # Rotate so the approach azimuth aligns with local +X axis
            rot = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            x, y, z = (p0 @ rot).T
            dx, dy, dz = ((p1 - p0) @ rot).T
            # Only segments extending into X >= r_stem - 1e-9 can possibly intersect X >= r_stem + R
            # or be closer than R when X < r_stem + R (keep a safe margin: max(x, x+dx) >= r_stem - 8.1)
            # Actually for final contact at (r_stem + R, 0, Z), any segment with max(x, x+dx) >= r_stem - 1e-9
            # suffices because spine tips always satisfy sqrt(x^2+y^2) >= r_stem, and for any spine base on
            # the opposite hemisphere (x < 0), distance to (r_stem + R, 0, Z) is > r_stem + R > R!
            idx = np.maximum(x, x + dx) >= r_stem - 1e-9
            x, y, z, dx, dy, dz = x[idx], y[idx], z[idx], dx[idx], dy[idx], dz[idx]
            D = z[None, :] - Z_col  # shape (n_z, n_seg)
            h_yz = dy * dy + dz * dz
            seg_len2 = h_yz + dx * dx
            v_yz = y[None, :] * dy[None, :] + D * dz[None, :]
            t0_yz = -v_yz / np.maximum(h_yz[None, :], 1e-20)

            for j, R in enumerate(probe_radii):
                a = r_stem + float(R)
                # 1. Exact minimum 3D distance from final probe center (a, 0, Z) to each segment
                tf = np.clip(-(v_yz + (x[None, :] - a) * dx[None, :]) / np.maximum(seg_len2[None, :], 1e-20), 0.0, 1.0)
                d2_final = (
                    (x[None, :] + tf * dx[None, :] - a) ** 2
                    + (y[None, :] + tf * dy[None, :]) ** 2
                    + (D + tf * dz[None, :]) ** 2
                )
                ok_f = np.all(d2_final > (R * R + 1e-11), axis=1)
                good_final[j] += float(np.sum(ok_f))

                if compute_radial:
                    # 2. Exact continuous ray-to-segment check for X >= a:
                    #    Closest point on segment restricted to X(t) >= a minimizes (y+t*dy)^2 + (D+t*dz)^2.
                    #    For segments with X < a everywhere, closest ray point is origin X = a (already tested by ok_f!).
                    tx = (a - x) / np.where(np.abs(dx) > 1e-15, dx, 1.0)
                    t_lo = np.where(dx > 1e-15, np.maximum(0.0, tx), 0.0)
                    t_hi = np.where(dx < -1e-15, np.minimum(1.0, tx), 1.0)
                    tc = np.clip(t0_yz, t_lo[None, :], t_hi[None, :])
                    d2_ray = (y[None, :] + tc * dy[None, :]) ** 2 + (D + tc * dz[None, :]) ** 2
                    ok_ray = np.all((np.maximum(x, x + dx)[None, :] < a) | (d2_ray > (R * R + 1e-11)), axis=1)
                    good_radial[j] += float(np.sum(ok_f & ok_ray))

        denom = float(n_az * n_z)
        p3d_rolls.append(good_final / denom)
        if compute_radial:
            prad_rolls.append(good_radial / denom)

        p0_2d, p1_2d = p0[:, [0, 2]], p1[:, [0, 2]]
        right_mask = p1_2d[:, 0] > (r_stem + 0.05)
        left_mask = p1_2d[:, 0] < -(r_stem + 0.05)
        p0_R, p1_R = p0_2d[right_mask], p1_2d[right_mask]
        p0_L, p1_L = p0_2d[left_mask], p1_2d[left_mask]

        p2d_r = []
        for R in probe_radii:
            cR = np.column_stack([np.full_like(z_2d, r_stem + R), z_2d])
            cL = np.column_stack([np.full_like(z_2d, -(r_stem + R)), z_2d])
            acc_R = (point_to_segments_min_dist(cR, p0_R, p1_R) > R).mean() if len(p0_R) > 0 else 1.0
            acc_L = (point_to_segments_min_dist(cL, p0_L, p1_L) > R).mean() if len(p0_L) > 0 else 1.0
            p2d_r.append(float(0.5 * (acc_R + acc_L)))
        p2d_rolls.append(p2d_r)

    p3d_arr = np.array(p3d_rolls)
    p2d_arr = np.array(p2d_rolls)
    if compute_radial:
        prad_arr = np.array(prad_rolls)
        return p3d_arr.mean(axis=0), p3d_arr.std(axis=0), p2d_arr.mean(axis=0), p2d_arr.std(axis=0), prad_arr.mean(axis=0)
    return p3d_arr.mean(axis=0), p3d_arr.std(axis=0), p2d_arr.mean(axis=0), p2d_arr.std(axis=0)

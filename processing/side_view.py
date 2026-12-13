"""Side-view measurements, for use with the acquisition files only.
Run with the directory containing the 54 named JPEGs. Numerical replay does not call this module.
"""
from __future__ import annotations
import argparse
import heapq
import math
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
by_stem = pd.read_csv(DATA / "v4_318frame_manifest_meta.csv").set_index("stem",drop=False).to_dict("index")
PX_PER_MM_SIDE = 39.0 / 4.0       # 9.75 px/mm (102.6 um/px at quarter-res)
PX_PER_MM_TOP = 35.67 / 4.0       # 8.9175 px/mm (112.1 um/px at quarter-res)

# Visually verified pot-axis landmarks across all 54 side-view frames (41 indoor pots).
# Coordinates (bx, by, rx, ry) are fractions of the decoded working frame (W=2064, H=1376).
POT_AXIS_TABLE = [
    # --- C1: Red Jaina Aug-1-2025 (28 independent pots) ---
    ("DSC_9292", 1, 0.49, 0.05, 0.46, 0.23, 0.11),
    ("DSC_9294", 1, 0.59, 0.07, 0.54, 0.25, 0.11),
    ("DSC_9296", 1, 0.61, 0.94, 0.62, 0.72, 0.11),
    ("DSC_9297", 0, 0.62, 0.94, 0.62, 0.73, 0.11),
    ("DSC_9299", 1, 0.56, 0.95, 0.52, 0.75, 0.11),
    ("DSC_9301", 1, 0.51, 0.95, 0.50, 0.76, 0.11),
    ("DSC_9304", 1, 0.49, 0.96, 0.48, 0.78, 0.10),
    ("DSC_9306", 1, 0.04, 0.56, 0.18, 0.54, 0.10),
    ("DSC_9308", 1, 0.21, 0.92, 0.28, 0.72, 0.11),
    ("DSC_9310", 1, 0.18, 0.90, 0.25, 0.73, 0.11),
    ("DSC_9312", 1, 0.18, 0.83, 0.32, 0.72, 0.11),
    ("DSC_9314", 1, 0.36, 0.96, 0.37, 0.80, 0.10),
    ("DSC_9316", 1, 0.38, 0.94, 0.38, 0.73, 0.11),
    ("DSC_9319", 1, 0.04, 0.98, 0.09, 0.84, 0.10),
    ("DSC_9321", 1, 0.01, 0.72, 0.13, 0.62, 0.10),
    ("DSC_9323", 1, 0.15, 0.95, 0.22, 0.79, 0.10),
    ("DSC_9325", 1, 0.99, 0.30, 0.89, 0.35, 0.10),
    ("DSC_9328", 1, 0.01, 0.88, 0.15, 0.81, 0.10),
    ("DSC_9330", 1, 0.28, 0.95, 0.33, 0.77, 0.10),
    ("DSC_9332", 1, 0.01, 0.54, 0.12, 0.54, 0.10),
    ("DSC_9334", 1, 0.02, 0.65, 0.15, 0.59, 0.10),
    ("DSC_9337", 1, 0.86, 0.05, 0.82, 0.21, 0.10),
    ("DSC_9340", 1, 0.98, 0.41, 0.87, 0.43, 0.10),
    ("DSC_9342", 1, 0.86, 0.22, 0.71, 0.31, 0.11),
    ("DSC_9345", 1, 0.86, 0.09, 0.79, 0.23, 0.10),
    ("DSC_9347", 1, 0.86, 0.50, 0.70, 0.51, 0.11),
    ("DSC_9350", 1, 0.21, 0.96, 0.28, 0.79, 0.10),
    ("DSC_9352", 1, 0.15, 0.95, 0.24, 0.76, 0.11),
    ("DSC_9354", 1, 0.08, 0.86, 0.21, 0.72, 0.11),
    # --- C2: Red Jaina Nov-29-2024 (1 large round pot) ---
    ("DSC_9362", 1, 0.78, 0.98, 0.78, 0.78, 0.14),
    ("DSC_9363", 0, 0.80, 0.98, 0.80, 0.78, 0.14),
    ("DSC_9364", 0, 0.58, 0.98, 0.58, 0.74, 0.15),
    # --- C3: Red Jaina Dec-12-2023 (9 independent pots) ---
    ("DSC_9369", 1, 0.01, 0.25, 0.19, 0.30, 0.11),
    ("DSC_9374", 1, 0.67, 0.96, 0.68, 0.66, 0.12),
    ("DSC_9376", 0, 0.19, 0.96, 0.20, 0.68, 0.12),
    ("DSC_9381", 1, 0.08, 0.62, 0.27, 0.61, 0.12),
    ("DSC_9387", 1, 0.94, 0.97, 0.94, 0.71, 0.11),
    ("DSC_9388", 0, 0.35, 0.97, 0.35, 0.74, 0.11),
    ("DSC_9395", 1, 0.84, 0.97, 0.85, 0.71, 0.12),
    ("DSC_9396", 0, 0.33, 0.97, 0.33, 0.57, 0.13),
    ("DSC_9402", 1, 0.50, 0.98, 0.50, 0.80, 0.11),
    ("DSC_9403", 0, 0.50, 0.98, 0.50, 0.82, 0.11),
    ("DSC_9407", 1, 0.72, 0.97, 0.72, 0.68, 0.12),
    ("DSC_9408", 0, 0.48, 0.97, 0.48, 0.68, 0.12),
    ("DSC_9414", 1, 0.20, 0.97, 0.20, 0.66, 0.12),
    ("DSC_9415", 0, 0.20, 0.97, 0.20, 0.66, 0.12),
    ("DSC_9421", 1, 0.68, 0.98, 0.68, 0.83, 0.11),
    ("DSC_9422", 0, 0.32, 0.98, 0.32, 0.75, 0.11),
    # --- C4: S. megalanthus Mar-29-2023 (3 independent terracotta pots) ---
    ("DSC_9436", 1, 0.31, 0.97, 0.31, 0.74, 0.14),
    ("DSC_9442", 0, 0.81, 0.97, 0.81, 0.71, 0.14),
    ("DSC_9454", 1, 0.53, 0.97, 0.53, 0.71, 0.14),
    ("DSC_9457", 0, 0.15, 0.97, 0.15, 0.70, 0.14),
    ("DSC_9468", 1, 0.48, 0.97, 0.48, 0.76, 0.13),
    ("DSC_9471", 0, 0.88, 0.95, 0.83, 0.71, 0.13),
]


def compute_pixel_axes(bx: float, by: float, rx: float, ry: float, W: int, H: int):
    """Compute true pixel-unit biological UP, GRAVITY, and HORIZONTAL unit vectors."""
    base_px = np.array([bx * W, by * H], dtype=np.float64)
    rim_px = np.array([rx * W, ry * H], dtype=np.float64)
    du = rim_px - base_px
    nrm = float(np.hypot(du[0], du[1]))
    assert nrm > 1e-6, "Degenerate pot axis"
    u_hat = du / nrm
    g_hat = -u_hat
    h_hat = np.array([-u_hat[1], u_hat[0]], dtype=np.float64)
    return base_px, rim_px, u_hat, g_hat, h_hat


def run_coordinate_invariance_unit_tests():
    """
    Coordinate-transformation checks.
      1. Aspect-ratio invariance on non-square canvases (2064x1376 vs 1376x2064 vs 2064x2064)
         for an identical physical scene specified in pixel coordinates.
      2. Exact 90-deg CCW, 180-deg, 270-deg rotation & horizontal/vertical reflection invariance
         for dot(v_root, g_hat), sin(theta), ventral sign, and geometric inward-lower conflict.
    """
    def eval_scene(base_px, rim_px, stem_p0, stem_p1, root_base, root_tip):
        u = rim_px - base_px
        u = u / np.linalg.norm(u)
        g = -u
        h = np.array([-u[1], u[0]])
        t = stem_p1 - stem_p0
        t = t / np.linalg.norm(t)
        v_r = root_tip - root_base
        v_r = v_r / np.linalg.norm(v_r)
        cos_th = float(np.clip(np.dot(t, u), -1.0, 1.0))
        sin_th = float(math.sqrt(max(0.0, 1.0 - cos_th**2)))
        plumb = float(np.dot(v_r, g))
        g_perp = g - np.dot(g, t) * t
        n_low = g_perp / np.linalg.norm(g_perp)
        v_em = root_base - 0.5 * (stem_p0 + stem_p1)
        v_em = v_em / np.linalg.norm(v_em)
        vent_dot = float(np.dot(v_em, n_low))
        c_mid = 0.5 * (stem_p0 + stem_p1)
        base_h = float(np.dot(c_mid - rim_px, h))
        low_out = float(np.sign(base_h) * np.dot(n_low, h))
        return np.array([cos_th, sin_th, plumb, vent_dot, low_out])

    # Physical scene in pixel coordinates
    b0 = np.array([300.0, 1200.0])
    r0 = np.array([480.0, 950.0])
    s0 = np.array([520.0, 900.0])
    s1 = np.array([780.0, 740.0])
    rb = np.array([660.0, 835.0])
    rt = np.array([640.0, 920.0])
    ref = eval_scene(b0, r0, s0, s1, rb, rt)

    # Test 1: Same physical pixel coordinates embedded as fractions in 3 different canvas shapes
    for (W, H) in [(2064, 1376), (1376, 2064), (2064, 2064), (3000, 1500)]:
        bx, by = b0[0] / W, b0[1] / H
        rx, ry = r0[0] / W, r0[1] / H
        bp, rp, u_hat, g_hat, h_hat = compute_pixel_axes(bx, by, rx, ry, W, H)
        assert np.max(np.abs(bp - b0)) < 1e-11
        assert np.max(np.abs(rp - r0)) < 1e-11
        res = eval_scene(bp, rp, s0, s1, rb, rt)
        err = float(np.max(np.abs(res - ref)))
        assert err < 1e-12, f"Aspect-ratio invariance failed for ({W},{H}): err={err}"

    # Test 2: Orthogonal transforms (rotations 90, 180, 270 & H/V reflections)
    mats = [
        np.array([[0.0, -1.0], [1.0, 0.0]]),   # 90 deg
        np.array([[-1.0, 0.0], [0.0, -1.0]]),  # 180 deg
        np.array([[0.0, 1.0], [-1.0, 0.0]]),   # 270 deg
        np.array([[-1.0, 0.0], [0.0, 1.0]]),   # H-flip
        np.array([[1.0, 0.0], [0.0, -1.0]]),   # V-flip
    ]
    for M in mats:
        res = eval_scene(M @ b0, M @ r0, M @ s0, M @ s1, M @ rb, M @ rt)
        err = float(np.max(np.abs(res - ref)))
        assert err < 1e-12, f"Orthogonal invariance failed: err={err}"

    print("[UNIT TEST PASS] Coordinate-frame aspect-ratio, 90/180/270-deg rotation, and H/V reflection invariance < 1e-12!")


def load_rgb_q_explicit(stem: str) -> tuple[np.ndarray, int, int]:
    """
    Decode quarter-resolution RGB with EXPLICIT EXIF orientation handling (cv2.IMREAD_IGNORE_ORIENTATION)
    using the landmark coordinate convention.
    Working frame matches the visually verified 2064x1376 landmark frame (ori==1 -> 0 deg; ori==8 -> 180 deg).
    """
    r = by_stem[stem]
    buf = np.fromfile(r["jpg_path"], dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_REDUCED_COLOR_4 | cv2.IMREAD_IGNORE_ORIENTATION)
    orient = int(r["orientation"]) if not pd.isna(r["orientation"]) else 1
    applied_rot = 0
    if orient == 3:
        bgr = cv2.rotate(bgr, cv2.ROTATE_180)
        applied_rot = 180
    elif orient == 6:
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
        applied_rot = 90
    elif orient == 8:
        # Matches verified working frame where EXIF-8 + 90 CCW yielded 180 deg from raw sensor (landscape 2064x1376)
        bgr = cv2.rotate(bgr, cv2.ROTATE_180)
        applied_rot = 180
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, orient, applied_rot


def fast_open_edt(mask: np.ndarray, r_px: float) -> np.ndarray:
    er = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5) >= r_px
    if not er.any():
        return np.zeros_like(mask, dtype=bool)
    return cv2.distanceTransform((~er).astype(np.uint8), cv2.DIST_L2, 5) <= r_px


def fast_dilate_edt(mask: np.ndarray, r_px: float) -> np.ndarray:
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) <= r_px


def filter_cc_min_area(mask: np.ndarray, min_area: int) -> np.ndarray:
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[i] = True
    return keep[lbl]


def fill_small_internal_holes(mask: np.ndarray, max_hole_area_px: int) -> np.ndarray:
    H, W = mask.shape
    inv = (~mask).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    fill = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > max_hole_area_px:
            continue
        x, y, bw, bh = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if x == 0 or y == 0 or (x + bw) >= W or (y + bh) >= H:
            continue
        fill[i] = True
    return mask | fill[lbl]


def extract_branch_polylines_from_skeleton(skel: np.ndarray, rim_xy: tuple[float, float], min_branch_len_px: float):
    """Returns list of (p_xy, raw_arc_len_px) filtered at pre-smoothing arc length >= min_branch_len_px."""
    n_cc, lbl_cc = cv2.connectedComponents(skel.astype(np.uint8), connectivity=8)
    branches = []
    rx, ry = rim_xy
    for cid in range(1, n_cc):
        ys, xs = np.where(lbl_cc == cid)
        if len(ys) < int(min_branch_len_px * 0.7):
            continue
        pts = np.column_stack([xs, ys])
        coord_to_idx = {(int(x), int(y)): i for i, (x, y) in enumerate(pts)}
        N = len(pts)
        adj = [[] for _ in range(N)]
        for i, (x, y) in enumerate(pts):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    j = coord_to_idx.get((int(x + dx), int(y + dy)))
                    if j is not None:
                        adj[i].append((j, 1.41421356 if (dx != 0 and dy != 0) else 1.0))

        d_rim = np.hypot(pts[:, 0] - rx, pts[:, 1] - ry)
        root = int(np.argmin(d_rim))
        dist = np.full(N, np.inf)
        parent = np.full(N, -1, dtype=int)
        dist[root] = 0.0
        pq = [(0.0, root)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u] + 1e-9:
                continue
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v] - 1e-9:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))

        claimed = np.zeros(N, dtype=bool)
        for _ in range(12):
            cand_dist = np.where(~claimed, dist, -1.0)
            tip = int(np.argmax(cand_dist))
            if cand_dist[tip] < min_branch_len_px:
                break
            path_idx = []
            u = tip
            while u != -1 and not claimed[u]:
                path_idx.append(u)
                u = parent[u]
            if u != -1:
                path_idx.append(u)
            path_idx.reverse()
            p_xy = pts[path_idx].astype(np.float64)
            arc_len = float(np.hypot(np.diff(p_xy[:, 0]), np.diff(p_xy[:, 1])).sum())
            for idx_p in path_idx:
                claimed[idx_p] = True
                for nb, _ in adj[idx_p]:
                    claimed[nb] = True
            if arc_len >= min_branch_len_px:
                branches.append((p_xy, arc_len))
    return branches


def resample_and_smooth_polyline(poly_xy: np.ndarray, step_px: float):
    diffs = np.diff(poly_xy, axis=0)
    segl = np.hypot(diffs[:, 0], diffs[:, 1])
    s_cum = np.concatenate([[0.0], np.cumsum(segl)])
    total_len = float(s_cum[-1])
    if total_len < step_px * 3:
        return None, None
    n_pts = max(4, int(round(total_len / step_px)) + 1)
    s_new = np.linspace(0.0, total_len, n_pts)
    x_new = np.interp(s_new, s_cum, poly_xy[:, 0])
    y_new = np.interp(s_new, s_cum, poly_xy[:, 1])
    if len(x_new) >= 9:
        x_s = gaussian_filter1d(x_new, sigma=2.5, mode="nearest")
        y_s = gaussian_filter1d(y_new, sigma=2.5, mode="nearest")
    else:
        x_s, y_s = x_new, y_new
    ds = np.hypot(np.diff(x_s), np.diff(y_s))
    s_exact = np.concatenate([[0.0], np.cumsum(ds)])
    return np.column_stack([x_s, y_s]), s_exact


def measure_view(entry: tuple):
    stem, prim, bx, by, rx, ry, cr = entry
    m = by_stem[stem]
    PX_PER_MM = PX_PER_MM_SIDE

    rgb, orient, applied_rot = load_rgb_q_explicit(stem)
    H, W = rgb.shape[:2]
    assert (H, W) == (1376, 2064), f"Unexpected decoded shape for {stem}: {(H, W)}"

    base_px, rim_px, u_hat, g_hat, h_hat = compute_pixel_axes(bx, by, rx, ry, W, H)
    rim_x, rim_y = float(rim_px[0]), float(rim_px[1])
    collar_r_px = float(cr * W)

    # Compare pixel-unit axis with unscaled fractional-unit axis to record aspect-ratio rotation
    du_old = np.array([rx - bx, ry - by], dtype=np.float64)
    u_old = du_old / (np.linalg.norm(du_old) + 1e-12)
    axis_rot_deg = float(math.degrees(math.acos(np.clip(float(np.dot(u_hat, u_old)), -1.0, 1.0))))
    up_angle_deg = float(math.degrees(math.atan2(-u_hat[1], u_hat[0])))

    axis_rec = {
        "cohort_id": m["cohort_id"], "specimen_id": m["specimen_id"],
        "taxon_verified": m["taxon_verified"], "stem": stem,
        "primary_for_pot": int(prim),
        "decoded_w_px": int(W), "decoded_h_px": int(H),
        "exif_orientation": int(orient), "applied_rotation_deg": int(applied_rot),
        "px_per_mm": PX_PER_MM,
        "pot_base_x": bx, "pot_base_y": by, "pot_rim_x": rx, "pot_rim_y": ry,
        "collar_r_frac": cr,
        "pot_base_px_x": round(float(base_px[0]), 2), "pot_base_px_y": round(float(base_px[1]), 2),
        "pot_rim_px_x": round(rim_x, 2), "pot_rim_px_y": round(rim_y, 2),
        "collar_r_px": round(collar_r_px, 2),
        "up_x": round(float(u_hat[0]), 6), "up_y": round(float(u_hat[1]), 6),
        "grav_x": round(float(g_hat[0]), 6), "grav_y": round(float(g_hat[1]), 6),
        "up_angle_deg": round(up_angle_deg, 2),
        "v3_old_up_x": round(float(u_old[0]), 6), "v3_old_up_y": round(float(u_old[1]), 6),
        "axis_correction_deg": round(axis_rot_deg, 3),
    }

    R, G, B = rgb[:, :, 0].astype(np.float32), rgb[:, :, 1].astype(np.float32), rgb[:, :, 2].astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    Hh, Ss, Vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    cloth_pix = gray[(gray < 75.0) & (Ss < 70)]
    cloth_med = float(np.median(cloth_pix)) if len(cloth_pix) > 500 else 28.0
    cloth_mad = float(np.median(np.abs(cloth_pix - cloth_med))) if len(cloth_pix) > 500 else 6.0
    fg_thresh = max(55.0, min(84.0, cloth_med + max(23.0, 5.0 * cloth_mad)))

    terracotta_raw = (Hh <= 18) & (Ss >= 85) & (Vv >= 65) & ((R - G) > 22)
    terracotta = filter_cc_min_area(terracotta_raw, int(60 * PX_PER_MM**2))
    terracotta_dil = fast_dilate_edt(terracotta, 6.0) if terracotta.any() else np.zeros((H, W), dtype=bool)
    terra_near = fast_dilate_edt(terracotta_dil, 14.0) if terracotta.any() else np.zeros((H, W), dtype=bool)

    YY, XX = np.ogrid[:H, :W]
    dist_to_rim_px = np.hypot(XX - rim_x, YY - rim_y)
    collar_hub_mask = dist_to_rim_px <= (collar_r_px * 0.72)
    proj_along_grav = (XX - rim_x) * g_hat[0] + (YY - rim_y) * g_hat[1]
    proj_perp = np.abs((XX - rim_x) * h_hat[0] + (YY - rim_y) * h_hat[1])
    pot_body_mask = (dist_to_rim_px <= collar_r_px * 0.85) | (
        (proj_along_grav > 0.0) & (proj_perp <= collar_r_px * 1.15) & (proj_along_grav <= collar_r_px * 2.4)
    )
    dist_outside_pot_mask_mm = cv2.distanceTransform((~pot_body_mask).astype(np.uint8), cv2.DIST_L2, 5) / PX_PER_MM

    exg = 2.0 * G - R - B
    core_green = (G > R + 4.0) & (exg > 20.0) & (Hh >= 30) & (Hh <= 92) & (Ss >= 40) & (Vv >= 40) & (~terracotta_dil)
    pale_stem_glare = (exg > 6.0) & (G >= R - 4.0) & (G > B + 8.0) & (Vv >= 85) & (Hh >= 26) & (Hh <= 90) & (~terracotta_dil)
    stem_cand = core_green | pale_stem_glare

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    st_closed = cv2.morphologyEx(stem_cand.astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0
    st_filled = fill_small_internal_holes(st_closed, max_hole_area_px=int(round(8.0 * PX_PER_MM**2)))
    st_opened = fast_open_edt(st_filled, 1.25 * PX_PER_MM)
    stem_mask = filter_cc_min_area(st_opened, int(round(30.0 * PX_PER_MM**2)))
    thick_green = fast_open_edt(st_filled, 0.85 * PX_PER_MM)
    near_stem = fast_dilate_edt(stem_mask, 1.25 * PX_PER_MM)
    stem_mask = filter_cc_min_area(stem_mask | (thick_green & near_stem), int(round(30.0 * PX_PER_MM**2)))

    if m["cohort_id"] == "C2_RedJaina_Nov2024":
        pot_green = (proj_along_grav > collar_r_px * 0.25) & (proj_perp <= collar_r_px * 2.2)
        stem_mask = stem_mask & (~pot_green)

    stem_edt_mm = cv2.distanceTransform(stem_mask.astype(np.uint8), cv2.DIST_L2, 5) / PX_PER_MM
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(sx, sy)

    stem_free = filter_cc_min_area(stem_mask & (~collar_hub_mask), int(round(25.0 * PX_PER_MM**2)))
    from skimage.morphology import skeletonize
    skel_free = skeletonize(stem_free)
    raw_branches = extract_branch_polylines_from_skeleton(skel_free, (rim_x, rim_y), min_branch_len_px=20.0 * PX_PER_MM)

    stem_dil1 = cv2.dilate(stem_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    warm_root_pix = ((R - B) > 13.0) & (R > 66.0) & (Vv > 56)
    ext_bright = ((gray > fg_thresh) | warm_root_pix) & (~stem_dil1) & (~terracotta_dil) & (~pot_body_mask)
    fat_nonstem = fast_open_edt(ext_bright, 1.25 * PX_PER_MM)
    fat_dil = fast_dilate_edt(fat_nonstem, 5.0) if fat_nonstem.any() else np.zeros((H, W), dtype=bool)
    ext_thin = ext_bright & (~fat_dil)

    dist_from_stem_mm = cv2.distanceTransform((~stem_mask).astype(np.uint8), cv2.DIST_L2, 5) / PX_PER_MM
    touch_zone = dist_from_stem_mm <= 0.85

    n_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(ext_thin.astype(np.uint8), connectivity=8)
    detected_roots = []
    root_mask_all = np.zeros((H, W), dtype=bool)
    min_root_area_px = max(12, int(0.25 * PX_PER_MM**2))

    for c_id in range(1, n_lbl):
        area = stats[c_id, cv2.CC_STAT_AREA]
        if area < min_root_area_px:
            continue
        x, y, bw, bh = stats[c_id, cv2.CC_STAT_LEFT], stats[c_id, cv2.CC_STAT_TOP], stats[c_id, cv2.CC_STAT_WIDTH], stats[c_id, cv2.CC_STAT_HEIGHT]
        comp = (lbl_map[y : y + bh, x : x + bw] == c_id)
        if not np.any(comp & touch_zone[y : y + bh, x : x + bw]):
            continue
        if terra_near.any() and float((comp & terra_near[y : y + bh, x : x + bw]).mean()) > 0.30:
            continue
        d_sub = dist_from_stem_mm[y : y + bh, x : x + bw][comp]
        max_reach_mm = float(d_sub.max())
        area_mm2 = area / (PX_PER_MM ** 2)
        warmth = float(np.median(R[y : y + bh, x : x + bw][comp] - B[y : y + bh, x : x + bw][comp]))
        med_gray = float(np.median(gray[y : y + bh, x : x + bw][comp]))
        if med_gray < cloth_med + 26.0 and warmth < 16.0:
            continue
        if not ((max_reach_mm >= 4.5) or (max_reach_mm >= 3.2 and warmth >= 20.0)):
            continue
        if (area_mm2 / max(0.5, max_reach_mm)) > 3.8:
            continue

        ys_c, xs_c = np.where(comp)
        ys_g, xs_g = ys_c + y, xs_c + x
        i_base = int(np.argmin(d_sub))
        i_tip = int(np.argmax(d_sub))
        bx_r, by_r = float(xs_g[i_base]), float(ys_g[i_base])
        tx_r, ty_r = float(xs_g[i_tip]), float(ys_g[i_tip])
        chord_mm = math.hypot(tx_r - bx_r, ty_r - by_r) / PX_PER_MM
        est_len_mm = max(max_reach_mm, chord_mm)
        root_mask_all[y : y + bh, x : x + bw] |= comp
        detected_roots.append({
            "base_x": bx_r, "base_y": by_r, "tip_x": tx_r, "tip_y": ty_r,
            "reach_mm": max_reach_mm, "len_mm": est_len_mm, "area_mm2": area_mm2,
        })

    smooth_branches = []
    for raw_p, raw_arc_px in raw_branches:
        pts_s, s_px = resample_and_smooth_polyline(raw_p, step_px=1.0 * PX_PER_MM)
        if pts_s is None or len(pts_s) < 20:
            continue
        s_mm = s_px / PX_PER_MM
        raw_len_mm = float(raw_arc_px / PX_PER_MM)
        xi = np.clip(np.round(pts_s[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(pts_s[:, 1]).astype(int), 0, H - 1)
        w_mm = np.clip(stem_edt_mm[yi, xi] * 2.0, 2.5, 22.0)

        dxy = np.gradient(pts_s, axis=0)
        tang_norm = np.hypot(dxy[:, 0], dxy[:, 1]) + 1e-8
        tx, ty = dxy[:, 0] / tang_norm, dxy[:, 1] / tang_norm
        nx_b, ny_b = -ty, tx
        rad_px = np.clip(stem_edt_mm[yi, xi] * PX_PER_MM, 3.0, 80.0)
        ex1 = np.clip(np.round(pts_s[:, 0] + nx_b * rad_px).astype(int), 0, W - 1)
        ey1 = np.clip(np.round(pts_s[:, 1] + ny_b * rad_px).astype(int), 0, H - 1)
        ex2 = np.clip(np.round(pts_s[:, 0] - nx_b * rad_px).astype(int), 0, W - 1)
        ey2 = np.clip(np.round(pts_s[:, 1] - ny_b * rad_px).astype(int), 0, H - 1)
        sharp_s = 0.5 * (grad_mag[ey1, ex1] + grad_mag[ey2, ex2])

        cos_th = np.clip(tx * u_hat[0] + ty * u_hat[1], -1.0, 1.0)
        sin_th = np.sqrt(np.clip(1.0 - cos_th ** 2, 0.0, 1.0))
        theta_deg = np.degrees(np.arccos(cos_th))
        acute_tilt_deg = np.minimum(theta_deg, 180.0 - theta_deg)

        x_perp_mm = ((pts_s[:, 0] - rim_x) * h_hat[0] + (pts_s[:, 1] - rim_y) * h_hat[1]) / PX_PER_MM
        ds_mm = np.gradient(s_mm)
        M_s = np.zeros(len(s_mm), dtype=np.float64)
        for k in range(len(s_mm)):
            M_s[k] = float(np.sum((w_mm[k:] ** 2) * np.abs(x_perp_mm[k:] - x_perp_mm[k]) * ds_mm[k:]))
        dist_pot_mm = np.hypot(pts_s[:, 0] - rim_x, pts_s[:, 1] - rim_y) / PX_PER_MM
        in_pmask_s = pot_body_mask[yi, xi]
        dist_out_pmask_s = dist_outside_pot_mask_mm[yi, xi]

        smooth_branches.append({
            "b_idx": len(smooth_branches) + 1, "pts": pts_s, "s_mm": s_mm,
            "L_raw_mm": raw_len_mm, "L_mm": float(s_mm[-1]),
            "w_mm": w_mm, "sharp_s": sharp_s, "tx": tx, "ty": ty,
            "cos_th": cos_th, "sin_th": sin_th, "theta_deg": theta_deg, "acute_tilt_deg": acute_tilt_deg,
            "x_perp_mm": x_perp_mm, "M_s": M_s, "dist_pot_mm": dist_pot_mm,
            "in_pmask_s": in_pmask_s, "dist_out_pmask_s": dist_out_pmask_s, "roots": [],
        })

    branch_rows, bin_rows, root_rows = [], [], []

    for rr in detected_roots:
        best_b, best_k, best_d = None, -1, 1e9
        for b in smooth_branches:
            dists = np.hypot(b["pts"][:, 0] - rr["base_x"], b["pts"][:, 1] - rr["base_y"])
            k_min = int(np.argmin(dists))
            d_min = float(dists[k_min])
            if d_min < best_d and d_min <= (b["w_mm"][k_min] * 0.5 + 4.5) * PX_PER_MM:
                best_d, best_b, best_k = d_min, b, k_min
        if best_b is None:
            continue

        cx, cy = float(best_b["pts"][best_k, 0]), float(best_b["pts"][best_k, 1])
        v_em = np.array([rr["base_x"] - cx, rr["base_y"] - cy], dtype=np.float64)
        v_em_n = v_em / (np.linalg.norm(v_em) + 1e-8)
        v_gr = np.array([rr["tip_x"] - rr["base_x"], rr["tip_y"] - rr["base_y"]], dtype=np.float64)
        v_gr_n = v_gr / (np.linalg.norm(v_gr) + 1e-8)
        tip_vec = np.array([rr["tip_x"] - cx, rr["tip_y"] - cy], dtype=np.float64)
        tip_vec_u = tip_vec / (np.linalg.norm(tip_vec) + 1e-8)

        emerge_dot_g = float(np.dot(v_em_n, g_hat))
        plumb_dot_g = float(np.dot(v_gr_n, g_hat))
        down_reach_mm = float(rr["len_mm"] * max(0.0, plumb_dot_g))

        t_loc = np.array([best_b["tx"][best_k], best_b["ty"][best_k]], dtype=np.float64)
        cross_em = float(t_loc[0] * v_em_n[1] - t_loc[1] * v_em_n[0])
        cross_tip = float(t_loc[0] * tip_vec_u[1] - t_loc[1] * tip_vec_u[0])
        flank_sign = 1 if (cross_em >= 0.0 if abs(cross_em) > 0.15 else cross_tip >= 0.0) else -1

        # Horizontal displacement of centerline attachment point from pot axis (signed, mm)
        base_h_mm = float(((cx - rim_x) * h_hat[0] + (cy - rim_y) * h_hat[1]) / PX_PER_MM)
        root_h_dot = float(np.dot(v_gr_n, h_hat))
        tip_is_outward = int((base_h_mm * root_h_dot) > 0.0)

        # Lower-flank unit normal n_lower in the exact pixel coordinate frame
        g_perp = g_hat - np.dot(g_hat, t_loc) * t_loc
        g_perp_norm = float(np.linalg.norm(g_perp))
        if g_perp_norm >= 0.05:
            n_lower = g_perp / g_perp_norm
            ventral_score_raw = float(np.dot(v_em_n, n_lower))
            ventral_tip_raw = float(np.dot(tip_vec_u, n_lower))
            is_ventral_raw = 1 if (ventral_score_raw > 0.0 if abs(ventral_score_raw) > 0.15 else ventral_tip_raw > 0.0) else 0
            lower_n_hx = float(np.dot(n_lower, h_hat))
            geom_conflict_inward_lower = int((base_h_mm * lower_n_hx) < 0.0)
            abs_lower_normal_hx = abs(lower_n_hx)
            # Signed deviation angle from n_lower: positive = bent more downward toward g_hat
            # Build orthonormal basis (n_lower, e_down_tang) where e_down_tang is tangent component along g_hat
            t_along_g = float(np.dot(t_loc, g_hat))
            e_down = t_loc if t_along_g >= 0.0 else -t_loc
            c_n = float(np.clip(np.dot(v_gr_n, n_lower), -1.0, 1.0))
            s_d = float(np.dot(v_gr_n, e_down))
            dev_from_lower_normal_deg = float(math.degrees(math.atan2(s_d, c_n)))
            abs_dev_from_lower_normal_deg = float(math.degrees(math.acos(c_n)))
        else:
            ventral_score_raw = np.nan
            is_ventral_raw = -1
            geom_conflict_inward_lower = -1
            abs_lower_normal_hx = np.nan
            dev_from_lower_normal_deg = np.nan
            abs_dev_from_lower_normal_deg = np.nan

        is_ventral_27 = is_ventral_raw if g_perp_norm >= 0.45 else -1

        root_rec = {
            "cohort_id": m["cohort_id"], "specimen_id": m["specimen_id"],
            "taxon_verified": m["taxon_verified"], "stem": stem,
            "primary_for_pot": int(prim), "branch_id": f"{stem}_B{best_b['b_idx']:02d}",
            "s_mm": round(float(best_b["s_mm"][best_k]), 2),
            "s_norm": round(float(best_b["s_mm"][best_k] / max(1.0, best_b["L_mm"])), 4),
            "branch_L_raw_mm": round(best_b["L_raw_mm"], 2),
            "branch_L_mm": round(best_b["L_mm"], 2),
            "local_theta_deg": round(float(best_b["theta_deg"][best_k]), 2),
            "local_acute_tilt_deg": round(float(best_b["acute_tilt_deg"][best_k]), 2),
            "local_sin_theta": round(float(best_b["sin_th"][best_k]), 4),
            "local_M": round(float(best_b["M_s"][best_k]), 1),
            "root_len_mm": round(rr["len_mm"], 2),
            "root_reach_mm": round(rr["reach_mm"], 2),
            "down_reach_mm": round(down_reach_mm, 2),
            "root_area_mm2": round(rr["area_mm2"], 2),
            "emerge_dot_g": round(emerge_dot_g, 4),
            "plumb_dot_g": round(plumb_dot_g, 4),
            "flank_sign": int(flank_sign),
            "ventral_score_raw": round(ventral_score_raw, 4) if not np.isnan(ventral_score_raw) else np.nan,
            "is_ventral_raw": int(is_ventral_raw),
            "is_ventral_27": int(is_ventral_27),
            "base_h_mm": round(base_h_mm, 2),
            "tip_is_outward_pot_axis": int(tip_is_outward),
            "geom_conflict_inward_lower": int(geom_conflict_inward_lower),
            "abs_lower_normal_hx": round(abs_lower_normal_hx, 4) if not np.isnan(abs_lower_normal_hx) else np.nan,
            "dev_from_lower_normal_deg": round(dev_from_lower_normal_deg, 2) if not np.isnan(dev_from_lower_normal_deg) else np.nan,
            "abs_dev_from_lower_normal_deg": round(abs_dev_from_lower_normal_deg, 2) if not np.isnan(abs_dev_from_lower_normal_deg) else np.nan,
            "center_x": round(cx, 2), "center_y": round(cy, 2),
            "base_x": rr["base_x"], "base_y": rr["base_y"], "tip_x": rr["tip_x"], "tip_y": rr["tip_y"],
        }
        best_b["roots"].append((best_k, root_rec, rr))
        root_rows.append(root_rec)

    all_sh = np.concatenate([b["sharp_s"] for b in smooth_branches]) if smooth_branches else np.array([100.0])
    img_sharp_ref = max(60.0, float(np.percentile(all_sh, 75)))

    for b in smooth_branches:
        bid = f"{stem}_B{b['b_idx']:02d}"
        L_mm = b["L_mm"]
        L_raw_mm = b["L_raw_mm"]
        med_w = float(np.median(b["w_mm"]))
        mean_theta = float(np.mean(b["theta_deg"]))
        mean_acute = float(np.mean(b["acute_tilt_deg"]))
        mean_sin_th = float(np.mean(b["sin_th"]))
        arcsin_mean_sin = float(math.degrees(math.asin(np.clip(mean_sin_th, 0.0, 1.0))))
        sharp_frac = float((b["sharp_s"] >= 0.45 * img_sharp_ref).mean())
        n_tot = len(b["roots"])
        n_vent_27 = sum(1 for _, rr, _ in b["roots"] if rr["is_ventral_27"] == 1)
        n_dors_27 = sum(1 for _, rr, _ in b["roots"] if rr["is_ventral_27"] == 0)
        n_vent_raw = sum(1 for _, rr, _ in b["roots"] if rr["is_ventral_raw"] == 1)
        n_dors_raw = sum(1 for _, rr, _ in b["roots"] if rr["is_ventral_raw"] == 0)
        n_flank_pos = sum(1 for _, rr, _ in b["roots"] if rr["flank_sign"] == 1)
        n_flank_neg = sum(1 for _, rr, _ in b["roots"] if rr["flank_sign"] == -1)
        tot_rlen = sum(rr["root_len_mm"] for _, rr, _ in b["roots"])
        tot_down_reach = sum(rr["down_reach_mm"] for _, rr, _ in b["roots"])
        plumb_vals = [rr["plumb_dot_g"] for _, rr, _ in b["roots"]]

        branch_rows.append({
            "cohort_id": m["cohort_id"], "specimen_id": m["specimen_id"],
            "taxon_verified": m["taxon_verified"], "stem": stem,
            "primary_for_pot": int(prim), "branch_id": bid,
            "branch_len_raw_mm": round(L_raw_mm, 2),
            "branch_len_mm": round(L_mm, 2),
            "smooth_len_ge_20mm": int(L_mm >= 20.0),
            "med_width_mm": round(med_w, 2),
            "mean_theta_deg": round(mean_theta, 2),
            "mean_acute_tilt_deg": round(mean_acute, 2),
            "arcsin_mean_sin_theta_deg": round(arcsin_mean_sin, 2),
            "mean_sin_theta": round(mean_sin_th, 4),
            "sharp_inplane_frac": round(sharp_frac, 4), "inplane_pass_70": int(sharp_frac >= 0.70),
            "n_roots_total": n_tot,
            "n_roots_ventral_27": n_vent_27, "n_roots_dorsal_27": n_dors_27,
            "n_roots_ventral_raw": n_vent_raw, "n_roots_dorsal_raw": n_dors_raw,
            "n_flank_pos": n_flank_pos, "n_flank_neg": n_flank_neg,
            "unilateral_flank_index": round(abs(n_flank_pos - n_flank_neg) / n_tot, 4) if n_tot > 0 else np.nan,
            "roots_per_10cm": round(n_tot / max(0.1, L_mm / 100.0), 3),
            "root_len_mm_per_10cm": round(tot_rlen / max(0.1, L_mm / 100.0), 2),
            "down_reach_mm_per_10cm": round(tot_down_reach / max(0.1, L_mm / 100.0), 2),
            "mean_root_len_mm": round(tot_rlen / n_tot, 2) if n_tot > 0 else np.nan,
            "ventral_polarity_Pv_27": round((n_vent_27 - n_dors_27) / (n_vent_27 + n_dors_27), 4) if (n_vent_27 + n_dors_27) > 0 else np.nan,
            "ventral_polarity_Pv_raw": round((n_vent_raw - n_dors_raw) / (n_vent_raw + n_dors_raw), 4) if (n_vent_raw + n_dors_raw) > 0 else np.nan,
            "mean_plumb_dot_g": round(float(np.mean(plumb_vals)), 4) if plumb_vals else np.nan,
        })

        bin_w = 5.0
        n_bins = max(1, int(L_mm // bin_w))
        for bi in range(n_bins):
            s0, s1 = bi * bin_w, (bi + 1) * bin_w
            idx_m = (b["s_mm"] >= s0) & (b["s_mm"] < s1)
            if not np.any(idx_m):
                continue
            s_mid = 0.5 * (s0 + s1)
            roots_in_bin = [rr for _, rr, _ in b["roots"] if s0 <= rr["s_mm"] < s1]
            nt_b = len(roots_in_bin)
            rlen_b = sum(rr["root_len_mm"] for rr in roots_in_bin)
            dreach_b = sum(rr["down_reach_mm"] for rr in roots_in_bin)
            in_pmask_frac = float(np.mean(b["in_pmask_s"][idx_m]))
            dist_out_mm = float(np.mean(b["dist_out_pmask_s"][idx_m]))
            bin_rows.append({
                "cohort_id": m["cohort_id"], "specimen_id": m["specimen_id"],
                "taxon_verified": m["taxon_verified"], "stem": stem,
                "primary_for_pot": int(prim), "branch_id": bid, "bin_idx": bi,
                "s_mid_mm": round(s_mid, 2), "s_norm": round(s_mid / max(1.0, L_mm), 4),
                "dist_from_tip_mm": round(max(0.0, L_mm - s_mid), 2),
                "local_theta_deg": round(float(np.mean(b["theta_deg"][idx_m])), 2),
                "local_acute_tilt_deg": round(float(np.mean(b["acute_tilt_deg"][idx_m])), 2),
                "local_sin_theta": round(float(np.mean(b["sin_th"][idx_m])), 4),
                "local_M_proxy": round(float(np.mean(b["M_s"][idx_m])), 1),
                "dist_to_pot_mm": round(float(np.mean(b["dist_pot_mm"][idx_m])), 2),
                "in_pot_body_mask": int(in_pmask_frac >= 0.5 or dist_out_mm <= 0.05),
                "in_pot_body_mask_frac": round(in_pmask_frac, 3),
                "dist_outside_pot_mask_mm": round(dist_out_mm, 2),
                "local_width_mm": round(float(np.mean(b["w_mm"][idx_m])), 2),
                "inplane_pass_70": int(sharp_frac >= 0.70),
                "n_roots_bin": nt_b,
                "has_root_bin": int(nt_b > 0),
                "root_len_mm_bin": round(rlen_b, 2),
                "down_reach_mm_bin": round(dreach_b, 2),
            })

    geom_dump = None
    if stem in ("DSC_9352", "DSC_9374", "DSC_9376", "DSC_9312", "DSC_9342", "DSC_9354"):
        geom_dump = {
            "stem": stem, "stem_mask": stem_mask.astype(np.uint8),
            "root_mask": root_mask_all.astype(np.uint8),
            "pot_body_mask": pot_body_mask.astype(np.uint8),
            "branches_pts": [b["pts"].astype(np.float32) for b in smooth_branches],
            "branches_theta": [b["theta_deg"].astype(np.float32) for b in smooth_branches],
            "branches_acute": [b["acute_tilt_deg"].astype(np.float32) for b in smooth_branches],
            "branches_ids": [f"{stem}_B{b['b_idx']:02d}" for b in smooth_branches],
            "branches_L_smooth": [b["L_mm"] for b in smooth_branches],
            "branches_L_raw": [b["L_raw_mm"] for b in smooth_branches],
            "base_px": base_px, "rim_px": rim_px, "u_hat": u_hat, "g_hat": g_hat,
        }

    return axis_rec,branch_rows,bin_rows,root_rows,geom_dump

def locate(directory, wanted):
    files={}
    for f in directory.rglob("*"):
        if f.is_file() and f.suffix.lower() in (".jpg",".jpeg") and f.stem.upper() in wanted:
            if f.stem.upper() in files:
                raise ValueError("Multiple files for "+f.stem)
            files[f.stem.upper()]=f
    missing=wanted-set(files)
    if missing: raise ValueError("Required JPEG identifiers are missing: "+", ".join(sorted(missing)))
    for stem,fp in files.items():
        by_stem[stem]["jpg_path"]=str(fp)

def side_measurements(directory):
    run_coordinate_invariance_unit_tests()
    locate(directory, {row[0] for row in POT_AXIS_TABLE})
    all_axes,all_br,all_bn,all_rt=[],[],[],[]
    boundary_dumps={}
    for entry in POT_AXIS_TABLE:
        ax_rec,br,bn,rt,gdump=measure_view(entry)
        all_axes.append(ax_rec)
        all_br.extend(br)
        all_bn.extend(bn)
        all_rt.extend(rt)
        if gdump is not None:boundary_dumps[gdump["stem"]]=gdump
    local=BASE/"local_measurements"
    local.mkdir(exist_ok=True)
    df_ax = pd.DataFrame(all_axes).sort_values(["cohort_id", "specimen_id", "stem"]).reset_index(drop=True)
    df_br = pd.DataFrame(all_br).sort_values(["cohort_id", "specimen_id", "branch_id"]).reset_index(drop=True)
    df_bn = pd.DataFrame(all_bn).sort_values(["cohort_id", "specimen_id", "branch_id", "bin_idx"]).reset_index(drop=True)
    df_rt = pd.DataFrame(all_rt).sort_values(["cohort_id", "specimen_id", "branch_id", "s_mm"]).reset_index(drop=True)

    df_ax.to_csv(local / "v4_verified_sideview_pot_axes.csv", index=False)
    df_br.to_csv(local / "v4_indoor_branches_master.csv", index=False)
    df_bn.to_csv(local / "v4_indoor_branch_bins_5mm.csv", index=False)
    df_rt.to_csv(local / "v4_indoor_aerial_roots_master.csv", index=False)
    npz_dict = {}
    for st in ("DSC_9352", "DSC_9374"):
        gd = boundary_dumps[st]
        npz_dict[f"{st}_stem_mask"] = gd["stem_mask"]
        npz_dict[f"{st}_root_mask"] = gd["root_mask"]
        npz_dict[f"{st}_pot_body_mask"] = gd["pot_body_mask"]
        npz_dict[f"{st}_base_px"] = gd["base_px"].astype(np.float32)
        npz_dict[f"{st}_rim_px"] = gd["rim_px"].astype(np.float32)
        npz_dict[f"{st}_u_hat"] = gd["u_hat"].astype(np.float32)
        npz_dict[f"{st}_n_branches"] = np.array([len(gd["branches_pts"])], dtype=np.int32)
        for bi, (pts, th, ac) in enumerate(zip(gd["branches_pts"], gd["branches_theta"], gd["branches_acute"])):
            npz_dict[f"{st}_b{bi}_pts"] = pts
            npz_dict[f"{st}_b{bi}_theta"] = th
            npz_dict[f"{st}_b{bi}_acute"] = ac
    np.savez_compressed(local / "v4_fig1_twin_geometry.npz", **npz_dict)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    side_measurements(parser.parse_args().directory)

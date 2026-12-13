"""Optional photographic panels for local use with the acquisition files.
Requires local_measurements from side_view.py and numerical results from run_pipeline.py."""
from __future__ import annotations
import argparse
import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from matplotlib.font_manager import fontManager
from side_view import locate, by_stem

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
RES = BASE / "results"
FIGS = BASE / "local_plates"
FIGS.mkdir(exist_ok=True)

FACE = "Arial" if any(f.name == "Arial" for f in fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [FACE, "DejaVu Sans"],
    "axes.edgecolor": "#263238",
    "axes.linewidth": 0.75,
    "axes.labelsize": 7.4,
    "axes.titlesize": 7.8,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": FACE,
    "mathtext.it": FACE + ":italic",
    "mathtext.bf": FACE + ":bold",
    "mathtext.bfit": FACE + ":bold:italic",
    "mathtext.default": "it",
})

TEAL = "#0F766E"
SLATE = "#3B6E8C"
CORAL = "#C2410C"
AMBER = "#B45309"
NAVY = "#1E293B"
MUTED = "#64748B"
PURPLE = "#6D28D9"
LIGHT_BG = "#F8FAFC"
STUDIO_DARK = "#0B0E14"
STUDIO_DARK_RGB = np.array([11, 14, 20], dtype=np.uint8)


def panel_lbl(ax, letter: str, dx: float = -0.14, dy: float = 1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9.8, fontweight="bold",
            va="bottom", ha="left", color="#0F172A")


def style_ax(ax, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E2E8F0", linewidth=0.55, linestyle="-", zorder=0)
        ax.set_axisbelow(True)


def fmt_p(p: float) -> str:
    """Format P-value with italicized P via mathtext."""
    if not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10 ** exp)
        return rf"$P={mant:.1f}\times 10^{{{exp}}}$"
    if p < 0.01:
        return rf"$P={p:.4f}$"
    return rf"$P={p:.3f}$"


def load_studio_rgb_q(stem: str, by_stem: dict) -> np.ndarray:
    r = by_stem[stem]
    buf = np.fromfile(r["jpg_path"], dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_REDUCED_COLOR_4 | cv2.IMREAD_IGNORE_ORIENTATION)
    orient = int(r["orientation"]) if not pd.isna(r["orientation"]) else 1
    if orient in (3, 8):
        bgr = cv2.rotate(bgr, cv2.ROTATE_180)
    elif orient == 6:
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_greenhouse_display_rgb(stem: str, by_stem: dict, reduced: int = 1, wb: bool = False) -> np.ndarray:
    r = by_stem[stem]
    buf = np.fromfile(r["jpg_path"], dtype=np.uint8)
    flag = cv2.IMREAD_COLOR if reduced == 1 else cv2.IMREAD_REDUCED_COLOR_4
    bgr = cv2.imdecode(buf, flag)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if wb:
        arr = rgb.astype(np.float32)
        means = arr.mean(axis=(0, 1)) + 1e-6
        scale = means.mean() / means
        scale = np.clip(scale, 0.72, 1.38)
        rgb = np.clip(arr * scale[None, None, :], 0, 255).astype(np.uint8)
    return rgb


def suppress_studio_bg(rgb: np.ndarray, stem_mask: np.ndarray, root_mask: np.ndarray, pot_mask: np.ndarray):
    keep = (stem_mask > 0) | (root_mask > 0) | (pot_mask > 0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    keep_d = cv2.dilate(keep.astype(np.uint8), k) > 0
    alpha = cv2.GaussianBlur(keep_d.astype(np.float32), (25, 25), 6.0)
    alpha = np.where(keep, 1.0, alpha)
    bg = np.array([11.0, 14.0, 20.0], dtype=np.float32)
    out = rgb.astype(np.float32) * alpha[:, :, None] + bg[None, None, :] * (1.0 - alpha[:, :, None])
    return np.clip(out, 0, 255).astype(np.uint8)


def pad_to_canvas(img: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray, mask_c: np.ndarray,
                  x0: int, x1: int, y0: int, y1: int, target_w: int, target_h: int):
    """Crop [y0:y1, x0:x1] safely and place centered onto a uniform dark #0B0E14 canvas of (target_h, target_w)."""
    H, W = img.shape[:2]
    cx0, cx1 = max(0, x0), min(W, x1)
    cy0, cy1 = max(0, y0), min(H, y1)
    crop = img[cy0:cy1, cx0:cx1]
    ma = mask_a[cy0:cy1, cx0:cx1]
    mb = mask_b[cy0:cy1, cx0:cx1]
    mc = mask_c[cy0:cy1, cx0:cx1]
    ch, cw = crop.shape[:2]

    canvas = np.broadcast_to(STUDIO_DARK_RGB, (target_h, target_w, 3)).copy()
    ca = np.zeros((target_h, target_w), dtype=ma.dtype)
    cb = np.zeros((target_h, target_w), dtype=mb.dtype)
    cc = np.zeros((target_h, target_w), dtype=mc.dtype)

    ox = (target_w - cw) // 2
    oy = (target_h - ch) // 2
    # Handle if crop slightly larger than target (clip symmetrically)
    sx0 = max(0, -ox); sy0 = max(0, -oy)
    dx0 = max(0, ox); dy0 = max(0, oy)
    rw = min(cw - sx0, target_w - dx0)
    rh = min(ch - sy0, target_h - dy0)
    canvas[dy0:dy0 + rh, dx0:dx0 + rw] = crop[sy0:sy0 + rh, sx0:sx0 + rw]
    ca[dy0:dy0 + rh, dx0:dx0 + rw] = ma[sy0:sy0 + rh, sx0:sx0 + rw]
    cb[dy0:dy0 + rh, dx0:dx0 + rw] = mb[sy0:sy0 + rh, sx0:sx0 + rw]
    cc[dy0:dy0 + rh, dx0:dx0 + rw] = mc[sy0:sy0 + rh, sx0:sx0 + rw]
    # Coordinate shift: canvas_x = orig_x - cx0 - sx0 + dx0
    shift_x = -cx0 - sx0 + dx0
    shift_y = -cy0 - sy0 + dy0
    return canvas, ca, cb, cc, shift_x, shift_y


# =====================================================================
# FIGURE 1: STUDIO WORKFLOW, PIXEL-AXIS ROTATION, POT-MASK EXCLUSION & OCCURRENCE
# =====================================================================
def build_fig1(by_stem: dict):
    df_ax = pd.read_csv(DATA / "v4_verified_sideview_pot_axes.csv")
    df_dz_all = pd.read_csv(RES / "v4_3_p1c_potmask_deadzone_sensitivity.csv")
    df_dz = df_dz_all[df_dz_all["filter_band"] != "Strict_zero_mask_overlap"].copy()
    df_occ = pd.read_csv(RES / "v4_3_p1c_occurrence_models.csv")
    df_cl = pd.read_csv(RES / "v4_3_p1c_conditional_logit.csv")
    df_sup = pd.read_csv(RES / "v4_3_p1c_suppression_and_tail_audit.csv").iloc[0]
    geom = np.load(BASE / "local_measurements" / "v4_fig1_twin_geometry.npz")

    fig = plt.figure(figsize=(6.30, 5.55), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.08, 1.0], width_ratios=[1.08, 1.0],
                           hspace=0.40, wspace=0.33, left=0.085, right=0.98, top=0.93, bottom=0.085)

    # Panel a: Identical dark studio canvases (ZERO side clipping of C3_P02 or C1_P27, 1:1 physical scale!)
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 0], height_ratios=[1.0, 0.14], hspace=0.04, wspace=0.06)
    TW, TH = 2160, 1520
    specs_a = [
        # (stem, title, crop (x0,x1,y0,y1), scalebar_pos ('upper_right' or 'lower_left'))
        ("DSC_9352", r"C1_P27 (16.4 mo, $\Delta=10.0^\circ$)", (0, 1620, 0, 1376), "upper_right"),
        ("DSC_9374", r"C3_P02 (36.0 mo, $\Delta=1.0^\circ$)", (0, 2064, 100, 1376), "lower_left"),
    ]
    cmap_th = plt.cm.plasma
    for idx_s, (st, ttl, (x0, x1, y0, y1), sb_pos) in enumerate(specs_a):
        ax = fig.add_subplot(gs_a[0, idx_s])
        ax.set_facecolor(STUDIO_DARK)
        rgb = load_studio_rgb_q(st, by_stem)
        sm = geom[f"{st}_stem_mask"]
        rm = geom[f"{st}_root_mask"]
        pm = geom[f"{st}_pot_body_mask"]
        vis = suppress_studio_bg(rgb, sm, rm, pm)
        canvas, c_sm, c_rm, c_pm, sx, sy = pad_to_canvas(vis, sm, rm, pm, x0, x1, y0, y1, TW, TH)
        ax.imshow(canvas, aspect="equal")

        cnts, _ = cv2.findContours(c_pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            pts_c = c[:, 0, :]
            if len(pts_c) > 10:
                ax.plot(pts_c[:, 0], pts_c[:, 1], color="#FACC15", lw=0.85, ls="--", alpha=0.92)

        nb = int(geom[f"{st}_n_branches"][0])
        for bi in range(nb):
            pts = geom[f"{st}_b{bi}_pts"]
            ac = geom[f"{st}_b{bi}_acute"]
            xs, ys = pts[:, 0] + sx, pts[:, 1] + sy
            for k in range(0, len(xs) - 2, 2):
                ax.plot(xs[k:k+3], ys[k:k+3], color=cmap_th(np.clip(ac[k] / 90.0, 0, 1)), lw=1.2, alpha=0.92)

        rcnts, _ = cv2.findContours(c_rm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for rc in rcnts:
            pr = rc[:, 0, :]
            ax.plot(pr[:, 0], pr[:, 1], color="#34D399", lw=0.75, alpha=0.95)

        bp = geom[f"{st}_base_px"] + np.array([sx, sy])
        rp = geom[f"{st}_rim_px"] + np.array([sx, sy])
        uh = geom[f"{st}_u_hat"]
        ax.annotate("", xy=(rp[0] + uh[0] * 210, rp[1] + uh[1] * 210), xytext=(bp[0], bp[1]),
                    arrowprops=dict(arrowstyle="-|>", color="#22D3EE", lw=1.3, mutation_scale=7.5))
        ax.annotate("", xy=(rp[0] - uh[0] * 150, rp[1] - uh[1] * 150), xytext=(rp[0], rp[1]),
                    arrowprops=dict(arrowstyle="-|>", color="#F472B6", lw=1.2, mutation_scale=7.0))

        # Place 50 mm scale bar cleanly inside empty dark corner (ZERO overlap with stem, root, or pot mask!)
        sb_len = 50.0 * 9.75
        if sb_pos == "upper_right":
            sx0 = TW - sb_len - 110
            sy0 = 210
            ax.plot([sx0, sx0 + sb_len], [sy0, sy0], color="white", lw=1.8, solid_capstyle="butt")
            ax.text(sx0 + 0.5 * sb_len, sy0 - 34, "50 mm", color="white", fontsize=6.2, ha="center", va="bottom", fontweight="bold")
        else:
            sx0 = 110
            sy0 = TH - 130
            ax.plot([sx0, sx0 + sb_len], [sy0, sy0], color="white", lw=1.8, solid_capstyle="butt")
            ax.text(sx0 + 0.5 * sb_len, sy0 - 34, "50 mm", color="white", fontsize=6.2, ha="center", va="bottom", fontweight="bold")

        ax.set_xlim(0, TW)
        ax.set_ylim(TH, 0)
        ax.set_title(ttl, fontsize=6.4, fontweight="bold", pad=4, color=NAVY)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155"); sp.set_linewidth(0.75)
        if idx_s == 0:
            panel_lbl(ax, "a", dx=-0.12, dy=1.10)

    # Clean external 1-line legend strip completely below Panel a photos (zero sample overlap!)
    ax_leg = fig.add_subplot(gs_a[1, :])
    ax_leg.axis("off")
    ax_leg.text(0.50, 0.72,
                r"$\mathbf{Cyan}$: pot UP   ·   $\mathbf{Pink}$: gravity $\mathbf{g}$   ·   $\mathbf{Yellow\ dash}$: pot mask   ·   $\mathbf{Green}$: aerial roots",
                transform=ax_leg.transAxes, ha="center", va="center", fontsize=6.0, color=NAVY,
                bbox=dict(boxstyle="round,pad=0.20", fc=LIGHT_BG, ec="#CBD5E1", lw=0.5))

    # Panel b: 54-frame pixel-unit aspect-ratio axis rotation
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, "y")
    corr = df_ax["axis_correction_deg"].values
    ax_b.hist(corr, bins=np.linspace(0, 12, 13), color=SLATE, edgecolor="white", linewidth=0.6, alpha=0.9, zorder=3)
    ax_b.axvline(corr.mean(), color=CORAL, ls="--", lw=1.2, zorder=4)
    ax_b.text(corr.mean() + 0.25, 14.8, f"Mean {corr.mean():.2f}°\nMax {corr.max():.2f}°",
              fontsize=6.4, color=CORAL, fontweight="bold", va="top")
    ax_b.set_xlim(-0.3, 12.2); ax_b.set_ylim(0, 26)
    ax_b.set_xlabel("Pixel-unit axis correction vs fractional norm (°)")
    ax_b.set_ylabel(r"Side-view frames ($n = 54$)")
    ax_b.set_title("Aspect-ratio axis fix (2064×1376 px)", fontsize=7.5, fontweight="bold", pad=4)
    ax_b.text(0.97, 0.94,
              "Unit tests ($<10^{-12}$):\n• Non-square canvas\n• 90/180/270° rot.\n• H/V reflection\nMidplane: 39.0 px/mm\n(table 35.7; rim 37.5–42.8)",
              transform=ax_b.transAxes, fontsize=6.4, va="top", ha="right", color=NAVY,
              bbox=dict(boxstyle="round,pad=0.25", fc=LIGHT_BG, ec="#CBD5E1", lw=0.6))
    panel_lbl(ax_b, "b", dx=-0.16, dy=1.05)

    # Panel c: Pot-mask deadzone excision (arrow cleanly ABOVE 2.3% text!)
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c, "y")
    xlbls = ["Inside\nmask", "+0 mm", "+5 mm", "+15 mm", "+25 mm", "+35 mm"]
    rates = df_dz["root_rate_pct"].values
    nbins = df_dz["n_bins"].values
    pvals = df_dz["within_plant_signflip_P"].values
    xs_c = np.arange(len(xlbls))
    ax_c.bar(xs_c, rates, width=0.62, color=[CORAL] + [TEAL] * 5, edgecolor="#1E293B", linewidth=0.5, zorder=3)
    for xi, (rt, nb, pv) in enumerate(zip(rates, nbins, pvals)):
        ax_c.text(xi, rt + 0.55, f"{rt:.1f}%\n" + rf"($n={nb}$)", ha="center", va="bottom", fontsize=6.0, color=NAVY)
        if xi >= 1:
            ax_c.text(xi, 1.2, fmt_p(pv), ha="center", va="bottom", fontsize=6.4, color="white", fontweight="bold", rotation=90)
    ax_c.set_xticks(xs_c); ax_c.set_xticklabels(xlbls, fontsize=6.3)
    ax_c.set_ylim(0, 27.5)
    ax_c.set_ylabel("5-mm bins with ≥1 root (%)")
    ax_c.set_title("Pot-mask deadzone excision", fontsize=7.5, fontweight="bold", pad=4)
    # Arrow stops cleanly at y = 7.4 ABOVE the 2.3% (n=174) text block (y ~ 2.9..6.5)!
    ax_c.annotate("Occluded\n(4/174)", xy=(0.0, 7.3), xytext=(0.0, 15.8), fontsize=6.2, color=CORAL, fontweight="bold",
                  ha="center", arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9))
    panel_lbl(ax_c, "c", dx=-0.16, dy=1.04)

    # Panel d: Unobstructed primary occurrence vs Exact Conditional Logit (within-branch)
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d, "x")
    prim_occ = df_occ[df_occ["spec"] == "Unobstructed_Primary"].set_index("predictor")
    cl_idx = df_cl.set_index("predictor")
    preds = ["H1_age", "H2_sin", "H3_log1pM", "H4_neg_dpot"]
    plabs = [
        "H1: Tip dist.\n(age)",
        r"H2: $\mathrm{sin}\,\theta$" + "\n(tilt)",
        r"H3: $\mathrm{log}(1+M_+)$" + "\n(suppressor)",
        r"H4: $-d_{\mathrm{pot}}$" + "\n(pot prox.)",
    ]
    y_pos = np.arange(len(preds))
    ax_d.axvline(0.0, color="#475569", lw=0.85, ls="--", zorder=2)

    for j, pr in enumerate(preds):
        b1, lo1, hi1 = prim_occ.loc[pr, "multivar_std_beta"], prim_occ.loc[pr, "beta_ci95_lo"], prim_occ.loc[pr, "beta_ci95_hi"]
        ax_d.errorbar(b1, y_pos[j] + 0.14, xerr=[[b1 - lo1], [hi1 - b1]], fmt="o", color=TEAL,
                      ecolor=TEAL, elinewidth=1.25, capsize=2.2, ms=4.2, zorder=4, label="Unobstructed (2,146 bins)" if j == 0 else None)
        b2, lo2, hi2 = cl_idx.loc[pr, "cond_logit_std_beta"], cl_idx.loc[pr, "ci95_lo"], cl_idx.loc[pr, "ci95_hi"]
        ax_d.errorbar(b2, y_pos[j] - 0.14, xerr=[[b2 - lo2], [hi2 - b2]], fmt="s", color=CORAL,
                      ecolor=CORAL, elinewidth=1.25, capsize=2.2, ms=3.8, zorder=4, label="Cond. logit (+0 mm, within-branch)" if j == 0 else None)

    ax_d.set_yticks(y_pos); ax_d.set_yticklabels(plabs, fontsize=6.5)
    ax_d.set_xlim(-1.02, 0.85)
    ax_d.set_ylim(-0.92, 4.10)
    ax_d.set_xlabel("Standardized logistic coefficient (95% pot CI)")
    ax_d.set_title("Occurrence: between- vs within-branch", fontsize=7.5, fontweight="bold", pad=4)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.0, borderpad=0.25, handletextpad=0.35)
    ax_d.text(0.02, 0.025, rf"Flex. baseline $\Delta\mathrm{{AUC}}(+\mathrm{{H3}}) = {df_sup['delta_AUC_adding_M_rep10x5']:+.4f}$",
              transform=ax_d.transAxes, fontsize=6.0, color=MUTED, va="bottom", ha="left")
    panel_lbl(ax_d, "d", dx=-0.24, dy=1.04)

    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"Fig1_Design_PixelAxes_And_Observability.{ext}", dpi=300)
    plt.close(fig)



# =====================================================================
# FIGURE S2 (SI): QUALITATIVE GREENHOUSE ADULT CANOPY SHOOTS
#   - NO internal greenhouse tags (#19, #11, #3)
#   - True BOLD ITALIC S. megalanthus in panel d
#   - Studio reference uses working scale; greenhouse references are approximate in-frame ruler bars.
# =====================================================================
def build_fig_s2(by_stem: dict):
    fig, axes = plt.subplots(1, 4, figsize=(6.30, 2.25), dpi=300, facecolor="white")
    fig.subplots_adjust(left=0.015, right=0.985, top=0.79, bottom=0.05, wspace=0.06)

    def crop_phys(stem, fx, fy, px_mm_full, fov_mm=36.0, wb=False):
        rgb = load_greenhouse_display_rgb(stem, by_stem, reduced=1, wb=wb)
        H, W = rgb.shape[:2]
        half = int(round(0.5 * fov_mm * px_mm_full))
        cx, cy = int(fx * W), int(fy * H)
        x0, x1 = max(0, cx - half), min(W, cx + half)
        y0, y1 = max(0, cy - half), min(H, cy + half)
        cr = rgb[y0:y1, x0:x1]
        sz = min(cr.shape[0], cr.shape[1])
        cr = cr[:sz, :sz]
        out = cv2.resize(cr, (520, 520), interpolation=cv2.INTER_AREA)
        bar_px = int(round((10.0 / fov_mm) * 520.0))
        return out, bar_px

    def crop_card(stem, fx, fy, half_frac_h):
        rgb = load_greenhouse_display_rgb(stem, by_stem, reduced=4, wb=True)
        H, W = rgb.shape[:2]
        half = int(round(half_frac_h * H))
        cx, cy = int(fx * W), int(fy * H)
        x0, x1 = max(0, cx - half), min(W, cx + half)
        y0, y1 = max(0, cy - half), min(H, cy + half)
        cr = rgb[y0:y1, x0:x1]
        sz = min(cr.shape[0], cr.shape[1])
        cr = cr[:sz, :sz]
        out = cv2.resize(cr, (520, 520), interpolation=cv2.INTER_AREA)
        return out

    # Matched ~50 mm physical FOV across ALL 4 panels!
    # Panel a: calibrated studio midplane (39.00 px/mm full-res).
    # Panels b-d: approximate visual scale bars from readings of the adjacent in-frame handheld inch ruler
    #             (DSC_9544: 24.00 px/mm, DSC_9571: 31.88 px/mm, DSC_9606: 51.52 px/mm full-res).
    c1, b1 = crop_phys("DSC_9374", 0.22, 0.29, 39.00, 50.0, wb=False)
    c2, b2 = crop_phys("DSC_9544", 0.39, 0.45, 24.00, 50.0, wb=True)
    c3, b3 = crop_phys("DSC_9571", 0.74, 0.52, 31.88, 50.0, wb=True)
    c4, b4 = crop_phys("DSC_9606", 0.62, 0.55, 51.52, 50.0, wb=True)

    # Zero greenhouse accession tags (#19/#11/#3), true bold-italic S. megalanthus, honest studio vs in-frame ruler scale bars!
    cards = [
        (c1, "a  Juvenile 'Red Jaina'\n(studio midplane; spiny)", b1, "10 mm (studio)", "#22D3EE"),
        (c2, "b  Adult 'Red Jaina'\nslender shoot + aerial roots", b2, "~10 mm (ruler)", "#FBBF24"),
        (c3, "c  Adult 'Halley's Comet'\nthree-wing cladode", b3, "~10 mm (ruler)", "#FBBF24"),
        (c4, r"d  Adult $\mathbfit{S.\ megalanthus}$" + "\nthree-wing cladode", b4, "~10 mm (ruler)", "#FBBF24"),
    ]
    for ax, (im, ttl, sbp, sbl, col) in zip(axes, cards):
        ax.imshow(im)
        ax.plot([24, 24 + sbp], [488, 488], color=col, lw=2.3, solid_capstyle="butt")
        ax.text(24, 472, sbl, color=col, fontsize=6.0, ha="left", va="bottom", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="#0F172A", ec="none", alpha=0.80))
        ax.set_title(ttl, fontsize=6.4, fontweight="bold", pad=4, color=NAVY)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#475569"); sp.set_linewidth(0.75)

    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"FigS2_SI_Qualitative_Adult_Canopy_Shoots.{ext}", dpi=300)
    plt.close(fig)



if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    locate(ap.parse_args().directory, {"DSC_9352", "DSC_9374", "DSC_9544", "DSC_9571", "DSC_9606"})
    build_fig1(by_stem)
    build_fig_s2(by_stem)

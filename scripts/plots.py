"""Plot the numerical results locally. Figure 1a displays measured coordinates only."""
from __future__ import annotations
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from matplotlib.font_manager import fontManager

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
RES = BASE / "results"
FIGS = BASE / "local_plots"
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


def build_fig1():
    df_ax = pd.read_csv(DATA / "v4_verified_sideview_pot_axes.csv")
    df_dz_all = pd.read_csv(RES / "v4_3_p1c_potmask_deadzone_sensitivity.csv")
    df_dz = df_dz_all[df_dz_all["filter_band"] != "Strict_zero_mask_overlap"].copy()
    df_occ = pd.read_csv(RES / "v4_3_p1c_occurrence_models.csv")
    df_cl = pd.read_csv(RES / "v4_3_p1c_conditional_logit.csv")
    df_sup = pd.read_csv(RES / "v4_3_p1c_suppression_and_tail_audit.csv").iloc[0]

    fig = plt.figure(figsize=(6.30, 5.55), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.08, 1.0], width_ratios=[1.08, 1.0],
                           hspace=0.40, wspace=0.33, left=0.085, right=0.98, top=0.93, bottom=0.085)

    # Panel a uses quantitative coordinates exclusively (no background photograph).
    track = pd.read_csv(DATA / "example_centerlines.csv")
    roots = pd.read_csv(DATA / "v4_indoor_aerial_roots_master.csv")
    group = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs[0, 0], height_ratios=[1.0, 0.14], hspace=0.03, wspace=0.07
    )
    for j, stem in enumerate(("DSC_9352", "DSC_9374")):
        ax = fig.add_subplot(group[0, j])
        ax.set_aspect("equal")
        ax.set_facecolor("#F4F7F9")
        a = df_ax[df_ax["stem"] == stem].iloc[0]
        base = np.array([a["pot_base_px_x"], a["pot_base_px_y"]])
        rim = np.array([a["pot_rim_px_x"], a["pot_rim_px_y"]])
        ax.plot([base[0], rim[0]], [base[1], rim[1]], ls=":", color=SLATE, lw=0.9)
        for _, block in track[track["stem"] == stem].groupby("branch_id"):
            block_s = block.sort_values("point_index")
            ax.plot(block_s["x_px"], block_s["y_px"], color=NAVY, lw=1.45, solid_capstyle="round")
        for root in roots[roots["stem"] == stem].itertuples():
            ax.plot([root.base_x, root.tip_x], [root.base_y, root.tip_y], color=TEAL, lw=1.0)
        pt = rim + np.array([a["grav_x"], a["grav_y"]]) * 340.0
        ax.annotate("", xy=pt, xytext=rim, arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=1.1, mutation_scale=7))
        ax.scatter(*rim, s=8, color=CORAL, zorder=5)
        ax.set_title(f"{a['specimen_id']}  /  {stem[4:]}", fontsize=6.6, fontweight="bold", pad=4, color=NAVY)
        ax.set_xlim(-25, 2090)
        ax.set_ylim(1580, -50)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.plot([100, 100 + a["px_per_mm"] * 50.0], [1460, 1460], color=NAVY, lw=1.3, solid_capstyle="butt")
        ax.text(650, 1460, "50 mm", fontsize=6.0, va="center", color=NAVY)
        for sp in ax.spines.values():
            sp.set_edgecolor("#CDD8E1")
        if j == 0:
            panel_lbl(ax, "a", dx=-0.24, dy=1.10)
    key = fig.add_subplot(group[1, :])
    key.set_axis_off()
    for x, s, clr in [(0.14, "Stem axis", NAVY), (0.49, "Root chord", TEAL), (0.85, "Pot down", CORAL)]:
        key.text(x, 0.78, s, ha="center", va="center", color=clr, fontweight="bold", fontsize=6.4)
    key.text(0.50, 0.10, "Coordinates only", ha="center", va="center", fontsize=6.1, color=MUTED)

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
        fig.savefig(FIGS / f"Fig1_Coordinates_And_Observability.{ext}", dpi=300)
    plt.close(fig)


# =====================================================================
# FIGURE 2: LOWER-FLANK POLARITY, COVARIATION, PAIRED POT LINES & SPACING
# =====================================================================
def build_fig2():
    df_rt = pd.read_csv(DATA / "v4_indoor_aerial_roots_master.csv")
    df_pol = pd.read_csv(RES / "v4_3_p1a_lower_flank_polarity.csv")
    df_conf = pd.read_csv(RES / "v4_3_p1a_conflict_sensitivity.csv")
    df_pb = pd.read_csv(RES / "v4_3_p1a_perpendicular_emergence_bins.csv")
    df_ps = pd.read_csv(RES / "v4_3_p1a_perpendicular_emergence_summary.csv").iloc[0]
    df_p1a_sum = pd.read_csv(RES / "v4_3_p1a_paired_posture_summary.csv")
    df_pairs = pd.read_csv(RES / "v4_3_p1a_paired_posture_by_pot.csv")
    df_spb = pd.read_csv(RES / "v4_3_p1c_comb_spacing_by_branch.csv")
    df_spn = pd.read_csv(RES / "v4_3_p1c_comb_spacing_nulls.csv")
    df_256 = pd.read_csv(RES / "v4_3_p1b_256view_summary.csv").set_index("metric")

    fig = plt.figure(figsize=(6.30, 5.75), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.05], width_ratios=[1.04, 1.0],
                           hspace=0.38, wspace=0.46, left=0.165, right=0.98, top=0.94, bottom=0.085)

    # Panel a: Lower-flank predominance, x-axis capped at 100% with aligned right-hand counts
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, "x")
    pol_idx = df_pol.set_index("subset")
    c0 = df_conf[(df_conf["conflict_definition"] == "GeometryDefined_StemNormal_InwardLower") & (df_conf["abs_normal_hx_gt"] == 0.0)].iloc[0]

    items_a = [
        ("Primary (35)", pol_idx.loc["RedJaina_Primary_sinTheta_ge_0p45", "plant_mean_lower_pct"],
         pol_idx.loc["RedJaina_Primary_sinTheta_ge_0p45", "plant_ci95_lo_pct"], pol_idx.loc["RedJaina_Primary_sinTheta_ge_0p45", "plant_ci95_hi_pct"],
         "32/1/2", TEAL),
        ("C1 16.4 mo (26)", pol_idx.loc["RedJaina_C1_Aug2025_sinTheta_ge_0p45", "plant_mean_lower_pct"],
         pol_idx.loc["RedJaina_C1_Aug2025_sinTheta_ge_0p45", "plant_ci95_lo_pct"], pol_idx.loc["RedJaina_C1_Aug2025_sinTheta_ge_0p45", "plant_ci95_hi_pct"],
         "23/1/2", TEAL),
        ("C3 36.0 mo (9)", pol_idx.loc["RedJaina_C3_Dec2023_sinTheta_ge_0p45", "plant_mean_lower_pct"],
         pol_idx.loc["RedJaina_C3_Dec2023_sinTheta_ge_0p45", "plant_ci95_lo_pct"], pol_idx.loc["RedJaina_C3_Dec2023_sinTheta_ge_0p45", "plant_ci95_hi_pct"],
         "9/0/0", TEAL),
        ("DOF sharp (31)", pol_idx.loc["RedJaina_DOF_Sharp_sinTheta_ge_0p45", "plant_mean_lower_pct"],
         pol_idx.loc["RedJaina_DOF_Sharp_sinTheta_ge_0p45", "plant_ci95_lo_pct"], pol_idx.loc["RedJaina_DOF_Sharp_sinTheta_ge_0p45", "plant_ci95_hi_pct"],
         "27/1/3", SLATE),
        ("Excl. EXIF-8 (29)", pol_idx.loc["RedJaina_Excl_EXIF8_sinTheta_ge_0p45", "plant_mean_lower_pct"],
         pol_idx.loc["RedJaina_Excl_EXIF8_sinTheta_ge_0p45", "plant_ci95_lo_pct"], pol_idx.loc["RedJaina_Excl_EXIF8_sinTheta_ge_0p45", "plant_ci95_hi_pct"],
         "26/1/2", SLATE),
        ("Conflict (11)", c0["pot_mean_lower_pct"], np.nan, np.nan, r"9/0/2 (sign $P=0.065$)", AMBER),
    ]
    ys_a = np.arange(len(items_a))[::-1]
    ax_a.axvline(50.0, color="#475569", lw=0.85, ls="--", zorder=2)
    v_lo, v_hi = df_256.loc["pooled_lower_pct", "min"], df_256.loc["pooled_lower_pct", "max"]
    ax_a.axvspan(v_lo, v_hi, color="#CCFBF1", alpha=0.85, zorder=1)
    ax_a.text(52.0, 4.4, f"Pooled, 256 views\n{v_lo:.2f}–{v_hi:.2f}%\n32/35 pots",
              fontsize=6.0, color=TEAL, ha="left", va="center", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#5EEAD4", lw=0.6))

    for yi, (lbl, val, lo, hi, tag, col) in zip(ys_a, items_a):
        if np.isfinite(lo):
            ax_a.errorbar(val, yi, xerr=[[val - lo], [hi - val]], fmt="o", color=col, ecolor=col,
                          elinewidth=1.4, capsize=2.4, ms=4.3, zorder=4)
            ax_a.text(101.8, yi, tag, va="center", ha="left", fontsize=6.0, color=NAVY, clip_on=False)
        else:
            ax_a.scatter([val], [yi], color=col, marker="D", s=26, zorder=4)
            ax_a.text(val + 1.8, yi, tag, va="center", ha="left", fontsize=6.0, color=NAVY, clip_on=False)

    ax_a.set_yticks(ys_a); ax_a.set_yticklabels([x[0] for x in items_a], fontsize=6.2)
    ax_a.set_xlim(44, 100.5); ax_a.set_xticks([50, 60, 70, 80, 90, 100])
    ax_a.set_ylim(-0.65, len(items_a) - 0.35)
    ax_a.set_xlabel("Pot-mean lower-flank roots (%)")
    ax_a.set_title("Lower-flank bias & 256-view stability", fontsize=7.4, fontweight="bold", pad=4)
    panel_lbl(ax_a, "a", dx=-0.36, dy=1.04)

    # Panel b: ALL 328 lower-flank roots posture covariation (italic variables!)
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, "both")
    prim_r = df_rt[(df_rt["primary_for_pot"] == 1) & (df_rt["cohort_id"].isin(["C1_RedJaina_Aug2025", "C3_RedJaina_Dec2023"])) & (df_rt["is_ventral_raw"] == 1)].copy()
    x_s, y_p = prim_r["local_sin_theta"].values, prim_r["plumb_dot_g"].values
    ax_b.scatter(x_s, y_p, s=9, color=SLATE, alpha=0.35, edgecolors="none", zorder=2, label=rf"Lower roots ($n={len(prim_r)}$)")
    gx = np.linspace(0.0, 1.0, 100)
    ax_b.plot(gx, gx, color="#334155", ls="--", lw=1.0, zorder=3, label=r"Exact normal ($y=x$)")
    ax_b.plot(gx, df_ps["ols_slope"] * gx + df_ps["ols_intercept"], color=CORAL, lw=1.4, zorder=4,
              label=f"OLS {df_ps['ols_slope']:.2f} [{df_ps['ols_slope_potboot_ci95_lo']:.2f},{df_ps['ols_slope_potboot_ci95_hi']:.2f}]")
    ax_b.scatter(df_pb["median_local_sin_theta"], df_pb["median_plumb_dot_g"], s=36, facecolor=TEAL,
                 edgecolor="white", linewidth=0.7, zorder=5, label="6 acute-tilt bin medians")
    ax_b.set_xlim(-0.02, 1.04)
    ymin_b = min(-0.55, float(y_p.min()) - 0.08)
    ax_b.set_ylim(ymin_b, 1.08)
    ax_b.set_xlabel(r"Local stem inclination ($\mathrm{sin}\,\theta$)")
    ax_b.set_ylabel(r"Root downward alignment ($\mathrm{cos}\,\alpha$)")
    ax_b.set_title("Root direction covaries with posture", fontsize=7.4, fontweight="bold", pad=4)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.0, borderpad=0.24, handletextpad=0.3)
    ax_b.text(0.03, 0.96,
              rf"Med |dev| = {df_ps['median_abs_dev_from_normal_deg']:.1f}°" + "\n"
              + rf"Len vs excess: $\rho={df_ps['lt60deg_len_vs_excess_spearman_rho']:.3f}$" + "\n"
              + f"pot CI [{df_ps['lt60deg_len_vs_excess_potboot_ci95_lo']:.2f}, {df_ps['lt60deg_len_vs_excess_potboot_ci95_hi']:.2f}]",
              transform=ax_b.transAxes, fontsize=6.0, va="top", ha="left", color=NAVY,
              bbox=dict(boxstyle="round,pad=0.22", fc=LIGHT_BG, ec="#CBD5E1", lw=0.5))
    panel_lbl(ax_b, "b", dx=-0.22, dy=1.04)

    # Panel c: Paired within-plant posture WITH individual pot-level paired slope lines (26 pots!)
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c, "y")
    sub_p = df_p1a_sum[df_p1a_sum["subset"] == "Primary_SmoothGe20_AcuteTilt"].set_index("metric")
    sub_d = df_p1a_sum[df_p1a_sum["subset"] == "Direct_SameLowerRoots_Contrasts"].set_index("metric")
    cats_c = ["All roots\nobs.", "Lower\nobs.", "Lower\nsym. scat.", "Lower\nperp. null"]
    mkeys_c = ["All_roots_down_reach_mm_per_10cm", "SameLowerRoots_Obs_down_reach",
               "SameLowerRoots_SymScatter_control", "SameLowerRoots_PerpNormal_null"]
    pair_cols_c = [
        ("least_down_mm_per_10cm", "most_down_mm_per_10cm"),
        ("least_obs_lower_per_10cm", "most_obs_lower_per_10cm"),
        ("least_sym_lower_per_10cm", "most_sym_lower_per_10cm"),
        ("least_perp_lower_per_10cm", "most_perp_lower_per_10cm"),
    ]
    lo_vals = [sub_p.loc[k, "least_mean"] for k in mkeys_c]
    hi_vals = [sub_p.loc[k, "most_mean"] for k in mkeys_c]
    xc = np.arange(len(cats_c))
    w = 0.34
    ax_c.bar(xc - w / 2, lo_vals, w, color="#94A3B8", alpha=0.80, edgecolor="#1E293B", lw=0.5, label="Least inclined", zorder=2)
    ax_c.bar(xc + w / 2, hi_vals, w, color=[TEAL, SLATE, "#0284C7", CORAL], alpha=0.80, edgecolor="#1E293B", lw=0.5, label="Most inclined", zorder=2)
    # Overlay individual pot paired lines (26 pots) so heterogeneity (12 inc / 4 tie / 10 dec, median diff = 0) is transparent!
    for i, (clo, chi) in enumerate(pair_cols_c):
        x0_p, x1_p = xc[i] - w / 2, xc[i] + w / 2
        for _, rp in df_pairs.iterrows():
            v0, v1 = float(rp[clo]), float(rp[chi])
            lc = "#0F766E" if v1 > v0 + 1e-6 else ("#C2410C" if v1 < v0 - 1e-6 else "#64748B")
            ax_c.plot([x0_p, x1_p], [v0, v1], color=lc, lw=0.55, alpha=0.42, zorder=4)
            ax_c.scatter([x0_p, x1_p], [v0, v1], s=5.5, color=lc, alpha=0.50, edgecolors="none", zorder=5)
        ax_c.text(i + w / 2, hi_vals[i] + 3.0, f"{hi_vals[i] / max(0.1, lo_vals[i]):.1f}×", ha="center", va="bottom",
                  fontsize=6.0, fontweight="bold", color=NAVY,
                  bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.78), zorder=6)

    ax_c.set_xticks(xc); ax_c.set_xticklabels(cats_c, fontsize=6.1)
    ax_c.set_ylim(-2.0, 128.0)
    ax_c.set_ylabel("Downward reach (mm / 10 cm)")
    ax_c.set_title(r"Paired posture (26 pots, $L\geq 20$ mm acute)", fontsize=7.3, fontweight="bold", pad=4)
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.0, borderpad=0.22)
    d_p = sub_d.loc["DirectContrast_ObsInc_minus_PerpNullInc"]
    d_s = sub_d.loc["DirectContrast_ObsInc_minus_SymScatterInc"]
    n_p_ge05 = int(df_256.loc["paired_acute_exact_P", "n_combos_P_ge_0p05"])
    ax_c.text(0.98, 0.97,
              r"12↑ / 4= / 10↓ (med $\Delta=0$)" + "\n"
              + rf"256 views: {n_p_ge05}/256 $P\geq 0.05$" + "\n"
              + f"Obs−Perp: {d_p['mean_diff']:+.2f} ({fmt_p(d_p['exact_signflip_P'])})\n"
              + f"Obs−Sym: {d_s['mean_diff']:+.2f} ({fmt_p(d_s['exact_signflip_P'])})",
              transform=ax_c.transAxes, fontsize=6.0, va="top", ha="right", color=NAVY,
              bbox=dict(boxstyle="round,pad=0.20", fc=LIGHT_BG, ec="#CBD5E1", lw=0.5), zorder=7)
    panel_lbl(ax_c, "c", dx=-0.36, dy=1.04)

    # Panel d: Comb spacing CV against null models (italic P, d=0!)
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d, "y")
    p_sp = df_spb.groupby("specimen_id").mean(numeric_only=True)
    spn = df_spn.set_index("null_model")
    cols_d = ["cv_obs", "cv_csr_null", "cv_hardcore_1p0mm", "cv_hardcore_1p5mm", "cv_discrete_areole_lattice"]
    lbls_d = ["Obs.\n(20)", "1D CSR\n" + r"($d=0$)", "HC\n1.0 mm", "HC\n1.5 mm", "Areole\nlattice"]
    p_tags = ["—", fmt_p(spn.loc["Continuous_1D_CSR_d0", "exact_signflip_P"]),
              fmt_p(spn.loc["HardCore_MinGap_1p0mm", "exact_signflip_P"]),
              fmt_p(spn.loc["HardCore_MinGap_1p5mm", "exact_signflip_P"]),
              fmt_p(spn.loc["Discrete_Areole_Lattice", "exact_signflip_P"])]
    xd = np.arange(len(cols_d))
    bar_cols = [TEAL, CORAL, AMBER, SLATE, PURPLE]
    for i, (col, bc, pt) in enumerate(zip(cols_d, bar_cols, p_tags)):
        vals = p_sp[col].values
        mn = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
        ax_d.bar(i, mn, width=0.55, color=bc, alpha=0.82, edgecolor="#1E293B", lw=0.55, zorder=3)
        ax_d.errorbar(i, mn, yerr=se, fmt="none", ecolor="#0F172A", elinewidth=1.1, capsize=2.5, zorder=4)
        if i == 0:
            rng_j = np.random.default_rng(7)
            ax_d.scatter(np.full(len(vals), i) + rng_j.uniform(-0.14, 0.14, len(vals)), vals,
                         s=10, color="#0F172A", alpha=0.55, zorder=5)
        ax_d.text(i, mn + se + 0.04 if i > 0 else 1.29, pt if i > 0 else f"Mean {mn:.2f}",
                  ha="center", va="bottom", fontsize=6.0, color=NAVY, fontweight="bold" if i in (0, 1) else "normal")
    ax_d.set_xticks(xd); ax_d.set_xticklabels(lbls_d, fontsize=6.1)
    ax_d.set_ylim(0.0, 1.48)
    ax_d.set_ylabel("Inter-root gap CV (SD / mean)")
    n_g = int(df_spn["n_gaps_total"].iloc[0])
    ax_d.set_title(f"Comb spacing ({n_g} gaps, 24 branches)", fontsize=7.4, fontweight="bold", pad=4)
    panel_lbl(ax_d, "d", dx=-0.22, dy=1.04)

    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"Fig2_Polarity_256Views_And_Posture.{ext}", dpi=300)
    plt.close(fig)


# =====================================================================
# FIGURE 3: EXACT CLOSED-FORM COVERAGE, OVERLAP DECOMPOSITION & 256-VIEW
# =====================================================================
def build_fig3():
    df_c_all = pd.read_csv(RES / "v4_3_p1b_matched_contrasts.csv")
    df_c = df_c_all[df_c_all["domain"].str.startswith("COVERAGE")].set_index("contrast")
    df_dec = pd.read_csv(RES / "v4_3_p1b_coverage_loss_decomposition.csv").iloc[0]
    df_2x2 = pd.read_csv(RES / "v4_3_p1b_2x2_crossed_summary.csv")
    df_ws = pd.read_csv(RES / "v4_3_p1b_footprint_sensitivity.csv")
    df_256 = pd.read_csv(RES / "v4_3_p1b_256view_all_combos.csv")

    fig = plt.figure(figsize=(6.30, 5.30), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.14, 1.0], width_ratios=[1.18, 1.0],
                           hspace=0.38, wspace=0.30, left=0.19, right=0.98, top=0.94, bottom=0.09)

    # Panel a: Exact closed-form coverage contrasts (including 1.5, 1.7, 2.0 mm hard-core!)
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, "x")
    order_a = [
        ("Observed_minus_RandomExact", "Uniform random", TEAL),
        ("Observed_minus_EndpointFixedRandom", "Endpoint-fixed", TEAL),
        ("Observed_minus_HardCore1p5mm", "Hard-core 1.5 mm", SLATE),
        ("Observed_minus_HardCore1p7mm", "Hard-core 1.7 mm", MUTED),
        ("Observed_minus_AreoleLatticeExact", "Areole lattice", MUTED),
        ("Observed_minus_HardCore2p0mm", "Hard-core 2.0 mm", MUTED),
        ("Observed_minus_ReorderedGaps", "Reordered gaps", MUTED),
        ("Observed_minus_ShuffledReaches", "Shuffled reaches", MUTED),
        ("Observed_minus_EqualSpacing", "Equal spacing", CORAL),
    ]
    ya = np.arange(len(order_a))[::-1]
    ax_a.axvline(0.0, color="#475569", lw=0.85, ls="--", zorder=2)
    for yi, (key, lbl, col) in zip(ya, order_a):
        r = df_c.loc[key]
        m, lo, hi = r["mean_diff"], r["ci95_lo"], r["ci95_hi"]
        ax_a.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ecolor=col,
                      elinewidth=1.3, capsize=2.0, ms=3.8, zorder=4)
        ax_a.text(26.6, yi, f"{m:+.2f} [{lo:+.1f},{hi:+.1f}]", va="center", ha="left", fontsize=6.0, color=NAVY)
    ax_a.set_yticks(ya); ax_a.set_yticklabels([x[1] for x in order_a], fontsize=6.1)
    ax_a.set_xlim(-12.0, 47.0); ax_a.set_ylim(-0.65, len(order_a) - 0.35)
    ax_a.set_xlabel(r"Observed − comparator at 5 mm ($\mathrm{mm}^2$)")
    ax_a.set_title("5-mm coverage contrasts (exact closed-form)", fontsize=7.2, fontweight="bold", pad=4)
    panel_lbl(ax_a, "a", dx=-0.38, dy=1.04)

    # Panel b: 2x2 coverage & overlap/truncation loss decomposition
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, "y")
    c_oo = df_2x2[(df_2x2["placement"] == "Observed") & (df_2x2["orientation"] == "Observed")]["coverage_5mm_mm2"].iloc[0]
    c_ro = df_2x2[(df_2x2["placement"] == "Uniform_Random_Exact") & (df_2x2["orientation"] == "Observed")]["coverage_5mm_mm2"].iloc[0]
    c_ov = df_2x2[(df_2x2["placement"] == "Observed") & (df_2x2["orientation"] == "Vertical_Aligned")]["coverage_5mm_mm2"].iloc[0]
    c_rv = df_2x2[(df_2x2["placement"] == "Uniform_Random_Exact") & (df_2x2["orientation"] == "Vertical_Aligned")]["coverage_5mm_mm2"].iloc[0]

    xb = np.array([0, 1, 2.35, 3.35])
    vals_b = [c_ro, c_oo, c_rv, c_ov]
    ax_b.bar(xb, vals_b, width=0.72, color=["#D97706", TEAL, "#F59E0B", SLATE], edgecolor="#1E293B", lw=0.55, zorder=3)
    for x, v in zip(xb, vals_b):
        ax_b.text(x, v + 3.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=NAVY)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([r"Rand." + "\n" + r"obs. $\theta$", r"Obs." + "\n" + r"obs. $\theta$", "Rand.\nvert.", "Obs.\nvert."], fontsize=6.2)
    ax_b.set_ylim(0, 232)
    ax_b.set_ylabel(r"5-mm projected coverage ($\mathrm{mm}^2$)")
    ax_b.set_title("2×2 coverage & loss decomposition", fontsize=7.4, fontweight="bold", pad=4)
    ax_b.text(0.03, 0.96,
              f"Obs − Rand = +{df_dec['total_cov_gain_mm2']:.2f} " + r"$\mathrm{mm}^2$:" + "\n"
              + f"• Reduced overlap: +{df_dec['gain_from_reduced_overlap_mm2']:.2f} ({df_dec['overlap_share_pct']:.1f}%)\n"
              + f"• Reduced edge clip: +{df_dec['gain_from_reduced_truncation_mm2']:.2f} ({df_dec['truncation_share_pct']:.1f}%)",
              transform=ax_b.transAxes, fontsize=6.0, va="top", ha="left", color=NAVY,
              bbox=dict(boxstyle="round,pad=0.22", fc=LIGHT_BG, ec="#CBD5E1", lw=0.55))
    panel_lbl(ax_b, "b", dx=-0.20, dy=1.04)

    # Panel c: Exact closed-form footprint width sensitivity (italic w!)
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c, "both")
    wf = df_ws["footprint_mm"].values
    ax_c.plot(wf, df_ws["equal_mm2"], "s--", color=CORAL, lw=1.25, ms=4.0, label="Equal spacing (exact)")
    ax_c.plot(wf, df_ws["obs_mm2"], "o-", color=TEAL, lw=1.55, ms=4.5, label="Observed placement")
    ax_c.plot(wf, df_ws["random_exact_mm2"], "^:", color=AMBER, lw=1.35, ms=4.2, label="Uniform random (exact)")
    ax_c.fill_between(wf, df_ws["random_exact_mm2"], df_ws["obs_mm2"], color="#CCFBF1", alpha=0.55)
    ax_c.set_xlabel(r"Footprint width $w$ (mm)")
    ax_c.set_ylabel(r"Projected coverage ($\mathrm{mm}^2$)")
    ax_c.set_title("Coverage across footprint widths", fontsize=7.4, fontweight="bold", pad=4)
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.0, borderpad=0.24)
    panel_lbl(ax_c, "c", dx=-0.38, dy=1.04)

    # Panel d: 256-view coverage-gain distribution
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d, "y")
    cg = df_256["cov_obs_minus_rand_mm2"].values
    ax_d.hist(cg, bins=16, color=TEAL, edgecolor="white", lw=0.55, alpha=0.88, zorder=3)
    ax_d.axvline(0.0, color=CORAL, ls="--", lw=1.0, zorder=2)
    ax_d.axvline(np.median(cg), color=NAVY, ls="-", lw=1.2, zorder=4)
    ax_d.set_xlim(-0.8, max(15.2, cg.max() + 1.2))
    ax_d.set_ylim(0, 82)
    ax_d.set_xlabel(r"Obs − Random coverage gain ($\mathrm{mm}^2$)")
    ax_d.set_ylabel(r"Photo selections ($n = 256$)")
    ax_d.set_title("256 single-photo selections", fontsize=7.4, fontweight="bold", pad=4)
    # x = 0.0 is at axes fraction ~0.05; placing box at x = 0.11 leaves wide clean margin right of the dashed line!
    ax_d.text(0.11, 0.94,
              f"256/256 positive\nRange: +{cg.min():.2f} to +{cg.max():.2f} " + r"$\mathrm{mm}^2$" + "\n"
              + f"Median: +{np.median(cg):.2f} " + r"$\mathrm{mm}^2$",
              transform=ax_d.transAxes, fontsize=6.0, va="top", ha="left", color=NAVY,
              bbox=dict(boxstyle="round,pad=0.22", fc=LIGHT_BG, ec="#CBD5E1", lw=0.55), zorder=5)
    panel_lbl(ax_d, "d", dx=-0.20, dy=1.04)

    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"Fig3_Coverage_Overlap_And_Nulls.{ext}", dpi=300)
    plt.close(fig)


# =====================================================================
# FIGURE 4: MODELED RELIEF, NEWLY SPANNED GAP DECOMPOSITION, EXACT STEP
#           CLEARANCE FUNCTION (12 mm REVERSAL) & 256-VIEW STABILITY
# =====================================================================
def build_fig4():
    df_c_all = pd.read_csv(RES / "v4_3_p1b_matched_contrasts.csv")
    df_c = df_c_all[df_c_all["domain"] == "RELIEF_6_18mm"].set_index("contrast")
    df_fc = pd.read_csv(RES / "v4_3_p1b_gap_spanning_decomposition.csv")
    df_ctrl = pd.read_csv(RES / "v4_3_p1b_paired_placement_controls.csv").set_index("placement_control")
    df_cont = pd.read_csv(RES / "v4_3_p1b_continuous_clearance_audit.csv").set_index("regime")
    df_step = pd.read_csv(RES / "v4_3_p1b_hsub_stepfunction.csv")
    df_h = pd.read_csv(RES / "v4_3_p1b_hsub_curves.csv")
    df_256 = pd.read_csv(RES / "v4_3_p1b_256view_all_combos.csv")

    fig = plt.figure(figsize=(6.30, 5.75), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.10, 1.0], width_ratios=[1.16, 1.0],
                           hspace=0.38, wspace=0.30, left=0.195, right=0.98, top=0.94, bottom=0.085)

    # Panel a: Modeled relief contrasts (italic f*=0.71!)
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, "x")
    order_r = [
        ("VerticalObsPos_minus_Observed", "Vert. − Observed", TEAL),
        ("VerticalObsPos_minus_Apical25", "Vert. − Apical 25%", TEAL),
        ("VerticalObsPos_minus_IdealSingleProp", r"Vert. − Ideal ($f^*=0.71$)", SLATE),
        ("HalfVertical_minus_Apical25", "Half-vert. − Apical", SLATE),
        ("IdealSingleProp_f0p71_minus_Observed", r"Ideal ($f^*=0.71$) − Obs.", AMBER),
        ("Observed_minus_RandomExact", "Obs. − Uniform rand.", MUTED),
        ("Apical25_minus_Observed", "Apical 25% − Obs.", MUTED),
        ("Basal25_minus_Observed", "Basal 25% − Obs.", CORAL),
    ]
    ya = np.arange(len(order_r))[::-1]
    ax_a.axvline(0.0, color="#475569", lw=0.85, ls="--", zorder=2)
    for yi, (key, lbl, col) in zip(ya, order_r):
        r = df_c.loc[key]
        m, lo, hi = r["mean_diff"], r["ci95_lo"], r["ci95_hi"]
        ax_a.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ecolor=col,
                      elinewidth=1.35, capsize=2.2, ms=4.0, zorder=4)
        ax_a.text(10.2, yi, f"{m:+.2f} [{lo:+.1f},{hi:+.1f}]", va="center", ha="left", fontsize=6.0, color=NAVY)
    ax_a.set_yticks(ya); ax_a.set_yticklabels([x[1] for x in order_r], fontsize=6.4)
    ax_a.set_xlim(-20.0, 25.5); ax_a.set_ylim(-0.65, len(order_r) - 0.35)
    ax_a.set_xlabel("Modeled moment-relief difference (pp)")
    ax_a.set_title("Modeled relief (4 clearances, 24 pots)", fontsize=7.2, fontweight="bold", pad=4)
    panel_lbl(ax_a, "a", dx=-0.40, dy=1.04)

    # Panel b: Newly spanned gap decomposition + paired-placement controls!
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, "x")
    fc_cl = df_fc[df_fc["clearance_label"] != "EqualWeight_4Clearances_6_10_14_18mm"].copy()
    fc_pool = df_fc[df_fc["clearance_label"] == "EqualWeight_4Clearances_6_10_14_18mm"].iloc[0]
    yb = np.arange(len(fc_cl))[::-1]
    ax_b.barh(yb, fc_cl["newly_spanned_gain_pp"], height=0.52, color=TEAL, edgecolor="white", lw=0.5,
              label="Newly spanned gap", zorder=3)
    ax_b.barh(yb, fc_cl["better_support_gain_pp"], left=fc_cl["newly_spanned_gain_pp"], height=0.52,
              color=SLATE, edgecolor="white", lw=0.5, label="Better existing support", zorder=3)
    for yi, (_, r) in zip(yb, fc_cl.iterrows()):
        ax_b.text(r["total_gain_pp"] + 0.35, yi, f"+{r['total_gain_pp']:.2f} pp ({r['newly_spanned_share_pct']:.0f}%)",
                  va="center", ha="left", fontsize=6.0, fontweight="bold", color=NAVY)
    ax_b.set_yticks(yb); ax_b.set_yticklabels(fc_cl["clearance_label"].tolist(), fontsize=6.4)
    ax_b.set_xlim(0, 21.2); ax_b.set_ylim(-2.15, 4.15)
    ax_b.set_xlabel("Vertical − Observed relief gain (pp)")
    ax_b.set_title("Newly spanned gap decomposition", fontsize=7.4, fontweight="bold", pad=4)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.0, borderpad=0.22)
    u_med = df_ctrl.loc["Independent_Uniform_Positions", "sim_median_share_pct"]
    p_med = df_ctrl.loc["Permute_All_Positions_WithinBranch", "sim_median_share_pct"]
    ax_b.text(0.50, 0.025,
              f"4-clearance avg: {fc_pool['newly_spanned_share_pct']:.1f}% [95% CI {fc_pool['share_ci95_lo_pct']:.1f}–{fc_pool['share_ci95_hi_pct']:.1f}%]\n"
              f"Newly spanned: {int(fc_pool['spanned_obs_count'])} → {int(fc_pool['spanned_vert_count'])} / {int(fc_pool['n_combos'])} (+{fc_pool['newly_spanned_gain_pp']:.2f} of +{fc_pool['total_gain_pp']:.2f} pp)\n"
              f"Rand. pos. controls: {u_med:.1f}% (unif.), {p_med:.1f}% (perm.)",
              transform=ax_b.transAxes, fontsize=6.0, va="bottom", ha="center", color=TEAL, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#5EEAD4", lw=0.75))
    panel_lbl(ax_b, "b", dx=-0.18, dy=1.04)

    # Panel c: EXACT piecewise-constant clearance step function (2–30 mm) + 12 mm reversal annotation!
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c, "both")
    ax_c.axvspan(6.0, 18.0, color="#F0FDFA", alpha=0.85, zorder=1)
    # Build exact step-function vertices from h_lo..h_hi
    hx = np.append(df_step["h_lo_mm"].values, df_step["h_hi_mm"].values[-1])
    for col, clbl, cc, ls, lw in [
        ("rel_vert_pct", "Vertical (obs. pos.)", TEAL, "-", 1.45),
        ("rel_ideal_pct", r"Ideal prop ($f^*=0.71$)", PURPLE, "--", 1.15),
        ("rel_apical_pct", r"Apical 25% (obs. $\theta$)", SLATE, "-.", 1.15),
        ("rel_obs_pct", "Observed", NAVY, "-", 1.35),
    ]:
        vy = np.append(df_step[col].values, df_step[col].values[-1])
        ax_c.step(hx, vy, where="post", linestyle=ls, color=cc, lw=lw, label=clbl, zorder=4)
    # Plot focal 4 clearances as crisp markers on Vertical curve
    h_obs_4 = df_h[(df_h["condition"] == "vertical_obs_pos") & (df_h["h_sub_mm"].isin([6.0, 10.0, 14.0, 18.0]))]
    ax_c.scatter(h_obs_4["h_sub_mm"], h_obs_4["plant_mean_relief_pct"], s=18, color=TEAL, edgecolor="white", lw=0.5,
                 zorder=5, label="Focal 4 gaps (vert.)")
    # Distinguish observed, vertical, and apical placement at 12 mm.
    o12 = df_h[(df_h["condition"] == "obs") & (df_h["h_sub_mm"] == 12.0)]["plant_mean_relief_pct"].iloc[0]
    v12 = df_h[(df_h["condition"] == "vertical_obs_pos") & (df_h["h_sub_mm"] == 12.0)]["plant_mean_relief_pct"].iloc[0]
    a12 = df_h[(df_h["condition"] == "apical25_pos") & (df_h["h_sub_mm"] == 12.0)]["plant_mean_relief_pct"].iloc[0]
    ax_c.scatter([12.0], [v12], s=18, color=CORAL, edgecolor="white", lw=0.5, zorder=6)
    ax_c.annotate(f"12 mm exception\nObs. {o12:.2f}%  Vert. {v12:.2f}%\nApical 25%: {a12:.2f}%", xy=(12.0, v12), xytext=(15.5, 31.0),
                  fontsize=6.0, color=CORAL, fontweight="bold", ha="left",
                  arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.8), zorder=6)

    c618 = df_cont.loc["Continuous_Uniform_6_18mm"]
    ax_c.text(12.0, 90.0, f"Focal 6–18 mm\n(cont.: +{c618['vert_minus_obs_pp']:.2f} pp,\n{c618['newly_spanned_share_pct']:.1f}%)",
              ha="center", va="top", fontsize=6.0, color=TEAL, fontweight="bold")
    ax_c.set_xlim(1.5, 30.5); ax_c.set_ylim(-2.0, 96.0)
    ax_c.set_xlabel(r"Host clearance threshold $h_{\mathrm{sub}}$ (mm)")
    ax_c.set_ylabel("Modeled peak moment relief (%)")
    ax_c.set_title(r"Exact clearance step curves ($h_{\mathrm{sub}}=2$–30 mm)", fontsize=7.2, fontweight="bold", pad=4)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.0, borderpad=0.22, handlelength=1.7)
    panel_lbl(ax_c, "c", dx=-0.40, dy=1.04)

    # Panel d: 256-view newly-spanned share vs vertical relief gain
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d, "both")
    gx = df_256["rel_vert_minus_obs_pp"].values
    gy = df_256["newly_spanned_share_pct"].values
    ax_d.scatter(gx, gy, s=14, color=TEAL, alpha=0.55, edgecolors="#0F172A", linewidths=0.25, zorder=3)
    ax_d.axvline(np.median(gx), color=SLATE, ls="--", lw=0.9)
    ax_d.axhline(np.median(gy), color=SLATE, ls="--", lw=0.9)
    ax_d.set_xlim(gx.min() - 0.35, gx.max() + 0.35)
    ax_d.set_ylim(90.5, 99.6)
    ax_d.set_xlabel("Vertical − Observed relief gain (pp)")
    ax_d.set_ylabel("Newly spanned share (%)")
    ax_d.set_title("256 photo selections: stability", fontsize=7.4, fontweight="bold", pad=4)
    ax_d.text(0.04, 0.05,
              f"All 256/256 combinations:\nGain: +{gx.min():.2f} to +{gx.max():.2f} pp\nNewly spanned: {gy.min():.1f}–{gy.max():.1f}%",
              transform=ax_d.transAxes, fontsize=6.0, va="bottom", ha="left", color=NAVY,
              bbox=dict(boxstyle="round,pad=0.22", fc=LIGHT_BG, ec="#CBD5E1", lw=0.55))
    panel_lbl(ax_d, "d", dx=-0.18, dy=1.04)

    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"Fig4_Support_GapSpanning_And_256Views.{ext}", dpi=300)
    plt.close(fig)


# =====================================================================
# FIGURE S1 (SI): SECONDARY SPINE 2D/3D (EXACT CONTINUOUS RADIAL APPROACH)
# =====================================================================
def build_fig_s1():
    df_sp = pd.read_csv(DATA / "indoor_spine_armor_by_plant.csv")
    df_iso = pd.read_csv(RES / "v4_3_si_spine_3d_isovolume.csv")
    df_ph = pd.read_csv(DATA / "phantom_3d_vs_2d_penetration.csv")

    fig = plt.figure(figsize=(6.30, 5.25), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.0],
                           hspace=0.38, wspace=0.28, left=0.095, right=0.98, top=0.94, bottom=0.09)

    # Panel a: Empirical 2D circular probe curves across 4 cohorts
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, "both")
    r_cols = ["P_acc_0p25mm", "P_acc_0p5mm", "P_acc_0p75mm", "P_acc_1p0mm", "P_acc_1p5mm", "P_acc_2p0mm", "P_acc_3p0mm", "P_acc_4p0mm", "P_acc_6p0mm", "P_acc_8p0mm"]
    avail_cols = [c for c in r_cols if c in df_sp.columns]
    rv_use = np.array([float(c.replace("P_acc_", "").replace("mm", "").replace("p", ".")) for c in avail_cols])
    coh_cfg = [
        ("C1_RedJaina_Aug2025", r"C1 'Red Jaina' (16.4 mo, $n=28$)", TEAL, "-"),
        ("C2_RedJaina_Nov2024", r"C2 'Red Jaina' (24.4 mo, $n=1$)", PURPLE, "-."),
        ("C3_RedJaina_Dec2023", r"C3 'Red Jaina' (36.0 mo, $n=9$)", SLATE, "--"),
        ("C4_Hmegalanthus_Mar2023", r"C4 $\mathit{S.\ megalanthus}$ (44.5 mo, $n=3$)", CORAL, "-"),
    ]
    for cid, clbl, cc, ls in coh_cfg:
        g = df_sp[df_sp["cohort_id"] == cid]
        meds = [g[c].median() * 100.0 for c in avail_cols]
        ax_a.plot(rv_use, meds, marker="o", ms=3.2, color=cc, ls=ls, lw=1.4, label=clbl)
    ax_a.set_xlabel(r"2D circular probe radius $R$ (mm)")
    ax_a.set_ylabel("2D silhouette clearance (%)")
    ax_a.set_title("Empirical 2D circular-probe index", fontsize=7.4, fontweight="bold", pad=4)
    ax_a.set_ylim(-3, 108)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.0, borderpad=0.24)
    panel_lbl(ax_a, "a", dx=-0.16, dy=1.04)

    # Panel b: 44-pair 3D vs 2D phantom projection comparison
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, "both")
    pretty_m = {
        "RedJaina_Juvenile_Dense": r"$\mathit{H.\ polyrhizus}$ juvenile (dense)",
        "IsoVolume_Sparse_Counterfactual": "Iso-volume sparse model",
        "Smegalanthus_Juvenile_Whip": r"$\mathit{S.\ megalanthus}$ juvenile (whip)",
        "Adult_3Wing_Cladode": "Adult three-wing cladode",
    }
    unique_m = list(df_ph["morphotype"].unique())
    pal_b = [(TEAL, "o"), (SLATE, "s"), (CORAL, "^"), (AMBER, "D")]
    for idx_m, mt in enumerate(unique_m):
        g = df_ph[df_ph["morphotype"] == mt]
        cc, mk = pal_b[idx_m % len(pal_b)]
        ax_b.scatter(g["P_access_3D_mean"] * 100.0, g["P_access_2D_mean"] * 100.0,
                     s=22, color=cc, marker=mk, alpha=0.88, edgecolor="#0F172A", lw=0.35,
                     label=pretty_m.get(mt, mt.replace("_", " ")), zorder=4)
    ax_b.plot([0, 100], [0, 100], "--", color="#475569", lw=0.9, zorder=2)
    ax_b.set_xlim(-3, 103); ax_b.set_ylim(-3, 103)
    ax_b.set_xlabel("3D spherical occupancy (%)")
    ax_b.set_ylabel("2D silhouette projection (%)")
    ax_b.set_title("44-pair 3D vs 2D projection bias", fontsize=7.4, fontweight="bold", pad=4)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.0, borderpad=0.24)
    panel_lbl(ax_b, "b", dx=-0.16, dy=1.04)

    # Panel c: Exact continuous analytical ray-to-segment radial approach!
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c, "both")
    iso_styles = [
        ("Observed_RedJaina_Dense88", "Dense 88 (100% base)", TEAL),
        ("IsoVol_ConstRadius_Sparse33", r"Sparse 33 ($V\propto L$)", SLATE),
        ("IsoVol_SelfSimilar_Sparse33", r"Sparse 33 ($V\propto L^3$)", PURPLE),
        ("Observed_Smegalanthus_Whip", "Sparse whip (~10%)", CORAL),
    ]
    for dname, dlbl, dc in iso_styles:
        g = df_iso[df_iso["design"] == dname].sort_values("probe_radius_mm")
        ax_c.plot(g["probe_radius_mm"], g["P_final_3D"] * 100.0, "-", color=dc, lw=1.45, label=dlbl)
        ax_c.plot(g["probe_radius_mm"], g["P_radial_path_3D"] * 100.0, "--", color=dc, lw=1.05, alpha=0.82)
    ax_c.set_xlabel(r"3D spherical probe radius $R$ (mm)")
    ax_c.set_ylabel("3D geometric clearance (%)")
    ax_c.set_title("3D model: final (solid) vs radial (dash)", fontsize=7.3, fontweight="bold", pad=4)
    ax_c.set_ylim(-3, 105)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.0, borderpad=0.24)
    panel_lbl(ax_c, "c", dx=-0.16, dy=1.04)

    # Panel d: 41-pot morphospace with R50 <= 0.25 mm open symbols
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d, "both")
    for cid, clbl, cc, mk in [
        ("C1_RedJaina_Aug2025", "C1 'Red Jaina'", TEAL, "o"),
        ("C2_RedJaina_Nov2024", "C2 'Red Jaina'", PURPLE, "D"),
        ("C3_RedJaina_Dec2023", "C3 'Red Jaina'", SLATE, "s"),
        ("C4_Hmegalanthus_Mar2023", r"C4 $\mathit{S.\ megalanthus}$", CORAL, "^"),
    ]:
        g = df_sp[df_sp["cohort_id"] == cid]
        fl = g["R50_2D_mm"] <= 0.2501
        if (~fl).any():
            ax_d.scatter(g.loc[~fl, "areole_spacing_over_w"], g.loc[~fl, "AUC_2D"], s=28, facecolor=cc, edgecolor="#0F172A", lw=0.45, marker=mk, label=clbl, zorder=4)
        if fl.any():
            ax_d.scatter(g.loc[fl, "areole_spacing_over_w"], g.loc[fl, "AUC_2D"], s=28, facecolor="white", edgecolor=cc, lw=1.0, marker=mk, label=clbl if not (~fl).any() else None, zorder=4)
    ax_d.set_xlabel(r"Normalized areole spacing ($\Delta s / w$)")
    ax_d.set_ylabel(r"2D accessibility index ($\mathrm{AUC}_{\mathrm{2D}}$)")
    ax_d.set_title(r"41-pot morphospace (open: $R_{50}\leq 0.25$ mm)", fontsize=7.2, fontweight="bold", pad=4)
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.0, borderpad=0.24)
    panel_lbl(ax_d, "d", dx=-0.16, dy=1.04)

    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"FigS1_SI_Spine_Geometry_And_3DRadial.{ext}", dpi=300)
    plt.close(fig)



def main():
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig_s1()
    print(f"Generated 5 quantitative figure pairs in {FIGS}")


if __name__ == "__main__":
    main()

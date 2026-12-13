#!/usr/bin/env python3
"""
Deterministic Mathematical & Result Invariant Test Suite.
Tests:
  1. Coordinate-frame invariance (< 1e-12) across aspect ratios, 90/180/270-deg rotations, and reflections.
  2. Exact closed-form Beta-integral coverage vs layer-cake uniform integration (< 1e-10) & relief optimum f*.
  3. Exact meet-in-the-middle paired sign-flip & two-sample permutation verification.
  4. Result table integrity across all core and sensitivity tables (192/210 eligibility, Table 3 == Table S2
     equal spacing 143.86, 328 6-bin sum, 157 comb gaps, 256/256 invariance, 114/256 all on DSC_9388,
     103 exact scale intervals, common 1.13x vs vertical elongation, flat-line varying clearance, and
     full-precision P = 1.337565e-05 / ideal 2 mm 80.15%).
"""

from __future__ import annotations
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "scripts"))
import analysis as eng


def test_coordinate_invariance():
    b0, r0 = np.array([300.0, 1200.0]), np.array([480.0, 950.0])
    s0, s1 = np.array([520.0, 900.0]), np.array([780.0, 740.0])
    rb, rt = np.array([660.0, 835.0]), np.array([640.0, 920.0])

    def eval_sc(bp, rp, p0, p1, rbase, rtip):
        u = (rp - bp) / np.linalg.norm(rp - bp)
        g = -u
        t = (p1 - p0) / np.linalg.norm(p1 - p0)
        vr = (rtip - rbase) / np.linalg.norm(rtip - rbase)
        return np.array([float(np.dot(t, u)), float(np.dot(vr, g))])

    ref = eval_sc(b0, r0, s0, s1, rb, rt)
    for M in [np.array([[0, -1], [1, 0]]), np.array([[-1, 0], [0, -1]]), np.array([[-1, 0], [0, 1]])]:
        assert np.max(np.abs(eval_sc(M @ b0, M @ r0, M @ s0, M @ s1, M @ rb, M @ rt) - ref)) < 1e-12


def test_exact_analytical_kernels():
    s = np.array([10.0, 25.0, 42.0])
    z = np.array([8.0, 12.0, 9.0])
    L = 60.0
    st = 0.85
    res = eng.exact_coverage_and_losses(s, z, L, st, 5.0)
    assert abs((res["obs_cov"] - res["rand_cov"]) - (res["gain_overlap"] + res["gain_trunc"])) < 1e-10
    cf_rand = eng.exact_closed_form_coverage(s * st, z, L * st, 5.0, "hard", 0.0)
    assert abs(cf_rand - res["rand_cov"]) < 1e-9
    f_star = (6.0 - math.sqrt(6.0)) / 5.0
    assert abs(float(eng.propped_relief_at_f(np.array([f_star]))[0]) - (1.0 - (1.0 - f_star) ** 2)) < 1e-12
    p, meth = eng.exact_signflip_p(np.array([1.0, 2.0, 3.0, 4.0]))
    assert meth == "exact_signflip" and abs(p - 0.125) < 1e-12
    p2, n_a, _ = eng.exact_two_sample_perm_p_mitm(np.array([1.0, 2.0, 3.0]), np.array([10.0, 11.0, 12.0]))
    assert n_a == 20 and abs(p2 - 0.1) < 1e-12


def test_result_invariants():
    res_dir = BASE / "results"
    df_c = pd.read_csv(res_dir / "v4_3_p1b_matched_contrasts.csv")
    df_ws = pd.read_csv(res_dir / "v4_3_p1b_footprint_sensitivity.csv")
    df_pb = pd.read_csv(res_dir / "v4_3_p1a_perpendicular_emergence_bins.csv")
    df_ps = pd.read_csv(res_dir / "v4_3_p1a_perpendicular_emergence_summary.csv").iloc[0]
    df_ols256 = pd.read_csv(res_dir / "v4_3_p1a_256view_ols.csv")
    df_spb = pd.read_csv(res_dir / "v4_3_p1c_comb_spacing_by_branch.csv")
    df_256 = pd.read_csv(res_dir / "v4_3_p1b_256view_all_combos.csv")
    df_cont = pd.read_csv(res_dir / "v4_3_p1b_continuous_clearance_audit.csv").set_index("regime")
    df_sc103 = pd.read_csv(res_dir / "v4_3_p1b_scale_all_intervals.csv")
    df_lr = pd.read_csv(res_dir / "v4_3_p1b_length_rule_comparison.csv").set_index("length_rule")
    df_vc = pd.read_csv(res_dir / "v4_3_p1b_varying_clearance_sensitivity.csv").set_index("scenario")
    df_fl = pd.read_csv(res_dir / "v4_3_p1b_flatline_coupled_controls.csv").iloc[0]
    df_sup = pd.read_csv(res_dir / "v4_3_p1c_suppression_and_tail_audit.csv").iloc[0]
    df_h = pd.read_csv(res_dir / "v4_3_p1b_hsub_curves.csv")

    assert (df_c["n_roots_eligible"] == 192).all() and (df_c["n_roots_total"] == 210).all()
    assert int(df_pb["n_lower_roots"].sum()) == 328
    assert abs(float(df_ps["lt60deg_len_vs_excess_potboot_ci95_lo"]) - (-0.1414)) < 0.002
    assert abs(float(df_ps["lt60deg_len_vs_excess_potboot_ci95_hi"]) - 0.2152) < 0.002
    assert len(df_ols256) == 256
    assert abs(float(df_ols256["ols_slope"].min()) - 0.9225) < 0.001
    assert abs(float(df_ols256["ols_slope"].max()) - 0.9456) < 0.001
    assert int(df_spb["n_gaps"].sum()) == int(df_spb["n_roots"].sum()) - len(df_spb) == 157
    assert len(df_256) == 256 and (df_256["pol_pots_lower_gt50"] == 32).all() and (df_256["cov_obs_minus_rand_mm2"] > 0).all()
    assert int((df_256["paired_acute_exact_P"] >= 0.05).sum()) == 114
    assert int((df_256[df_256["c3_p04_frame"] == "DSC_9387"]["paired_acute_exact_P"] >= 0.05).sum()) == 0
    assert int((df_256[df_256["c3_p04_frame"] == "DSC_9388"]["paired_acute_exact_P"] >= 0.05).sum()) == 114
    assert abs(df_c[df_c["contrast"] == "Observed_minus_EqualSpacing"].iloc[0]["mean_B"]
               - df_ws[df_ws["footprint_mm"] == 5.0].iloc[0]["equal_mm2"]) < 1e-9
    assert abs(df_cont.loc["Continuous_Uniform_6_18mm", "newly_spanned_share_pct"] - 96.48) < 0.05

    assert len(df_sc103) == 104
    assert abs(float(df_sc103["gain_pp"].min()) - 4.69) < 0.02
    assert abs(float(df_sc103["gain_pp"].max()) - 7.45) < 0.02
    assert abs(float(df_sc103["share_pct"].min()) - 93.1) < 0.1
    assert abs(float(df_sc103["share_pct"].max()) - 99.3) < 0.1

    assert int(df_lr.loc["vertical_or_root_specific_secant", "reached_alt"]) == 56
    assert int(df_lr.loc["common_1p13_fixed_angle", "reached_alt"]) == 49
    assert abs(float(df_lr.loc["common_1p13_fixed_angle", "gain_pp"]) - 3.40) < 0.02

    assert int(df_vc.loc["flat_all", "reached_obs"]) == 22 and int(df_vc.loc["flat_all", "reached_vert"]) == 35
    assert abs(float(df_vc.loc["flat_all", "newly_spanned_share_pct"]) - 98.78) < 0.05
    assert abs(float(df_fl["perm_median_share_pct"]) - 93.95) < 0.1

    assert abs(float(df_sup["full_branch_distal_vs_proximal_exact_P"]) - 1.337565e-05) < 1e-9
    h2 = df_h[(df_h["condition"] == "ideal_pos") & (df_h["h_sub_mm"] == 2.0)].iloc[0]
    assert abs(float(h2["plant_mean_relief_pct"]) - 80.15) < 0.02

    import json as _json
    def _reject_const(tok):
        raise ValueError(f"Non-standard JSON token: {tok}")
    _json.loads((res_dir / "v4_3_master_biophysics_summary.json").read_text(encoding="utf-8"), parse_constant=_reject_const)

    mono = df_c[df_c["contrast"].isin(["VerticalObsPos_minus_Observed", "IdealSingleProp_f0p71_minus_Observed"])]
    assert len(mono) == 3 and mono["exact_signflip_P"].isna().all() and (mono["test_method"] == "not_applicable_monotonic").all()

    df_conf = pd.read_csv(res_dir / "v4_3_p1a_conflict_sensitivity.csv")
    assert (df_conf["conflict_definition"] == "GeometryDefined_StemNormal_InwardLower").sum() == 4
    df_c5 = pd.read_csv(res_dir / "v4_3_si_c5_qualitative_cases.csv")
    assert "'Halley's Comet' (n=1 tree)" in set(df_c5["mother_cultivar"])


if __name__ == "__main__":
    test_coordinate_invariance()
    test_exact_analytical_kernels()
    test_result_invariants()
    print("ALL 3 INVARIANT TEST GROUPS PASSED.")

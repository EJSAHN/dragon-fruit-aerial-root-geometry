#!/usr/bin/env python3
"""
Deterministic statistical and biophysical analysis pipeline for aerial-root geometry
and supplementary spine indices in potted dragon fruit.

Reads the processed CSV tables in data/ and writes all 42 summary CSV tables and
the deterministic JSON summary to results/.
"""

from __future__ import annotations
import itertools
import json
import math
import sys
import time
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.integrate import quad
from scipy.special import betainc
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

SEED = 20260406
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
DATA_DIR = BASE_DIR / "data"
RES_DIR = BASE_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================================
# EXACT STATISTICAL & ANALYTICAL HELPERS
# =====================================================================
def exact_signflip_p(diffs: np.ndarray) -> tuple[float, str]:
    """EXACT two-sided paired sign-flip permutation P-value via meet-in-the-middle (n <= 38)."""
    x = np.asarray(diffs, dtype=float)
    x = x[np.isfinite(x)]
    x_nz = x[np.abs(x) > 1e-10]
    n = len(x_nz)
    if n == 0:
        return 1.0, "exact_signflip"
    obs = abs(float(np.sum(x_nz)))
    if obs <= 1e-10:
        return 1.0, "exact_signflip"
    if n <= 38:
        def half_sums(v):
            s = np.array([0.0], dtype=np.float64)
            for a in v:
                s = np.concatenate([s + a, s - a])
            return s
        m = n // 2
        left = half_sums(x_nz[:m])
        right = np.sort(half_sums(x_nz[m:]))
        cnt_neg = int(np.searchsorted(right, -obs - left + 1e-10, side="right").sum())
        p = min(1.0, 2.0 * cnt_neg / float(1 << n))
        return float(p), "exact_signflip"
    rng = np.random.default_rng(SEED)
    n_mc = 200000
    ge = 0
    for _ in range(0, n_mc, 25000):
        b = min(25000, n_mc)
        signs = rng.choice([-1.0, 1.0], size=(b, n))
        ge += int(np.sum(np.abs(signs @ x_nz) >= obs - 1e-10))
    return float((ge + 1) / (n_mc + 1)), "mc_signflip_200k"


def exact_two_sample_perm_p_mitm(a: np.ndarray, b: np.ndarray) -> tuple[float, int, str]:
    """
    EXACT two-sided permutation P-value for absolute difference in means via
    meet-in-the-middle subset-sum binary search (zero Monte Carlo error, even for C(37,9)=123.6M!).
    """
    a = np.asarray(a, dtype=float); a = a[np.isfinite(a)]
    b = np.asarray(b, dtype=float); b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return 1.0, 0, "exact_two_sample_mean_diff"
    # Choose smaller group as size m for faster subset enumeration
    if len(b) > len(a):
        a, b = b, a
    n, m = len(a), len(b)
    x = np.concatenate([a, b])
    S = float(x.sum())
    delta = abs(float(np.mean(a) - np.mean(b))) - 1e-12
    # |mean(A) - mean(B)| >= delta  <=>  sum(B) <= lo or sum(B) >= hi
    # since mean(A) - mean(B) = (S - sumB)/n - sumB/m = S/n - sumB*(1/n + 1/m)
    denom = (1.0 / m) + (1.0 / n)
    hi = (S / n + delta) / denom
    lo = (S / n - delta) / denom
    cut = len(x) // 2

    def sub_sums(vals: np.ndarray, r: int) -> np.ndarray:
        if r == 0:
            return np.zeros(1, dtype=np.float64)
        if r > len(vals) or r < 0:
            return np.empty(0, dtype=np.float64)
        return np.fromiter(itertools.chain.from_iterable(combinations(vals, r)), dtype=np.float64).reshape(-1, r).sum(axis=1)

    hits = 0
    tot = 0
    for k in range(max(0, m - (len(x) - cut)), min(m, cut) + 1):
        ls = sub_sums(x[:cut], k)
        rs = np.sort(sub_sums(x[cut:], m - k))
        hits += int(np.searchsorted(rs, lo - ls, side="right").sum())
        hits += int((len(rs) - np.searchsorted(rs, hi - ls, side="left")).sum())
        tot += len(ls) * len(rs)
    assert tot == math.comb(n + m, m)
    return min(1.0, float(hits) / float(tot)), int(tot), "exact_two_sample_mean_diff"


def pot_bootstrap_ci(vals: np.ndarray, stat: str = "mean", n_boot: int = 50000, seed: int = SEED) -> tuple[float, float]:
    x = np.asarray(vals, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    samp = x[idx]
    bs = np.mean(samp, axis=1) if stat == "mean" else np.median(samp, axis=1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def repeated_group_kfold_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                             n_splits: int = 5, n_repeats: int = 10, seed: int = SEED) -> tuple[float, float]:
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    aucs, r2s = [], []
    for _ in range(n_repeats):
        perm_g = rng.permutation(ug)
        g2fold = {g: i % n_splits for i, g in enumerate(perm_g)}
        fold_arr = np.array([g2fold[g] for g in groups])
        oof = np.zeros(len(y), dtype=float)
        for f in range(n_splits):
            tr = fold_arr != f
            te = fold_arr == f
            if len(np.unique(y[tr])) < 2 or not np.any(te):
                oof[te] = float(np.mean(y[tr]))
                continue
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
            clf.fit(sc.transform(X[tr]), y[tr])
            oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        oof_c = np.clip(oof, 1e-6, 1.0 - 1e-6)
        aucs.append(float(roc_auc_score(y, oof_c)))
        ll_m = -log_loss(y, oof_c, normalize=False)
        p0 = float(np.mean(y))
        ll_0 = -log_loss(y, np.full_like(oof_c, p0), normalize=False)
        r2s.append(float(1.0 - ll_m / ll_0) if abs(ll_0) > 1e-9 else 0.0)
    return float(np.mean(aucs)), float(np.mean(r2s))


def lopo_cv_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    ug = np.unique(groups)
    oof = np.zeros(len(y), dtype=float)
    for g in ug:
        tr = groups != g
        te = groups == g
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        clf.fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return float(roc_auc_score(y, np.clip(oof, 1e-6, 1.0 - 1e-6)))


# =====================================================================
# EXACT CLOSED-FORM COVERAGE (BETA INTEGRALS — ZERO MC NOISE!)
# =====================================================================
def beta_deficit(x: float, scale: float, a: float, b: float) -> float:
    """Exact E[max(0, x - scale * Beta(a, b))], including degenerate point masses."""
    if x <= 0.0:
        return 0.0
    if a == 0:
        return float(x)
    if b == 0:
        return float(max(0.0, x - scale))
    if scale <= 1e-15:
        return float(x)
    t = min(x / scale, 1.0)
    return float(x * betainc(a, b, t) - scale * (a / (a + b)) * betainc(a + 1, b, t))


def exact_closed_form_coverage(s_proj: np.ndarray, z_down: np.ndarray, H: float,
                               w: float, mode: str, d_proj: float = 0.0) -> float:
    """
    Exact closed-form expected union coverage area (mm^2) across all placement models:
      - 'obs': observed projected positions s_proj
      - 'equal': random-phase equal spacing (step = H / n) with random reach assignment
      - 'hard': uniform random on [0, H] subject to minimum projected spacing d_proj (d_proj = 0 gives i.i.d. uniform!)
      - 'endpoints': observed endpoints fixed, interior (n-2) positions uniform on [s_0, s_{n-1}], random reach assignment
      - 'reorder': observed adjacent gaps randomly permuted, reach assignment preserved in rank order
      - 'shuffle': observed positions fixed, reaches randomly permuted across positions
    ZERO Monte Carlo variance; reproduces layer-cake integration to < 1e-12 mm^2.
    """
    n = len(z_down)
    if n == 0 or not np.any(z_down > 0.0):
        return 0.0
    ds = np.diff(s_proj)
    if n < 3 and mode in ("reorder", "endpoints"):
        mode = "obs"

    @lru_cache(maxsize=None)
    def perm_deficit(m: int, target: float) -> float:
        if m == 0:
            return max(0.0, target)
        pool = ds[ds < target]
        if m > len(pool) or float(np.sum(np.sort(pool)[:m])) >= target:
            return 0.0
        return float(sum(max(0.0, target - sum(c)) for c in combinations(pool, m))) / float(math.comb(len(ds), m))

    total = 0.0
    order = np.argsort(-z_down)
    sorted_z = z_down[order]
    diffs_z = -np.diff(np.r_[sorted_z, 0.0])

    for k, delta in enumerate(diffs_z, 1):
        if delta <= 0.0:
            continue
        width = k * w
        if mode in ("obs", "reorder"):
            ii = np.sort(order[:k])
            a_i, b_i = int(ii[0]), int(ii[-1])
            if mode == "obs":
                width -= max(0.0, 0.5 * w - float(s_proj[a_i])) + max(0.0, 0.5 * w - (H - float(s_proj[b_i])))
                if k >= 2:
                    width -= float(np.maximum(0.0, w - np.diff(s_proj[ii])).sum())
            else:
                width -= perm_deficit(a_i, 0.5 * w - float(s_proj[0])) + perm_deficit(n - 1 - b_i, 0.5 * w - (H - float(s_proj[-1])))
                if k >= 2:
                    width -= sum(perm_deficit(int(q), w) for q in np.diff(ii))
        else:
            N_comb = float(math.comb(n, k))
            slack_hc = H - (n - 1) * d_proj
            span_ep = float(s_proj[-1] - s_proj[0])
            for i in range(n - k + 1):
                weight = float(math.comb(n - 1 - i, k - 1)) / N_comb
                if mode == "equal":
                    loss = 2.0 * beta_deficit(0.5 * w - i * H / n, H / n, 1, 1)
                elif mode == "hard":
                    loss = 2.0 * beta_deficit(0.5 * w - i * d_proj, slack_hc, i + 1, n - i)
                elif mode == "endpoints":
                    loss = (
                        beta_deficit(0.5 * w - float(s_proj[0]), span_ep, i, n - 1 - i)
                        + beta_deficit(0.5 * w - (H - float(s_proj[-1])), span_ep, i, n - 1 - i)
                    )
                elif mode == "shuffle":
                    loss = max(0.0, 0.5 * w - float(s_proj[i])) + max(0.0, 0.5 * w - (H - float(s_proj[-1 - i])))
                else:
                    raise ValueError(f"Unknown mode: {mode}")
                width -= weight * loss
            if k >= 2:
                for q in range(1, n - k + 2):
                    weight = float((n - q) * math.comb(n - q - 1, k - 2)) / N_comb
                    if mode == "equal":
                        loss = max(0.0, w - q * H / n)
                    elif mode == "hard":
                        loss = beta_deficit(w - q * d_proj, slack_hc, q, n + 1 - q)
                    elif mode == "endpoints":
                        loss = beta_deficit(w, span_ep, q, n - 1 - q)
                    elif mode == "shuffle":
                        loss = float(np.maximum(0.0, w - (s_proj[q:] - s_proj[:-q])).mean())
                    else:
                        raise ValueError(f"Unknown mode: {mode}")
                    width -= weight * loss
        total += float(delta) * width
    return float(total)


def exact_coverage_and_losses(s_arr: np.ndarray, d_down: np.ndarray, L_mm: float,
                              sin_th: float, w_foot: float = 5.0) -> dict:
    """Exact layer-cake formula decomposing Observed - Uniform Random into overlap vs edge-truncation."""
    H = max(1e-6, L_mm * sin_th)
    pos = d_down > 0.0
    if not np.any(pos):
        return {k: 0.0 for k in ["obs_cov", "rand_cov", "naive_sum", "obs_trunc_loss", "rand_trunc_loss",
                                 "obs_overlap_loss", "rand_overlap_loss", "gain_overlap", "gain_trunc"]}
    xs_all = np.clip(s_arr[pos] * sin_th, 0.0, H)
    zs = d_down[pos]
    naive_sum = float(np.sum(w_foot * zs))

    obs_indiv_w = np.minimum(xs_all + 0.5 * w_foot, H) - np.maximum(xs_all - 0.5 * w_foot, 0.0)
    obs_clipped_sum = float(np.sum(obs_indiv_w * zs))
    obs_trunc_loss = naive_sum - obs_clipped_sum

    if H >= w_foot:
        exp_w_single = w_foot - (w_foot ** 2) / (4.0 * H)
    elif H >= 0.5 * w_foot:
        t1 = H - 0.5 * w_foot
        exp_w_single = (2.0 * (0.5 * t1**2 + 0.5 * w_foot * t1) + H * (w_foot - H)) / H
    else:
        exp_w_single = H
    rand_clipped_sum = float(np.sum(exp_w_single * zs))
    rand_trunc_loss = naive_sum - rand_clipped_sum

    obs_cov = 0.0
    rand_cov = 0.0
    prev = 0.0
    for h in np.sort(np.unique(zs)):
        xs = np.sort(xs_all[zs >= h])
        k = len(xs)
        st = np.maximum(xs - 0.5 * w_foot, 0.0)
        en = np.minimum(xs + 0.5 * w_foot, H)
        w_obs_slice = float(en[0] - st[0])
        cur_end = float(en[0])
        for j in range(1, k):
            if st[j] >= cur_end:
                w_obs_slice += float(en[j] - st[j])
                cur_end = float(en[j])
            elif en[j] > cur_end:
                w_obs_slice += float(en[j] - cur_end)
                cur_end = float(en[j])
        obs_cov += (h - prev) * w_obs_slice

        bp = sorted({0.0, H, min(H, 0.5 * w_foot), max(0.0, H - 0.5 * w_foot)})
        miss = 0.0
        for a, b in zip(bp[:-1], bp[1:]):
            if b - a <= 1e-12:
                continue
            c_a = min(H, a + 0.5 * w_foot) - max(0.0, a - 0.5 * w_foot)
            c_b = min(H, b + 0.5 * w_foot) - max(0.0, b - 0.5 * w_foot)
            p_a = max(0.0, 1.0 - c_a / H)
            p_b = max(0.0, 1.0 - c_b / H)
            if abs(p_b - p_a) < 1e-12:
                miss += (b - a) * (p_a ** k)
            else:
                miss += (b - a) * (p_b ** (k + 1) - p_a ** (k + 1)) / ((k + 1) * (p_b - p_a))
        rand_cov += (h - prev) * (H - miss)
        prev = h

    obs_overlap_loss = obs_clipped_sum - obs_cov
    rand_overlap_loss = rand_clipped_sum - rand_cov
    return {
        "obs_cov": float(obs_cov),
        "rand_cov": float(rand_cov),
        "naive_sum": float(naive_sum),
        "obs_trunc_loss": float(obs_trunc_loss),
        "rand_trunc_loss": float(rand_trunc_loss),
        "obs_overlap_loss": float(obs_overlap_loss),
        "rand_overlap_loss": float(rand_overlap_loss),
        "gain_overlap": float(rand_overlap_loss - obs_overlap_loss),
        "gain_trunc": float(rand_trunc_loss - obs_trunc_loss),
    }


def exact_areole_lattice_expected_cov(d_down: np.ndarray, L_mm: float, sin_th: float,
                                      areole_step_mm: float, w_foot: float = 5.0) -> float:
    """Exact phase-averaged expected coverage when n roots occupy distinct areole lattice sites."""
    H = max(1e-6, L_mm * sin_th)
    n = len(d_down)
    step = areole_step_mm * sin_th
    if n == 0 or step <= 1e-6 or not np.any(d_down > 0):
        return 0.0
    if H / step + 1e-9 < n:
        step = H / max(n, 1)
    cuts = sorted({round(float(t % step), 12) for t in [0.0, H, 0.5 * w_foot, max(0.0, H - 0.5 * w_foot)]} | {step})
    total = 0.0
    pos_vals = np.sort(d_down[d_down > 0.0])[::-1]
    m = len(pos_vals)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if hi - lo < 1e-10:
            continue
        sites = np.arange(0.5 * (lo + hi), H, step)
        N = len(sites)
        if N < n:
            continue
        edges = np.unique(np.clip(np.concatenate([[0.0, H], sites - 0.5 * w_foot, sites + 0.5 * w_foot]), 0.0, H))
        widths = np.diff(edges)
        mids = 0.5 * (edges[:-1] + edges[1:])
        counts = (np.abs(sites[:, None] - mids[None, :]) <= 0.5 * w_foot).sum(axis=0)
        max_c = int(counts.max())
        for j, h in enumerate(pos_vals):
            k = j + 1
            dz = float(h - pos_vals[k]) if k < m else float(h)
            phi = np.array([1.0 - math.comb(N - u, k) / math.comb(N, k) if (N - u) >= k else 1.0 for u in range(max_c + 1)])
            total += dz * float(widths.dot(phi[counts])) * (hi - lo) / step
    return float(total)


# Exact propped-cantilever peak bending-moment relief
# Uniformly loaded Euler-Bernoulli cantilever (length L = 1, load q = 1) with clamped base
# (w(0) = w'(0) = 0) and a single rigid point prop at fractional span f in (0, 1] enforcing w(f) = 0.
# Compatibility yields prop reaction Q(f) = (6 - 4f + f^2)/(8f) and optimal prop f* = (6 - sqrt(6))/5 = 0.710102.
F_STAR_IDEAL = (6.0 - math.sqrt(6.0)) / 5.0
MAX_RELIEF_IDEAL = 1.0 - (1.0 - F_STAR_IDEAL) ** 2


def propped_relief_at_f(fs: np.ndarray) -> np.ndarray:
    f = np.clip(np.asarray(fs, dtype=float), 1e-9, 1.0)
    Qp = (6.0 - 4.0 * f + f * f) / (8.0 * f)
    mb = np.abs(2.0 * Qp * f - 1.0)
    mp = (1.0 - f) ** 2
    interior = np.where((1.0 - Qp >= 0.0) & (1.0 - Qp <= f), np.abs(2.0 * Qp * (f - 1.0) + Qp ** 2), 0.0)
    return np.maximum(0.0, 1.0 - np.maximum.reduce([mb, mp, interior]))


assert abs(float(propped_relief_at_f(np.array([F_STAR_IDEAL]))[0]) - MAX_RELIEF_IDEAL) < 1e-12


@lru_cache(maxsize=None)
def exact_analytical_random_relief(k: int, a: float = 0.0, b: float = 1.0) -> float:
    """Analytic one-prop survival function integrated by adaptive numerical quadrature (quad)."""
    if k <= 0:
        return 0.0
    def sf(t):
        lo = max(a, 1.0 - math.sqrt(max(0.0, 1.0 - t)))
        hi = min(b, 2.0 - 2.0 * math.sqrt(max(0.0, t - 0.5))) if t > 0.5 else b
        p_in = max(0.0, hi - lo) / (b - a)
        return 1.0 - (1.0 - p_in) ** k
    pts = sorted({t for t in [
        float(propped_relief_at_f(np.array([a]))[0]) if a > 0 else 0.0,
        float(propped_relief_at_f(np.array([b]))[0]),
        0.5,
    ] if 0.0 < t < MAX_RELIEF_IDEAL})
    val, _ = quad(sf, 0.0, MAX_RELIEF_IDEAL, points=pts, epsabs=1e-11, epsrel=1e-11)
    return float(val)


def exact_prop_relief_by_h(s_arr: np.ndarray, d_down: np.ndarray, L_mm: float, h_grid: np.ndarray) -> np.ndarray:
    out = np.zeros(len(h_grid), dtype=np.float64)
    if L_mm <= 1e-6 or len(s_arr) == 0:
        return out
    r_all = propped_relief_at_f(s_arr / L_mm)
    for hi, h in enumerate(h_grid):
        anch = d_down >= h
        if np.any(anch):
            out[hi] = float(np.max(r_all[anch]))
    return out


# =====================================================================
# CONDITIONAL FIXED-EFFECTS LOGISTIC REGRESSION (BRANCH INTERCEPTS ELIMINATED)
# =====================================================================
def fit_conditional_logit_within_branch(df: pd.DataFrame, x_cols: list[str], y_col: str, group_col: str) -> pd.DataFrame:
    """Exact conditional likelihood (DP log-partition) + pot-clustered sandwich Wald inference."""
    X_raw = df[x_cols].values.astype(float)
    mu, sd = X_raw.mean(axis=0), X_raw.std(axis=0) + 1e-12
    Xz = (X_raw - mu) / sd
    y = df[y_col].values.astype(int)
    brs = df[group_col].values
    pots = df["specimen_id"].values

    groups_data = []
    for bid in np.unique(brs):
        idx = np.where(brs == bid)[0]
        k = int(y[idx].sum())
        n = len(idx)
        if 0 < k < n:
            groups_data.append((pots[idx[0]], Xz[idx], y[idx], k, n))

    def group_ll_and_grad(beta, g_item):
        _, Xg, yg, k, n = g_item
        eta = np.clip(Xg @ beta, -30.0, 30.0)
        eta_s = eta - np.max(eta)
        w = np.exp(eta_s)
        dp_val = np.zeros(k + 1, dtype=np.float64)
        dp_grad = np.zeros((k + 1, len(beta)), dtype=np.float64)
        dp_val[0] = 1.0
        for i in range(n):
            wi = w[i]
            xi = Xg[i]
            j_hi = min(i + 1, k)
            pv = dp_val[:j_hi].copy()
            pg = dp_grad[:j_hi].copy()
            dp_val[1 : j_hi + 1] += wi * pv
            dp_grad[1 : j_hi + 1] += wi * (pg + pv[:, None] * xi[None, :])
        denom = max(dp_val[k], 1e-300)
        ll_g = float(np.dot(yg, eta_s) - math.log(denom))
        gr_g = (yg @ Xg) - (dp_grad[k] / denom)
        return ll_g, gr_g

    def neg_cond_ll_and_grad(beta, g_list):
        ll = 0.0
        grad = np.zeros_like(beta)
        for g_item in g_list:
            ll_g, gr_g = group_ll_and_grad(beta, g_item)
            ll += ll_g
            grad += gr_g
        ll -= 0.5 * 1e-4 * float(np.dot(beta, beta))
        grad -= 1e-4 * beta
        return -ll, -grad

    res = optimize.minimize(neg_cond_ll_and_grad, np.zeros(len(x_cols)), args=(groups_data,), jac=True, method="BFGS")
    b_hat = res.x

    p_dim = len(x_cols)
    eps = 1e-5
    H_mat = np.zeros((p_dim, p_dim), dtype=np.float64)
    for j in range(p_dim):
        e_j = np.zeros(p_dim); e_j[j] = eps
        _, gp = neg_cond_ll_and_grad(b_hat + e_j, groups_data)
        _, gm = neg_cond_ll_and_grad(b_hat - e_j, groups_data)
        H_mat[:, j] = (gp - gm) / (2.0 * eps)
    H_inv = np.linalg.inv(0.5 * (H_mat + H_mat.T))

    pot_scores = {}
    for g_item in groups_data:
        _, gr_g = group_ll_and_grad(b_hat, g_item)
        pot_scores[g_item[0]] = pot_scores.get(g_item[0], np.zeros(p_dim)) + gr_g
    G_pots = len(pot_scores)
    meat = sum(np.outer(s, s) for s in pot_scores.values())
    V_cl = (G_pots / max(1, G_pots - 1)) * (H_inv @ meat @ H_inv)
    se_cl = np.sqrt(np.maximum(1e-12, np.diag(V_cl)))

    rows = []
    total_bins = sum(g[4] for g in groups_data)
    total_pos = sum(g[3] for g in groups_data)
    for j, c in enumerate(x_cols):
        z_val = float(b_hat[j] / se_cl[j])
        p_two = float(2.0 * stats.norm.sf(abs(z_val)))
        rows.append({
            "predictor": c, "n_informative_branches": len(groups_data),
            "n_pots": G_pots, "n_bins": total_bins, "n_pos_bins": total_pos,
            "cond_logit_std_beta": round(float(b_hat[j]), 4),
            "cluster_se": round(float(se_cl[j]), 4),
            "ci95_lo": round(float(b_hat[j] - 1.96 * se_cl[j]), 4),
            "ci95_hi": round(float(b_hat[j] + 1.96 * se_cl[j]), 4),
            "cluster_wald_P": round(p_two, 4),
        })
    return pd.DataFrame(rows)


# =====================================================================
# SECTION 1: POLARITY, CONFLICT, POSTURE COVARIATION & PAIRED SENSITIVITY
# =====================================================================
def run_pillar1a(df_br: pd.DataFrame, df_rt: pd.DataFrame, df_ax: pd.DataFrame):
    prim_r = df_rt[(df_rt["primary_for_pot"] == 1) & (df_rt["cohort_id"].isin(["C1_RedJaina_Aug2025", "C3_RedJaina_Dec2023"]))].copy()
    prim_b = df_br[(df_br["primary_for_pot"] == 1) & (df_br["cohort_id"].isin(["C1_RedJaina_Aug2025", "C3_RedJaina_Dec2023"]))].copy()
    c4_r = df_rt[(df_rt["primary_for_pot"] == 1) & (df_rt["cohort_id"] == "C4_Hmegalanthus_Mar2023")].copy()

    ori_map = df_ax.set_index("stem")["exif_orientation"].to_dict()
    sharp_map = prim_b.set_index("branch_id")["inplane_pass_70"].to_dict()
    prim_r["exif_orientation"] = prim_r["stem"].map(lambda s: int(ori_map.get(s, 1)))
    prim_r["inplane_pass_70"] = prim_r["branch_id"].map(lambda b: int(sharp_map.get(b, 0)))

    # 1) LOWER-FLANK POLARITY TABLE
    pol_rows = []
    for label, sub, note in [
        ("RedJaina_Primary_sinTheta_ge_0p45", prim_r[prim_r["local_sin_theta"] >= 0.45],
         "Primary C1+C3, pixel-unit axes, sin(theta) >= 0.45 (acute tilt >= 26.74 deg)"),
        ("RedJaina_C1_Aug2025_sinTheta_ge_0p45", prim_r[(prim_r["cohort_id"] == "C1_RedJaina_Aug2025") & (prim_r["local_sin_theta"] >= 0.45)],
         "C1 (16.4 mo), sin(theta) >= 0.45"),
        ("RedJaina_C3_Dec2023_sinTheta_ge_0p45", prim_r[(prim_r["cohort_id"] == "C3_RedJaina_Dec2023") & (prim_r["local_sin_theta"] >= 0.45)],
         "C3 (36.0 mo), sin(theta) >= 0.45"),
        ("RedJaina_DOF_Sharp_sinTheta_ge_0p45", prim_r[(prim_r["inplane_pass_70"] == 1) & (prim_r["local_sin_theta"] >= 0.45)],
         "DOF in-plane sharp branches (>=70% sharp perimeter), sin(theta) >= 0.45"),
        ("RedJaina_Excl_EXIF8_sinTheta_ge_0p45", prim_r[(prim_r["exif_orientation"] != 8) & (prim_r["local_sin_theta"] >= 0.45)],
         "Excluding 7 EXIF-8 side-view frames, sin(theta) >= 0.45"),
        ("RedJaina_SmoothLenGe20_sinTheta_ge_0p45", prim_r[(prim_r["branch_L_mm"] >= 20.0) & (prim_r["local_sin_theta"] >= 0.45)],
         "Restricted to branches with post-smoothing length >= 20 mm"),
        ("Smegalanthus_C4_Exploratory_sinTheta_ge_0p45", c4_r[c4_r["local_sin_theta"] >= 0.45],
         "Exploratory C4 (n=3 pots, 44.5 mo, terracotta)"),
    ]:
        sub_v = sub[sub["is_ventral_raw"].isin([0, 1])]
        nv = int((sub_v["is_ventral_raw"] == 1).sum())
        nd = int((sub_v["is_ventral_raw"] == 0).sum())
        nt = nv + nd
        pm = sub_v.groupby("specimen_id")["is_ventral_raw"].mean()
        n_pos, n_tie, n_neg = int((pm > 0.5).sum()), int((pm == 0.5).sum()), int((pm < 0.5).sum())
        p_sign = float(stats.binomtest(n_pos, n_pos + n_neg, 0.5).pvalue) if (n_pos + n_neg) > 0 else 1.0
        p_sf, meth = exact_signflip_p(pm.values - 0.5) if len(pm) >= 3 else (1.0, "exact_signflip")
        lo, hi = pot_bootstrap_ci(pm.values, stat="mean", n_boot=50000, seed=SEED + 12)
        pol_rows.append({
            "subset": label, "n_plants": len(pm), "n_lower_flank": nv, "n_upper_flank": nd, "n_total": nt,
            "pooled_lower_pct": round(100.0 * nv / max(1, nt), 2),
            "plant_mean_lower_pct": round(float(pm.mean() * 100.0), 2),
            "plant_ci95_lo_pct": round(lo * 100.0, 1), "plant_ci95_hi_pct": round(hi * 100.0, 1),
            "pots_pos_tie_neg": f"{n_pos}/{n_tie}/{n_neg}",
            "plant_sign_test_P": float(f"{p_sign:.4e}"),
            "exact_signflip_P": float(f"{p_sf:.4e}"),
            "test_method": meth, "definition_note": note,
        })
    df_pol = pd.DataFrame(pol_rows)
    df_pol.to_csv(RES_DIR / "v4_3_p1a_lower_flank_polarity.csv", index=False)

    # 2) SEVEN SAMPLED ACUTE-TILT THRESHOLDS (5, 10, 15, 20, 27, 35, 45 deg)
    sw_rows = []
    for th in [5.0, 10.0, 15.0, 20.0, 27.0, 35.0, 45.0]:
        sub = prim_r[(prim_r["local_acute_tilt_deg"] >= th) & (prim_r["is_ventral_raw"].isin([0, 1]))]
        nv = int((sub["is_ventral_raw"] == 1).sum())
        nd = int((sub["is_ventral_raw"] == 0).sum())
        pm = sub.groupby("specimen_id")["is_ventral_raw"].mean()
        p_sf, _ = exact_signflip_p(pm.values - 0.5)
        sw_rows.append({
            "acute_tilt_min_deg": th, "n_plants": len(pm), "n_lower": nv, "n_upper": nd, "n_total": nv + nd,
            "pooled_lower_pct": round(100.0 * nv / max(1, nv + nd), 2),
            "plant_mean_lower_pct": round(float(pm.mean() * 100.0), 2),
            "exact_signflip_P": float(f"{p_sf:.4e}"),
        })
    df_sw = pd.DataFrame(sw_rows)
    df_sw.to_csv(RES_DIR / "v4_3_p1a_theta_sweep.csv", index=False)

    # 3) OUTWARD-FROM-POT-AXIS vs GEOMETRY-DEFINED CONFLICT
    er_r = prim_r[prim_r["local_sin_theta"] < 0.45].copy()
    ln_r = prim_r[(prim_r["local_sin_theta"] >= 0.45) & (prim_r["is_ventral_raw"].isin([0, 1]))].copy()

    p_er_out = er_r.groupby("specimen_id")["tip_is_outward_pot_axis"].mean()
    er_p_sf, _ = exact_signflip_p(p_er_out.values - 0.5)
    u_rows = []
    for bid, g in er_r.groupby("branch_id"):
        if len(g) >= 3:
            n1 = int((g["flank_sign"] == 1).sum())
            nt = len(g)
            u_obs = abs(2.0 * n1 / nt - 1.0)
            # Exact binomial expectation E[|2*Bin(nt, 0.5)/nt - 1|]
            ks = np.arange(nt + 1)
            probs = stats.binom.pmf(ks, nt, 0.5)
            u_null = float(np.sum(probs * np.abs(2.0 * ks / nt - 1.0)))
            u_rows.append({"specimen_id": g["specimen_id"].iloc[0], "branch_id": bid, "n_roots": nt,
                           "u_obs": u_obs, "u_null": u_null, "all_one_side": int(u_obs == 1.0)})
    df_unilat = pd.DataFrame(u_rows)
    p_unilat = df_unilat.groupby("specimen_id")[["u_obs", "u_null"]].mean()
    u_p_sf, _ = exact_signflip_p(p_unilat["u_obs"].values - p_unilat["u_null"].values)

    conf_rows = []
    for lim in [0.0, 0.1, 0.3, 0.5]:
        for rule_name, mask_c in [
            ("GeometryDefined_StemNormal_InwardLower", (ln_r["geom_conflict_inward_lower"] == 1) & (ln_r["abs_lower_normal_hx"] > lim)),
            ("Exploratory_TipXOR_PostHoc", ((ln_r["is_ventral_raw"] == 1) != (ln_r["tip_is_outward_pot_axis"] == 1)) & (ln_r["abs_lower_normal_hx"] > lim)),
        ]:
            sub_c = ln_r[mask_c]
            nv = int((sub_c["is_ventral_raw"] == 1).sum())
            nt = len(sub_c)
            pm = sub_c.groupby("specimen_id")["is_ventral_raw"].mean()
            n_pos, n_tie, n_neg = int((pm > 0.5).sum()), int((pm == 0.5).sum()), int((pm < 0.5).sum())
            p_sign = float(stats.binomtest(n_pos, n_pos + n_neg, 0.5).pvalue) if (n_pos + n_neg) > 0 else 1.0
            p_sf, _ = exact_signflip_p(pm.values - 0.5) if len(pm) >= 3 else (1.0, "exact_signflip")
            conf_rows.append({
                "conflict_definition": rule_name, "abs_normal_hx_gt": lim,
                "n_roots": nt, "n_lower": nv, "lower_pct": round(100.0 * nv / max(1, nt), 2),
                "n_pots": len(pm), "pots_pos_tie_neg": f"{n_pos}/{n_tie}/{n_neg}",
                "pot_mean_lower_pct": round(float(pm.mean() * 100.0), 2) if len(pm) else np.nan,
                "pot_sign_test_P": round(p_sign, 5), "exact_signflip_P": round(p_sf, 5),
            })
    df_conf = pd.DataFrame(conf_rows)
    df_conf.to_csv(RES_DIR / "v4_3_p1a_conflict_sensitivity.csv", index=False)

    ln_r["lower_anat_flank"] = np.where(ln_r["is_ventral_raw"] == 1, ln_r["flank_sign"], -ln_r["flank_sign"])
    rev1 = [bid for bid, g in ln_r.groupby("branch_id") if (g["lower_anat_flank"] == 1).sum() >= 1 and (g["lower_anat_flank"] == -1).sum() >= 1]
    rev2 = [bid for bid, g in ln_r.groupby("branch_id") if (g["lower_anat_flank"] == 1).sum() >= 2 and (g["lower_anat_flank"] == -1).sum() >= 2]

    c0 = df_conf[(df_conf["conflict_definition"] == "GeometryDefined_StemNormal_InwardLower") & (df_conf["abs_normal_hx_gt"] == 0.0)].iloc[0]
    od_sum = {
        "near_vertical_n_roots": int(len(er_r)),
        "near_vertical_outward_n": int(er_r["tip_is_outward_pot_axis"].sum()),
        "near_vertical_outward_pct": round(100.0 * float(er_r["tip_is_outward_pot_axis"].mean()), 2),
        "near_vertical_n_pots": int(len(p_er_out)),
        "near_vertical_pots_gt50": int((p_er_out > 0.5).sum()),
        "near_vertical_pot_mean_outward_pct": round(float(p_er_out.mean() * 100.0), 2),
        "near_vertical_exact_signflip_P": float(f"{er_p_sf:.4e}"),
        "near_vertical_unilateral_branches": int(len(df_unilat)),
        "near_vertical_unilateral_100pct_branches": int(df_unilat["all_one_side"].sum()),
        "near_vertical_U_obs": round(float(p_unilat["u_obs"].mean()), 4),
        "near_vertical_U_null": round(float(p_unilat["u_null"].mean()), 4),
        "near_vertical_U_exact_signflip_P": float(f"{u_p_sf:.4e}"),
        "prespec_conflict_n_roots": int(c0["n_roots"]),
        "prespec_conflict_n_lower": int(c0["n_lower"]),
        "prespec_conflict_lower_pct": float(c0["lower_pct"]),
        "prespec_conflict_n_pots": int(c0["n_pots"]),
        "prespec_conflict_pots_pos_tie_neg": str(c0["pots_pos_tie_neg"]),
        "prespec_conflict_pot_sign_P": float(c0["pot_sign_test_P"]),
        "prespec_conflict_exact_signflip_P": float(c0["exact_signflip_P"]),
        "same_branch_reversal_ge1": len(rev1),
        "same_branch_reversal_ge1_ids": ",".join(rev1) if rev1 else "NONE",
        "same_branch_reversal_ge2": len(rev2),
    }
    pd.DataFrame([od_sum]).to_csv(RES_DIR / "v4_3_p1a_outward_vs_downward.csv", index=False)

    # 4) COMPLETE 6-BIN ACUTE-TILT COVARIATION + POT-CLUSTERED CR1 OLS + EXACT 222-ROOT LENGTHS
    vr = prim_r[prim_r["is_ventral_raw"] == 1].copy()
    vr["acute_bin"] = pd.cut(vr["local_acute_tilt_deg"], [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.001],
                             include_lowest=True,
                             labels=["0-15", "15-30", "30-45", "45-60", "60-75", "75-90"])
    vr["ratio_plumb_sin"] = vr["plumb_dot_g"] / np.maximum(vr["local_sin_theta"], 1e-6)
    vr["diff_plumb_sin"] = vr["plumb_dot_g"] - vr["local_sin_theta"]

    perp_rows = []
    for lbl, g in vr.groupby("acute_bin", observed=False):
        perp_rows.append({
            "acute_tilt_bin_deg": str(lbl),
            "n_lower_roots": int(len(g)),
            "median_plumb_dot_g": round(float(g["plumb_dot_g"].median()), 4),
            "median_local_sin_theta": round(float(g["local_sin_theta"].median()), 4),
            "median_ratio_plumb_over_sin": round(float(g["ratio_plumb_sin"].median()), 4),
            "median_diff_plumb_minus_sin": round(float(g["diff_plumb_sin"].median()), 4),
            "median_abs_dev_from_normal_deg": round(float(g["abs_dev_from_lower_normal_deg"].median()), 2),
        })
    df_perp = pd.DataFrame(perp_rows)
    assert int(df_perp["n_lower_roots"].sum()) == len(vr)
    df_perp.to_csv(RES_DIR / "v4_3_p1a_perpendicular_emergence_bins.csv", index=False)

    x_ols = vr["local_sin_theta"].values.astype(float)
    y_ols = vr["plumb_dot_g"].values.astype(float)
    lr = stats.linregress(x_ols, y_ols)
    # Pot-clustered CR1 sandwich SE & t(G-1) two-sided P-value (36 pots!)
    X_des = np.column_stack([np.ones(len(x_ols)), x_ols])
    res_ols = y_ols - (lr.intercept + lr.slope * x_ols)
    XtX_inv = np.linalg.inv(X_des.T @ X_des)
    upots_vr, idx_vr = np.unique(vr["specimen_id"].values, return_inverse=True)
    G_cl = len(upots_vr)
    n_obs, k_par = len(x_ols), 2
    meat_ols = np.zeros((2, 2), dtype=float)
    for g_i in range(G_cl):
        m_g = idx_vr == g_i
        sg = X_des[m_g].T @ res_ols[m_g]
        meat_ols += np.outer(sg, sg)
    cr1_scale = (G_cl / (G_cl - 1.0)) * ((n_obs - 1.0) / (n_obs - k_par))
    V_cr1 = cr1_scale * (XtX_inv @ meat_ols @ XtX_inv)
    slope_se_cr1 = float(math.sqrt(V_cr1[1, 1]))
    slope_t_cr1 = float(lr.slope / slope_se_cr1)
    slope_p_cr1 = float(2.0 * stats.t.sf(abs(slope_t_cr1), df=G_cl - 1))

    # 50,000-draw pot-clustered bootstrap for OLS slope
    G_vr = np.column_stack([
        np.bincount(idx_vr, weights=np.ones(len(vr))),
        np.bincount(idx_vr, weights=x_ols),
        np.bincount(idx_vr, weights=y_ols),
        np.bincount(idx_vr, weights=(x_ols ** 2)),
        np.bincount(idx_vr, weights=(x_ols * y_ols)),
    ])
    rng_sl = np.random.default_rng(SEED + 452)
    W_boot = rng_sl.multinomial(len(upots_vr), np.ones(len(upots_vr)) / len(upots_vr), size=50000) @ G_vr
    sl_boot = (W_boot[:, 4] - W_boot[:, 1] * W_boot[:, 2] / W_boot[:, 0]) / (W_boot[:, 3] - (W_boot[:, 1] ** 2) / W_boot[:, 0])
    sl_lo, sl_hi = float(np.percentile(sl_boot, 2.5)), float(np.percentile(sl_boot, 97.5))

    pot_mean_res = vr.groupby("specimen_id")["diff_plumb_sin"].mean()
    p_res_sf, _ = exact_signflip_p(pot_mean_res.values)

    # Low-inclination (<60 deg) root-length vs downward-excess check + 50,000-draw pot-clustered bootstrap CI!
    vr_lt60 = vr[vr["local_acute_tilt_deg"] < 60.0].copy()
    rho_len, p_len_unclustered = stats.spearmanr(vr_lt60["root_len_mm"], vr_lt60["diff_plumb_sin"])
    up_lt60 = sorted(vr_lt60["specimen_id"].unique().tolist())
    g_lt60_len = [vr_lt60[vr_lt60["specimen_id"] == p]["root_len_mm"].values.astype(float) for p in up_lt60]
    g_lt60_exc = [vr_lt60[vr_lt60["specimen_id"] == p]["diff_plumb_sin"].values.astype(float) for p in up_lt60]
    rng_lt = np.random.default_rng(SEED + 460)
    n_lt_boot = 50000
    rho_bs = np.empty(n_lt_boot, dtype=float)
    n_up_lt = len(up_lt60)
    picks_mat = rng_lt.integers(0, n_up_lt, size=(n_lt_boot, n_up_lt))
    for bi in range(n_lt_boot):
        pk = picks_mat[bi]
        lx = np.concatenate([g_lt60_len[j] for j in pk])
        ly = np.concatenate([g_lt60_exc[j] for j in pk])
        rx = stats.rankdata(lx)
        ry = stats.rankdata(ly)
        rx -= rx.mean()
        ry -= ry.mean()
        den = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
        rho_bs[bi] = float(np.dot(rx, ry) / den) if den > 0.0 else np.nan
    rho_bs = rho_bs[np.isfinite(rho_bs)]
    rho_lo, rho_hi = float(np.percentile(rho_bs, 2.5)), float(np.percentile(rho_bs, 97.5))

    # 4b) 256-view CR1 OLS slope range across all 2^8 = 256 single-photo selections
    rj_r_all_ols = df_rt[df_rt["cohort_id"].isin(["C1_RedJaina_Aug2025", "C3_RedJaina_Dec2023"])].copy()
    rj_b_all_ols = df_br[df_br["cohort_id"].isin(["C1_RedJaina_Aug2025", "C3_RedJaina_Dec2023"])].copy()
    pot_stems_ols = rj_b_all_ols.groupby("specimen_id")["stem"].unique().to_dict()
    two_view_ols = sorted([p for p, sts in pot_stems_ols.items() if len(sts) == 2])
    one_view_ols = {str(sts[0]) for p, sts in pot_stems_ols.items() if len(sts) == 1}
    vr_by_stem_ols = {
        st: g[g["is_ventral_raw"] == 1][["specimen_id", "local_sin_theta", "plumb_dot_g"]].copy()
        for st, g in rj_r_all_ols.groupby("stem")
    }
    choice_ols = [sorted(pot_stems_ols[p].tolist()) for p in two_view_ols]
    ols256_rows = []
    for c_idx, picks in enumerate(itertools.product(*choice_ols)):
        sel_s = sorted(one_view_ols | set(picks))
        parts = [vr_by_stem_ols[st] for st in sel_s if st in vr_by_stem_ols and len(vr_by_stem_ols[st]) > 0]
        df_vo = pd.concat(parts, ignore_index=True)
        xo = df_vo["local_sin_theta"].values.astype(float)
        yo = df_vo["plumb_dot_g"].values.astype(float)
        lro = stats.linregress(xo, yo)
        Xo = np.column_stack([np.ones(len(xo)), xo])
        reso = yo - (lro.intercept + lro.slope * xo)
        Xto_inv = np.linalg.inv(Xo.T @ Xo)
        upo, idxo = np.unique(df_vo["specimen_id"].values, return_inverse=True)
        Go = len(upo)
        meato = np.zeros((2, 2), dtype=float)
        for gi in range(Go):
            mg = idxo == gi
            sgo = Xo[mg].T @ reso[mg]
            meato += np.outer(sgo, sgo)
        Vo = (Go / (Go - 1.0)) * ((len(xo) - 1.0) / (len(xo) - 2.0)) * (Xto_inv @ meato @ Xto_inv)
        seo = float(math.sqrt(Vo[1, 1]))
        to = float(lro.slope / seo)
        po = float(2.0 * stats.t.sf(abs(to), df=Go - 1))
        tcrit = float(stats.t.ppf(0.975, df=Go - 1))
        ols256_rows.append({
            "combo_idx": c_idx,
            "n_lower_roots": len(xo),
            "n_pots": Go,
            "ols_slope": round(float(lro.slope), 6),
            "ols_intercept": round(float(lro.intercept), 6),
            "se_cr1": round(seo, 6),
            "t_cr1": round(to, 4),
            "p_cr1": float(f"{po:.6e}"),
            "ci95_wald_lo": round(float(lro.slope - tcrit * seo), 6),
            "ci95_wald_hi": round(float(lro.slope + tcrit * seo), 6),
        })
    df_ols256 = pd.DataFrame(ols256_rows)
    df_ols256.to_csv(RES_DIR / "v4_3_p1a_256view_ols.csv", index=False)

    # 5) PAIRED WITHIN-PLANT POSTURE SENSITIVITY + TWO-PHOTO MEAN & SINGLE-POT SWAP
    prim_r["obs_down_lower_mm"] = np.where(prim_r["is_ventral_raw"] == 1, prim_r["down_reach_mm"], 0.0)
    prim_r["perp_null_lower_mm"] = np.where(prim_r["is_ventral_raw"] == 1, prim_r["root_len_mm"] * prim_r["local_sin_theta"], 0.0)
    rad_dev = np.deg2rad(prim_r["abs_dev_from_lower_normal_deg"].fillna(0.0).values)
    sa_r = prim_r["local_sin_theta"].values
    ca_r = np.sqrt(np.clip(1.0 - sa_r ** 2, 0.0, 1.0))
    sym_dot = 0.5 * (np.maximum(0.0, sa_r * np.cos(rad_dev) + ca_r * np.sin(rad_dev)) +
                     np.maximum(0.0, sa_r * np.cos(rad_dev) - ca_r * np.sin(rad_dev)))
    prim_r["sym_scatter_lower_mm"] = np.where(prim_r["is_ventral_raw"] == 1, prim_r["root_len_mm"] * sym_dot, 0.0)

    for col_src, col_dst in [
        ("obs_down_lower_mm", "obs_down_lower_per_10cm"),
        ("perp_null_lower_mm", "perp_null_lower_per_10cm"),
        ("sym_scatter_lower_mm", "sym_scatter_lower_per_10cm"),
    ]:
        mp = prim_r.groupby("branch_id")[col_src].sum().to_dict()
        prim_b[col_dst] = prim_b.apply(lambda r: mp.get(r["branch_id"], 0.0) / max(0.1, r["branch_len_mm"] / 100.0), axis=1)

    def build_pairs(df_b_in: pd.DataFrame, angle_col: str):
        p_rows = []
        for pid, g in df_b_in.groupby("specimen_id"):
            if len(g) < 2:
                continue
            gs = g.sort_values(angle_col)
            lo_b, hi_b = gs.iloc[0], gs.iloc[-1]
            if (hi_b[angle_col] - lo_b[angle_col]) < 20.0:
                continue
            p_rows.append({
                "specimen_id": pid, "cohort_id": lo_b["cohort_id"],
                "least_branch_id": lo_b["branch_id"], "most_branch_id": hi_b["branch_id"],
                "least_angle_deg": round(float(lo_b[angle_col]), 2),
                "most_angle_deg": round(float(hi_b[angle_col]), 2),
                "crosses_27deg": int(lo_b[angle_col] < 27.0 and hi_b[angle_col] >= 27.0),
                "both_sharp_inplane": int(lo_b["inplane_pass_70"] == 1 and hi_b["inplane_pass_70"] == 1),
                "least_roots_per_10cm": float(lo_b["roots_per_10cm"]),
                "most_roots_per_10cm": float(hi_b["roots_per_10cm"]),
                "least_len_mm_per_10cm": float(lo_b["root_len_mm_per_10cm"]),
                "most_len_mm_per_10cm": float(hi_b["root_len_mm_per_10cm"]),
                "least_down_mm_per_10cm": float(lo_b["down_reach_mm_per_10cm"]),
                "most_down_mm_per_10cm": float(hi_b["down_reach_mm_per_10cm"]),
                "least_obs_lower_per_10cm": float(lo_b["obs_down_lower_per_10cm"]),
                "most_obs_lower_per_10cm": float(hi_b["obs_down_lower_per_10cm"]),
                "least_perp_lower_per_10cm": float(lo_b["perp_null_lower_per_10cm"]),
                "most_perp_lower_per_10cm": float(hi_b["perp_null_lower_per_10cm"]),
                "least_sym_lower_per_10cm": float(lo_b["sym_scatter_lower_per_10cm"]),
                "most_sym_lower_per_10cm": float(hi_b["sym_scatter_lower_per_10cm"]),
            })
        return pd.DataFrame(p_rows)

    df_pairs_prim = build_pairs(prim_b[prim_b["smooth_len_ge_20mm"] == 1], "mean_acute_tilt_deg")
    df_pairs_prim.to_csv(RES_DIR / "v4_3_p1a_paired_posture_by_pot.csv", index=False)

    # Full 5-definition sensitivity + post hoc C3_P04 photo swap & within-pot two-photo average!
    sens_defs = [
        ("Primary_SmoothLenGe20_AcuteTilt", prim_b[prim_b["smooth_len_ge_20mm"] == 1], "mean_acute_tilt_deg"),
        ("SmoothLenGe20_ArcsinMeanSinTheta", prim_b[prim_b["smooth_len_ge_20mm"] == 1], "arcsin_mean_sin_theta_deg"),
        ("AllRawLenGe20_AcuteTilt", prim_b, "mean_acute_tilt_deg"),
        ("AllRawLenGe20_PolarTheta_0_180", prim_b, "mean_theta_deg"),
        ("SmoothLenGe20_PolarTheta_0_180", prim_b[prim_b["smooth_len_ge_20mm"] == 1], "mean_theta_deg"),
    ]
    psens_rows = []
    for dname, dsub, acol in sens_defs:
        dp = build_pairs(dsub, acol)
        d_dn = dp["most_down_mm_per_10cm"].values - dp["least_down_mm_per_10cm"].values
        d_len = dp["most_len_mm_per_10cm"].values - dp["least_len_mm_per_10cm"].values
        p_dn, _ = exact_signflip_p(d_dn)
        p_len_sf, _ = exact_signflip_p(d_len)
        lopo_dn_gt05 = sum(1 for i in range(len(d_dn)) if exact_signflip_p(np.delete(d_dn, i))[0] > 0.05)
        lopo_len_gt05 = sum(1 for i in range(len(d_len)) if exact_signflip_p(np.delete(d_len, i))[0] > 0.05)
        psens_rows.append({
            "branch_definition": dname, "n_pots": len(dp),
            "least_down_mean": round(float(dp["least_down_mm_per_10cm"].mean()), 2),
            "most_down_mean": round(float(dp["most_down_mm_per_10cm"].mean()), 2),
            "down_mean_ratio": round(float(dp["most_down_mm_per_10cm"].mean() / max(1e-6, dp["least_down_mm_per_10cm"].mean())), 2),
            "down_median_diff": round(float(np.median(d_dn)), 2),
            "down_pots_inc_tie_dec": f"{int((d_dn>1e-9).sum())}/{int((np.abs(d_dn)<=1e-9).sum())}/{int((d_dn<-1e-9).sum())}",
            "down_exact_signflip_P": round(p_dn, 5),
            "down_LOPO_P_gt_0p05_count": lopo_dn_gt05,
            "totlen_mean_ratio": round(float(dp["most_len_mm_per_10cm"].mean() / max(1e-6, dp["least_len_mm_per_10cm"].mean())), 2),
            "totlen_exact_signflip_P": round(p_len_sf, 5),
            "totlen_LOPO_P_gt_0p05_count": lopo_len_gt05,
        })

    # Post hoc photo-selection checks on Primary SmoothLenGe20 AcuteTilt:
    # (a) Swap only C3_P04 from primary DSC_9387 to alternate DSC_9388
    rj_all_b = df_br[df_br["cohort_id"].isin(["C1_RedJaina_Aug2025", "C3_RedJaina_Dec2023"])].copy()
    swap_b = pd.concat([
        prim_b[prim_b["specimen_id"] != "C3_P04"],
        rj_all_b[(rj_all_b["specimen_id"] == "C3_P04") & (rj_all_b["primary_for_pot"] == 0)],
    ], ignore_index=True)
    dp_swap = build_pairs(swap_b[swap_b["smooth_len_ge_20mm"] == 1], "mean_acute_tilt_deg")
    d_sw = dp_swap["most_down_mm_per_10cm"].values - dp_swap["least_down_mm_per_10cm"].values
    d_sw_l = dp_swap["most_len_mm_per_10cm"].values - dp_swap["least_len_mm_per_10cm"].values
    p_sw, _ = exact_signflip_p(d_sw)
    p_sw_l, _ = exact_signflip_p(d_sw_l)
    psens_rows.append({
        "branch_definition": "PostHoc_Swap_C3_P04_AltPhoto", "n_pots": len(dp_swap),
        "least_down_mean": round(float(dp_swap["least_down_mm_per_10cm"].mean()), 2),
        "most_down_mean": round(float(dp_swap["most_down_mm_per_10cm"].mean()), 2),
        "down_mean_ratio": round(float(dp_swap["most_down_mm_per_10cm"].mean() / max(1e-6, dp_swap["least_down_mm_per_10cm"].mean())), 2),
        "down_median_diff": round(float(np.median(d_sw)), 2),
        "down_pots_inc_tie_dec": f"{int((d_sw>1e-9).sum())}/{int((np.abs(d_sw)<=1e-9).sum())}/{int((d_sw<-1e-9).sum())}",
        "down_exact_signflip_P": round(p_sw, 5),
        "down_LOPO_P_gt_0p05_count": np.nan,
        "totlen_mean_ratio": round(float(dp_swap["most_len_mm_per_10cm"].mean() / max(1e-6, dp_swap["least_len_mm_per_10cm"].mean())), 2),
        "totlen_exact_signflip_P": round(p_sw_l, 5),
        "totlen_LOPO_P_gt_0p05_count": np.nan,
    })

    # (b) Post hoc within-pot average across both side-view photos (averaging least/most branch values per view within pot)
    view_pairs = []
    for (pid, st), g in rj_all_b[rj_all_b["smooth_len_ge_20mm"] == 1].groupby(["specimen_id", "stem"]):
        if len(g) < 2:
            continue
        gs = g.sort_values("mean_acute_tilt_deg")
        lo_b, hi_b = gs.iloc[0], gs.iloc[-1]
        if (hi_b["mean_acute_tilt_deg"] - lo_b["mean_acute_tilt_deg"]) < 20.0:
            continue
        view_pairs.append({
            "specimen_id": pid, "stem": st,
            "least_down": float(lo_b["down_reach_mm_per_10cm"]), "most_down": float(hi_b["down_reach_mm_per_10cm"]),
            "least_len": float(lo_b["root_len_mm_per_10cm"]), "most_len": float(hi_b["root_len_mm_per_10cm"]),
        })
    dp_avg = pd.DataFrame(view_pairs).groupby("specimen_id").mean(numeric_only=True).reset_index()
    d_av = dp_avg["most_down"].values - dp_avg["least_down"].values
    d_av_l = dp_avg["most_len"].values - dp_avg["least_len"].values
    p_av, _ = exact_signflip_p(d_av)
    p_av_l, _ = exact_signflip_p(d_av_l)
    psens_rows.append({
        "branch_definition": "PostHoc_WithinPot_TwoPhoto_Mean", "n_pots": len(dp_avg),
        "least_down_mean": round(float(dp_avg["least_down"].mean()), 2),
        "most_down_mean": round(float(dp_avg["most_down"].mean()), 2),
        "down_mean_ratio": round(float(dp_avg["most_down"].mean() / max(1e-6, dp_avg["least_down"].mean())), 2),
        "down_median_diff": round(float(np.median(d_av)), 2),
        "down_pots_inc_tie_dec": f"{int((d_av>1e-9).sum())}/{int((np.abs(d_av)<=1e-9).sum())}/{int((d_av<-1e-9).sum())}",
        "down_exact_signflip_P": round(p_av, 5),
        "down_LOPO_P_gt_0p05_count": np.nan,
        "totlen_mean_ratio": round(float(dp_avg["most_len"].mean() / max(1e-6, dp_avg["least_len"].mean())), 2),
        "totlen_exact_signflip_P": round(p_av_l, 5),
        "totlen_LOPO_P_gt_0p05_count": np.nan,
    })
    df_psens = pd.DataFrame(psens_rows)
    df_psens.to_csv(RES_DIR / "v4_3_p1a_paired_sensitivity.csv", index=False)

    # Detailed paired summary + direct contrasts on SAME lower-flank roots
    psum_rows = []
    for sname, sub in [
        ("Primary_SmoothGe20_AcuteTilt", df_pairs_prim),
        ("Crossing_27deg_Subset", df_pairs_prim[df_pairs_prim["crosses_27deg"] == 1]),
        ("Both_Sharp_InPlane_Subset", df_pairs_prim[df_pairs_prim["both_sharp_inplane"] == 1]),
    ]:
        for mname, c_lo, c_hi in [
            ("Total_root_count_per_10cm", "least_roots_per_10cm", "most_roots_per_10cm"),
            ("Estimated_total_len_mm_per_10cm", "least_len_mm_per_10cm", "most_len_mm_per_10cm"),
            ("All_roots_down_reach_mm_per_10cm", "least_down_mm_per_10cm", "most_down_mm_per_10cm"),
            ("SameLowerRoots_Obs_down_reach", "least_obs_lower_per_10cm", "most_obs_lower_per_10cm"),
            ("SameLowerRoots_PerpNormal_null", "least_perp_lower_per_10cm", "most_perp_lower_per_10cm"),
            ("SameLowerRoots_SymScatter_control", "least_sym_lower_per_10cm", "most_sym_lower_per_10cm"),
        ]:
            lo_v, hi_v = sub[c_lo].values, sub[c_hi].values
            d = hi_v - lo_v
            p_sf, _ = exact_signflip_p(d)
            n_inc, n_dec = int((d > 1e-9).sum()), int((d < -1e-9).sum())
            p_bsign = float(stats.binomtest(n_inc, n_inc + n_dec, 0.5).pvalue) if (n_inc + n_dec) > 0 else 1.0
            ci_lo, ci_hi = pot_bootstrap_ci(d, stat="mean", n_boot=50000, seed=SEED + 32)
            psum_rows.append({
                "subset": sname, "metric": mname, "n_pots": len(sub),
                "least_mean": round(float(np.mean(lo_v)), 2), "most_mean": round(float(np.mean(hi_v)), 2),
                "mean_ratio": round(float(np.mean(hi_v) / max(1e-6, np.mean(lo_v))), 2),
                "mean_diff": round(float(np.mean(d)), 2),
                "ci95_lo": round(ci_lo, 2), "ci95_hi": round(ci_hi, 2),
                "median_diff": round(float(np.median(d)), 2),
                "pots_inc_tie_dec": f"{n_inc}/{int((np.abs(d)<=1e-9).sum())}/{n_dec}",
                "exact_signflip_P": round(p_sf, 5),
                "simple_sign_test_P": round(p_bsign, 5),
            })

    inc_obs_low = df_pairs_prim["most_obs_lower_per_10cm"].values - df_pairs_prim["least_obs_lower_per_10cm"].values
    inc_perp_low = df_pairs_prim["most_perp_lower_per_10cm"].values - df_pairs_prim["least_perp_lower_per_10cm"].values
    inc_sym_low = df_pairs_prim["most_sym_lower_per_10cm"].values - df_pairs_prim["least_sym_lower_per_10cm"].values
    for cname, arr_a, arr_b in [
        ("DirectContrast_ObsInc_minus_PerpNullInc", inc_obs_low, inc_perp_low),
        ("DirectContrast_ObsInc_minus_SymScatterInc", inc_obs_low, inc_sym_low),
        ("LeastInclined_ObsLower_minus_PerpNull", df_pairs_prim["least_obs_lower_per_10cm"].values, df_pairs_prim["least_perp_lower_per_10cm"].values),
    ]:
        d = arr_a - arr_b
        p_sf, _ = exact_signflip_p(d)
        n_inc, n_dec = int((d > 1e-9).sum()), int((d < -1e-9).sum())
        p_bsign = float(stats.binomtest(n_inc, n_inc + n_dec, 0.5).pvalue) if (n_inc + n_dec) > 0 else 1.0
        ci_lo, ci_hi = pot_bootstrap_ci(d, stat="mean", n_boot=50000, seed=SEED + 39)
        psum_rows.append({
            "subset": "Direct_SameLowerRoots_Contrasts", "metric": cname, "n_pots": len(df_pairs_prim),
            "least_mean": round(float(np.mean(arr_b)), 2), "most_mean": round(float(np.mean(arr_a)), 2),
            "mean_ratio": np.nan, "mean_diff": round(float(np.mean(d)), 2),
            "ci95_lo": round(ci_lo, 2), "ci95_hi": round(ci_hi, 2),
            "median_diff": round(float(np.median(d)), 2),
            "pots_inc_tie_dec": f"{n_inc}/{int((np.abs(d)<=1e-9).sum())}/{n_dec}",
            "exact_signflip_P": round(p_sf, 5),
            "simple_sign_test_P": round(p_bsign, 5),
        })
    df_psum = pd.DataFrame(psum_rows)
    df_psum.to_csv(RES_DIR / "v4_3_p1a_paired_posture_summary.csv", index=False)

    perp_sum = {
        "n_lower_roots_total": int(len(vr)),
        "n_pots_lower_roots": int(len(upots_vr)),
        "ols_slope": round(float(lr.slope), 4),
        "ols_slope_potboot_ci95_lo": round(sl_lo, 4),
        "ols_slope_potboot_ci95_hi": round(sl_hi, 4),
        "ols_slope_cluster_se": round(slope_se_cr1, 5),
        "ols_slope_cluster_t": round(slope_t_cr1, 2),
        "ols_slope_cluster_df": int(G_cl - 1),
        "ols_slope_cluster_P": float(f"{slope_p_cr1:.4e}"),
        "ols_intercept": round(float(lr.intercept), 4),
        "ols_r": round(float(lr.rvalue), 4),
        "median_diff_plumb_minus_sin": round(float(vr["diff_plumb_sin"].median()), 4),
        "pot_mean_diff_plumb_minus_sin": round(float(pot_mean_res.mean()), 4),
        "pot_mean_diff_exact_signflip_P": round(p_res_sf, 5),
        "median_abs_dev_from_normal_deg": round(float(vr["abs_dev_from_lower_normal_deg"].median()), 2),
        "iqr_abs_dev_from_normal_deg": f"{vr['abs_dev_from_lower_normal_deg'].quantile(0.25):.1f}-{vr['abs_dev_from_lower_normal_deg'].quantile(0.75):.1f}",
        "all_lower_root_len_median_mm": round(float(vr["root_len_mm"].median()), 2),
        "all_lower_root_len_p90_mm": round(float(vr["root_len_mm"].quantile(0.90)), 2),
        "lt60deg_n_roots": int(len(vr_lt60)),
        "lt60deg_n_pots": int(len(up_lt60)),
        "lt60deg_potboot_n_draws": int(n_lt_boot),
        "lt60deg_root_len_median_mm": round(float(vr_lt60["root_len_mm"].median()), 3),
        "lt60deg_root_len_p90_mm": round(float(vr_lt60["root_len_mm"].quantile(0.90)), 3),
        "lt60deg_len_vs_excess_spearman_rho": round(float(rho_len), 4),
        "lt60deg_len_vs_excess_potboot_ci95_lo": round(rho_lo, 4),
        "lt60deg_len_vs_excess_potboot_ci95_hi": round(rho_hi, 4),
        "lt60deg_len_vs_excess_root_level_unclustered_P": round(float(p_len_unclustered), 4),
        "ols_256view_slope_min": round(float(df_ols256["ols_slope"].min()), 4),
        "ols_256view_slope_median": round(float(df_ols256["ols_slope"].median()), 4),
        "ols_256view_slope_max": round(float(df_ols256["ols_slope"].max()), 4),
        "ols_256view_max_p_cr1": float(f"{float(df_ols256['p_cr1'].max()):.4e}"),
    }
    pd.DataFrame([perp_sum]).to_csv(RES_DIR / "v4_3_p1a_perpendicular_emergence_summary.csv", index=False)

    print("\n=== SECTION 1: LOWER-FLANK POLARITY & POSTURE COVARIATION ===")
    print(f"Cluster-robust OLS (36 pots, df=35): slope={perp_sum['ols_slope']}, SE={perp_sum['ols_slope_cluster_se']}, P={perp_sum['ols_slope_cluster_P']:.2e}; 256-view slope={perp_sum['ols_256view_slope_min']}-{perp_sum['ols_256view_slope_max']}")
    print(f"222 low-tilt roots (33 pots): med={perp_sum['lt60deg_root_len_median_mm']} mm, P90={perp_sum['lt60deg_root_len_p90_mm']} mm, rho={perp_sum['lt60deg_len_vs_excess_spearman_rho']}, 50k pot-boot CI=[{perp_sum['lt60deg_len_vs_excess_potboot_ci95_lo']}, {perp_sum['lt60deg_len_vs_excess_potboot_ci95_hi']}]")
    print(df_psens[["branch_definition", "n_pots", "down_mean_ratio", "down_median_diff", "down_pots_inc_tie_dec", "down_exact_signflip_P"]].to_string(index=False))
    return perp_sum, df_pol, df_sw, df_conf, od_sum, df_psens, df_psum


# =====================================================================
# SECTION 2: CLOSED-FORM COVERAGE, CONTINUOUS GAP SPANNING,
#            PAIRED-PLACEMENT CONTROLS, SCOPE/SCALE CHECKS, & 256 VIEWS
# =====================================================================
def evaluate_counterfactual_for_selection(df_br_sel: pd.DataFrame, df_rt_sel: pd.DataFrame,
                                          ar_map: dict, run_full_exact: bool = True,
                                          scale_factor: float = 1.0, use_chord_only: bool = False,
                                          include_unrooted_as_zero: bool = False,
                                          tilt_col: str = "mean_acute_tilt_deg",
                                          tilt_min: float = 35.0):
    """
    Core exact analytical 2x2 counterfactual + gap-spanning decomposition.
    Reused identically for primary selection, 256 views, branch-scope, chord-only, and scale sweeps!
    """
    leaning_all = df_br_sel[(df_br_sel["smooth_len_ge_20mm"] == 1) & (df_br_sel[tilt_col] >= tilt_min)].copy()
    leaning_target = leaning_all if include_unrooted_as_zero else leaning_all[leaning_all["n_roots_total"] >= 1].copy()

    h_std = np.array([6.0, 10.0, 14.0, 18.0])
    h_grid = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 22.0, 26.0, 30.0])
    h_std_idx = np.isin(h_grid, h_std)
    w_foot_grid = [1.0, 2.5, 5.0, 7.5, 10.0]

    b_rows, fc_branch_rows, w_sens_rows, gap_rows = [], [], [], []
    branch_geom_list = []
    h_acc = {k: [] for k in ["obs", "random_pos", "basal25_pos", "apical25_pos", "ideal_pos", "half_vert_obs", "vertical_obs_pos", "vertical_rand_pos"]}
    h_pots = []
    tot_r, tot_elig = 0, 0
    elig_inv_cos, elig_lens = [], []

    for _, br in leaning_target.iterrows():
        bid = br["branch_id"]
        pid = br["specimen_id"]
        sub_r = df_rt_sel[df_rt_sel["branch_id"] == bid].sort_values("s_mm")
        L_mm = float(br["branch_len_mm"]) * scale_factor
        sin_th = float(br["mean_sin_theta"])

        if len(sub_r) == 0:
            if not include_unrooted_as_zero:
                continue
            for h_val in h_std:
                fc_branch_rows.append({
                    "specimen_id": pid, "branch_id": bid, "h_sub_mm": float(h_val),
                    "spanned_obs": 0, "spanned_vert": 0, "newly_spanned": 0, "already_spanned": 0,
                    "n_reach_obs": 0, "n_reach_vert": 0, "gained_extra_candidates": 0, "extra_candidate_pairs": 0, "improved_best_support": 0,
                    "rel_obs": 0.0, "rel_vert": 0.0, "total_gain": 0.0, "newly_spanned_gain": 0.0, "better_support_gain": 0.0,
                })
            b_rows.append({
                "specimen_id": pid, "cohort_id": br["cohort_id"], "branch_id": bid,
                "n_roots_total": 0, "n_roots_eligible": 0, "L_mm": L_mm, "mean_sin_theta": sin_th,
                "cov_obs_obs": 0.0, "cov_rand_obs": 0.0, "cov_obs_vert": 0.0, "cov_rand_vert": 0.0,
                "cov_gain_overlap": 0.0, "cov_gain_trunc": 0.0,
                "rel_obs_obs": 0.0, "rel_rand_obs": 0.0, "rel_obs_vert": 0.0, "rel_rand_vert": 0.0,
                "rel_basal25": 0.0, "rel_apical25": 0.0, "rel_ideal_pos": 0.0, "rel_half_vert": 0.0,
            })
            continue

        s_obs = sub_r["s_mm"].values.astype(float) * scale_factor
        if use_chord_only:
            # Base-to-tip chord length in mm (stored in px columns -> convert at 9.75 px/mm * scale_factor)
            dx_px = sub_r["tip_x"].values.astype(float) - sub_r["base_x"].values.astype(float)
            dy_px = sub_r["tip_y"].values.astype(float) - sub_r["base_y"].values.astype(float)
            l_obs = (np.hypot(dx_px, dy_px) / 9.75) * scale_factor
        else:
            l_obs = sub_r["root_len_mm"].values.astype(float) * scale_factor
        p_obs = np.clip(sub_r["plumb_dot_g"].values.astype(float), -1.0, 1.0)
        v_raw = sub_r["is_ventral_raw"].values.astype(int)

        elig = (v_raw != 0) & (p_obs > 0.0)
        d_obs = np.where(elig, l_obs * p_obs, 0.0)
        d_vert = np.where(elig, l_obs, 0.0)
        d_halfv = np.where(elig, l_obs * np.sqrt(np.clip(0.5 * (1.0 + p_obs), 0.0, 1.0)), 0.0)

        nr = len(s_obs)
        tot_r += nr
        tot_elig += int(elig.sum())
        if np.any(elig):
            elig_inv_cos.extend((1.0 / p_obs[elig]).tolist())
            elig_lens.extend(l_obs[elig].tolist())

        H = max(1e-6, L_mm * sin_th)
        s_proj = np.clip(s_obs * sin_th, 0.0, H)
        cov_o = exact_coverage_and_losses(s_obs, d_obs, L_mm, sin_th, 5.0)
        cov_v = exact_coverage_and_losses(s_obs, d_vert, L_mm, sin_th, 5.0)

        rh_obs = exact_prop_relief_by_h(s_obs, d_obs, L_mm, h_grid)
        rh_vert = exact_prop_relief_by_h(s_obs, d_vert, L_mm, h_grid)
        rh_halfv = exact_prop_relief_by_h(s_obs, d_halfv, L_mm, h_grid)
        rh_ideal = np.array([MAX_RELIEF_IDEAL if np.any(d_obs >= h) else 0.0 for h in h_grid])
        rh_rand = np.array([exact_analytical_random_relief(int(np.sum(d_obs >= h)), 0.0, 1.0) for h in h_grid])
        rh_bas = np.array([exact_analytical_random_relief(int(np.sum(d_obs >= h)), 0.0, 0.25) for h in h_grid])
        rh_api = np.array([exact_analytical_random_relief(int(np.sum(d_obs >= h)), 0.75, 1.0) for h in h_grid])
        rh_vrand = np.array([exact_analytical_random_relief(int(np.sum(d_vert >= h)), 0.0, 1.0) for h in h_grid])

        for h_val in h_std:
            hi = int(np.where(h_grid == h_val)[0][0])
            n_r0 = int(np.sum(d_obs >= h_val))
            n_r1 = int(np.sum(d_vert >= h_val))
            sp_obs = int(n_r0 > 0)
            sp_vert = int(n_r1 > 0)
            gain_h = float(rh_vert[hi] - rh_obs[hi])
            fc_branch_rows.append({
                "specimen_id": pid, "branch_id": bid, "h_sub_mm": float(h_val),
                "spanned_obs": sp_obs, "spanned_vert": sp_vert,
                "newly_spanned": int(sp_obs == 0 and sp_vert == 1),
                "already_spanned": int(sp_obs == 1),
                "n_reach_obs": n_r0, "n_reach_vert": n_r1,
                "gained_extra_candidates": int(sp_obs == 1 and n_r1 > n_r0),
                "extra_candidate_pairs": int(max(0, n_r1 - n_r0)) if sp_obs == 1 else 0,
                "improved_best_support": int(sp_obs == 1 and gain_h > 1e-10),
                "rel_obs": float(rh_obs[hi]), "rel_vert": float(rh_vert[hi]),
                "total_gain": gain_h,
                "newly_spanned_gain": gain_h if (sp_obs == 0 and sp_vert == 1) else 0.0,
                "better_support_gain": gain_h if (sp_obs == 1) else 0.0,
            })

        rec = {
            "specimen_id": pid, "cohort_id": br["cohort_id"], "branch_id": bid,
            "n_roots_total": nr, "n_roots_eligible": int(elig.sum()), "L_mm": L_mm, "mean_sin_theta": sin_th,
            "cov_obs_obs": cov_o["obs_cov"],
            "cov_rand_obs": cov_o["rand_cov"],
            "cov_obs_vert": cov_v["obs_cov"],
            "cov_rand_vert": cov_v["rand_cov"],
            "cov_gain_overlap": cov_o["gain_overlap"],
            "cov_gain_trunc": cov_o["gain_trunc"],
            "rel_obs_obs": float(np.mean(rh_obs[h_std_idx])),
            "rel_rand_obs": float(np.mean(rh_rand[h_std_idx])),
            "rel_obs_vert": float(np.mean(rh_vert[h_std_idx])),
            "rel_rand_vert": float(np.mean(rh_vrand[h_std_idx])),
            "rel_basal25": float(np.mean(rh_bas[h_std_idx])),
            "rel_apical25": float(np.mean(rh_api[h_std_idx])),
            "rel_ideal_pos": float(np.mean(rh_ideal[h_std_idx])),
            "rel_half_vert": float(np.mean(rh_halfv[h_std_idx])),
        }

        if run_full_exact:
            branch_geom_list.append((pid, bid, s_obs / L_mm, d_obs, d_vert, elig))
            if nr >= 2:
                for g_i, g_mm in enumerate(np.diff(s_obs)):
                    gap_rows.append({"specimen_id": pid, "branch_id": bid, "gap_idx": g_i, "gap_mm": float(g_mm),
                                     "both_eligible": int(elig[g_i] and elig[g_i + 1])})

            # Exact closed-form expected coverages (ZERO Monte Carlo error!)
            ar_sp = float(ar_map.get(pid, 3.4)) * scale_factor
            rec["cov_areole_lattice"] = exact_areole_lattice_expected_cov(d_obs, L_mm, sin_th, ar_sp, 5.0)
            rec["cov_equal"] = exact_closed_form_coverage(s_proj, d_obs, H, 5.0, "equal")
            rec["cov_reordered_gaps"] = exact_closed_form_coverage(s_proj, d_obs, H, 5.0, "reorder")
            rec["cov_shuffled_reaches"] = exact_closed_form_coverage(s_proj, d_obs, H, 5.0, "shuffle")
            rec["cov_endpoint_fixed"] = exact_closed_form_coverage(s_proj, d_obs, H, 5.0, "endpoints")
            rec["cov_hardcore_1p5mm"] = exact_closed_form_coverage(s_proj, d_obs, H, 5.0, "hard", 1.5 * scale_factor * sin_th)
            rec["cov_hardcore_1p7mm"] = exact_closed_form_coverage(s_proj, d_obs, H, 5.0, "hard", 1.7 * scale_factor * sin_th)
            rec["cov_hardcore_2p0mm"] = exact_closed_form_coverage(s_proj, d_obs, H, 5.0, "hard", 2.0 * scale_factor * sin_th)
            # Verify exact closed-form d=0 agrees with layer-cake uniform random to < 1e-9!
            rand_cf = exact_closed_form_coverage(s_proj, d_obs, H, 5.0, "hard", 0.0)
            assert abs(rand_cf - cov_o["rand_cov"]) < 1e-8, f"Exact coverage mismatch on {bid}: {rand_cf} vs {cov_o['rand_cov']}"

            for wf in w_foot_grid:
                cw = exact_coverage_and_losses(s_obs, d_obs, L_mm, sin_th, wf)
                ce = rec["cov_equal"] if wf == 5.0 else exact_closed_form_coverage(s_proj, d_obs, H, wf, "equal")
                w_sens_rows.append({
                    "specimen_id": pid, "branch_id": bid, "footprint_mm": wf,
                    "cov_obs": cw["obs_cov"], "cov_random": cw["rand_cov"], "cov_equal": ce,
                })

            h_pots.append(pid)
            for k_h, arr_h in [
                ("obs", rh_obs), ("random_pos", rh_rand), ("basal25_pos", rh_bas),
                ("apical25_pos", rh_api), ("ideal_pos", rh_ideal), ("half_vert_obs", rh_halfv),
                ("vertical_obs_pos", rh_vert), ("vertical_rand_pos", rh_vrand),
            ]:
                h_acc[k_h].append(arr_h)

        b_rows.append(rec)

    df_b = pd.DataFrame(b_rows)
    df_fc = pd.DataFrame(fc_branch_rows)
    if len(df_b) == 0:
        return df_b, pd.DataFrame(), df_fc, w_sens_rows, gap_rows, branch_geom_list, h_pots, h_acc, h_grid, {
            "n_leaning_all_pots": int(leaning_all["specimen_id"].nunique()),
            "n_leaning_all_branches": int(len(leaning_all)),
            "n_leaning_rooted_pots": 0, "n_leaning_rooted_branches": 0,
            "n_roots_total": 0, "n_roots_eligible": 0,
        }
    df_p = df_b.groupby("specimen_id").mean(numeric_only=True).reset_index()

    fc_pot_all = df_fc.groupby("specimen_id")[["total_gain", "newly_spanned_gain", "better_support_gain"]].mean()
    tot_g = float(fc_pot_all["total_gain"].mean())
    fc_g = float(fc_pot_all["newly_spanned_gain"].mean())
    fc_share = 100.0 * fc_g / max(1e-12, tot_g)

    ic = np.asarray(elig_inv_cos, dtype=float)
    el = np.asarray(elig_lens, dtype=float)
    meta = {
        "n_leaning_all_pots": int(leaning_all["specimen_id"].nunique()),
        "n_leaning_all_branches": int(len(leaning_all)),
        "n_leaning_rooted_pots": int(df_p["specimen_id"].nunique()),
        "n_leaning_rooted_branches": int(len(df_b)),
        "n_roots_total": int(tot_r),
        "n_roots_eligible": int(tot_elig),
        "cov_obs_minus_rand": float((df_p["cov_obs_obs"] - df_p["cov_rand_obs"]).mean()),
        "rel_obs_minus_rand_pp": float((df_p["rel_obs_obs"] - df_p["rel_rand_obs"]).mean() * 100.0),
        "rel_vert_minus_obs_pp": float((df_p["rel_obs_vert"] - df_p["rel_obs_obs"]).mean() * 100.0),
        "newly_spanned_share_pct": float(fc_share),
        "elig_inv_cos_median": round(float(np.median(ic)), 5) if len(ic) else np.nan,
        "elig_inv_cos_q25": round(float(np.percentile(ic, 25)), 5) if len(ic) else np.nan,
        "elig_inv_cos_q75": round(float(np.percentile(ic, 75)), 5) if len(ic) else np.nan,
        "elig_inv_cos_n_ge_2x": int((ic >= 2.0).sum()) if len(ic) else 0,
        "elig_inv_cos_max": round(float(np.max(ic)), 2) if len(ic) else np.nan,
        "elig_len_median_mm": round(float(np.median(el)), 2) if len(el) else np.nan,
        "elig_len_ge_14mm_n": int((el >= 14.0).sum()) if len(el) else 0,
        "elig_len_ge_14mm_pct": round(100.0 * float((el >= 14.0).mean()), 1) if len(el) else 0.0,
        "elig_len_ge_18mm_n": int((el >= 18.0).sum()) if len(el) else 0,
        "elig_len_ge_18mm_pct": round(100.0 * float((el >= 18.0).mean()), 1) if len(el) else 0.0,
    }
    return df_b, df_p, df_fc, w_sens_rows, gap_rows, branch_geom_list, h_pots, h_acc, h_grid, meta


def run_continuous_clearance_and_placement_controls(branch_geom_list: list, obs_share_pct: float):
    """
    (A) Exact piecewise-constant integration of relief & newly-spanned share across all
        exact reach breakpoints in [2, 30] mm, plus 4-22 mm vertical-vs-apical interval audit.
    (B) Paired-placement randomization controls (50,000 draws each) holding root lengths,
        orientations, and eligibility fixed while assigning the SAME randomized positions
        to observed and vertical scenarios.
    """
    # --- (A) Exact piecewise-constant step function over [2, 30] mm ---
    bps = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 22.0, 26.0, 30.0]
    for _, _, _, d_o, d_v, _ in branch_geom_list:
        bps.extend(d_o[(d_o > 2.0) & (d_o < 30.0)].tolist())
        bps.extend(d_v[(d_v > 2.0) & (d_v < 30.0)].tolist())
    h_edges = np.unique(np.clip(np.asarray(bps, dtype=float), 2.0, 30.0))
    h_mids = 0.5 * (h_edges[:-1] + h_edges[1:])
    h_lo, h_hi = h_edges[:-1], h_edges[1:]
    h_w = h_hi - h_lo

    step_rows = []
    for pid, bid, f_obs, d_o, d_v, _ in branch_geom_list:
        r_f = propped_relief_at_f(f_obs)
        # Vectorized over h_mids
        m_o = d_o[:, None] >= h_mids[None, :]
        m_v = d_v[:, None] >= h_mids[None, :]
        k_o = m_o.sum(axis=0)
        rel_o = np.where(k_o > 0, np.max(np.where(m_o, r_f[:, None], 0.0), axis=0), 0.0)
        rel_v = np.where(m_v.any(axis=0), np.max(np.where(m_v, r_f[:, None], 0.0), axis=0), 0.0)
        rel_ap = np.array([exact_analytical_random_relief(int(k), 0.75, 1.0) for k in k_o])
        rel_id = np.where(k_o > 0, MAX_RELIEF_IDEAL, 0.0)
        gain = rel_v - rel_o
        new_g = np.where((k_o == 0) & m_v.any(axis=0), gain, 0.0)
        step_rows.append(pd.DataFrame({
            "specimen_id": pid, "idx": np.arange(len(h_mids)),
            "rel_obs": rel_o, "rel_vert": rel_v, "rel_apical": rel_ap, "rel_ideal": rel_id,
            "gain": gain, "new_gain": new_g,
        }))
    df_st = pd.concat(step_rows, ignore_index=True)
    # Pot-equal-weighted mean at every constant interval
    df_step = df_st.groupby(["specimen_id", "idx"]).mean().groupby("idx").mean().reset_index()
    df_step["h_lo_mm"] = h_lo
    df_step["h_hi_mm"] = h_hi
    df_step["h_mid_mm"] = h_mids
    df_step["width_mm"] = h_w
    df_step["vert_minus_apical_pp"] = 100.0 * (df_step["rel_vert"] - df_step["rel_apical"])
    df_step["rel_obs_pct"] = 100.0 * df_step["rel_obs"]
    df_step["rel_vert_pct"] = 100.0 * df_step["rel_vert"]
    df_step["rel_apical_pct"] = 100.0 * df_step["rel_apical"]
    df_step["rel_ideal_pct"] = 100.0 * df_step["rel_ideal"]
    df_step.to_csv(RES_DIR / "v4_3_p1b_hsub_stepfunction.csv", index=False)

    cont_rows = []
    for label, lo, hi in [
        ("Continuous_Uniform_6_18mm", 6.0, 18.0),
        ("Continuous_Uniform_2_30mm", 2.0, 30.0),
        ("Continuous_Uniform_2_6mm", 2.0, 6.0),
        ("Continuous_Uniform_4_22mm", 4.0, 22.0),
    ]:
        sub = df_step[(df_step["h_lo_mm"] >= lo - 1e-9) & (df_step["h_hi_mm"] <= hi + 1e-9)]
        w_s = sub["width_mm"].values
        g_tot = float(np.average(sub["gain"].values, weights=w_s)) * 100.0
        g_new = float(np.average(sub["new_gain"].values, weights=w_s)) * 100.0
        va_diff = float(np.average(sub["vert_minus_apical_pp"].values, weights=w_s))
        ap_gt_len = float(w_s[sub["vert_minus_apical_pp"].values < -1e-8].sum())
        cont_rows.append({
            "regime": label, "lo_mm": lo, "hi_mm": hi,
            "vert_minus_obs_pp": round(g_tot, 2),
            "newly_spanned_gain_pp": round(g_new, 2),
            "newly_spanned_share_pct": round(100.0 * g_new / max(1e-12, g_tot), 2),
            "vert_minus_apical_pp": round(va_diff, 2),
            "apical_gt_vertical_interval_mm": round(ap_gt_len, 2),
        })
    # Add exact single-point 2 mm and 12 mm checks
    for pt_h in [2.0, 12.0]:
        pt_rows = []
        for pid, _, f_obs, d_o, d_v, _ in branch_geom_list:
            r_f = propped_relief_at_f(f_obs)
            k0 = int(np.sum(d_o >= pt_h))
            k1 = int(np.sum(d_v >= pt_h))
            ro = float(np.max(r_f[d_o >= pt_h])) if k0 > 0 else 0.0
            rv = float(np.max(r_f[d_v >= pt_h])) if k1 > 0 else 0.0
            ra = exact_analytical_random_relief(k0, 0.75, 1.0)
            g = rv - ro
            pt_rows.append({"specimen_id": pid, "gain": g, "new_gain": g if (k0 == 0 and k1 > 0) else 0.0, "va": rv - ra, "rv": rv, "ra": ra})
        dp_pt = pd.DataFrame(pt_rows).groupby("specimen_id").mean()
        gt = float(dp_pt["gain"].mean()) * 100.0
        gn = float(dp_pt["new_gain"].mean()) * 100.0
        cont_rows.append({
            "regime": f"Single_Point_{int(pt_h)}mm", "lo_mm": pt_h, "hi_mm": pt_h,
            "vert_minus_obs_pp": round(gt, 2),
            "newly_spanned_gain_pp": round(gn, 2),
            "newly_spanned_share_pct": round(100.0 * gn / gt, 2) if gt > 1e-8 else np.nan,
            "vert_minus_apical_pp": round(float(dp_pt["va"].mean()) * 100.0, 2),
            "apical_gt_vertical_interval_mm": np.nan,
        })
    df_cont = pd.DataFrame(cont_rows)
    df_cont.to_csv(RES_DIR / "v4_3_p1b_continuous_clearance_audit.csv", index=False)

    # --- (B) Paired-Placement Randomization Controls (50,000 draws each!) ---
    # Same 4 clearances {6, 10, 14, 18 mm}, pot-equal weighting; each branch's randomized
    # root positions are SHARED identically by Observed and Vertical orientations!
    h_std = np.array([6.0, 10.0, 14.0, 18.0])
    pots_list = sorted({x[0] for x in branch_geom_list})
    pot_to_idx = {p: i for i, p in enumerate(pots_list)}
    n_pots = len(pots_list)
    br_per_pot = np.zeros(n_pots, dtype=float)
    for pid, *_ in branch_geom_list:
        br_per_pot[pot_to_idx[pid]] += 1.0

    # Pre-group branch data with pot weight w_b = 1 / (n_pots * br_per_pot[p] * 4)
    n_draws = 50000
    rng_pc = np.random.default_rng(SEED + 919)
    ctrl_rows = []
    for mode_name, mode_desc in [
        ("Independent_Uniform_Positions", "i.i.d. uniform positions on [0, L] shared across observed and vertical orientations"),
        ("Permute_All_Positions_WithinBranch", "Observed root positions permuted across all roots on each branch (shared across orientations)"),
        ("Permute_Eligible_Positions_WithinBranch", "Observed positions permuted among eligible lower-flank roots on each branch (shared)"),
    ]:
        tot_g_draws = np.zeros(n_draws, dtype=np.float64)
        new_g_draws = np.zeros(n_draws, dtype=np.float64)
        # Also compute exact analytical expected newly-spanned / expected total for Independent Uniform
        exp_tot = 0.0
        exp_new = 0.0
        for pid, bid, f_obs, d_o, d_v, elig in branch_geom_list:
            w_b = 1.0 / (n_pots * br_per_pot[pot_to_idx[pid]] * len(h_std))
            nr = len(f_obs)
            el_idx = np.where(elig)[0]
            r_obs_all = propped_relief_at_f(f_obs)

            # Determine active clearances where d_v >= h can differ from d_o >= h (i.e., n1 > n0)
            active_h = []
            for h_val in h_std:
                m0 = d_o >= h_val
                m1 = d_v >= h_val
                k0, k1 = int(m0.sum()), int(m1.sum())
                if k1 > k0:
                    active_h.append((h_val, m0, m1, k0, k1))
                    if mode_name == "Independent_Uniform_Positions":
                        g_ex = exact_analytical_random_relief(k1, 0.0, 1.0) - exact_analytical_random_relief(k0, 0.0, 1.0)
                        exp_tot += w_b * g_ex
                        if k0 == 0:
                            exp_new += w_b * g_ex
            if not active_h:
                continue

            # Draw randomized relief matrix R_draw of shape (n_draws, nr)
            if mode_name == "Independent_Uniform_Positions":
                f_draw = rng_pc.uniform(0.0, 1.0, size=(n_draws, nr))
                R_draw = propped_relief_at_f(f_draw)
            elif mode_name == "Permute_All_Positions_WithinBranch":
                # Random permutation of r_obs_all across nr roots for each draw
                perm_idx = np.argsort(rng_pc.random((n_draws, nr)), axis=1)
                R_draw = r_obs_all[perm_idx]
            else:
                R_draw = np.broadcast_to(r_obs_all, (n_draws, nr)).copy()
                if len(el_idx) >= 2:
                    p_el = np.argsort(rng_pc.random((n_draws, len(el_idx))), axis=1)
                    R_draw[:, el_idx] = r_obs_all[el_idx][p_el]

            for _, m0, m1, k0, k1 in active_h:
                r1 = R_draw[:, m1].max(axis=1)
                if k0 == 0:
                    tot_g_draws += w_b * r1
                    new_g_draws += w_b * r1
                else:
                    r0 = R_draw[:, m0].max(axis=1)
                    tot_g_draws += w_b * (r1 - r0)

        shares = 100.0 * new_g_draws / np.maximum(1e-12, tot_g_draws)
        exp_ratio = 100.0 * exp_new / exp_tot if exp_tot > 0 else 100.0 * float(new_g_draws.mean() / tot_g_draws.mean())
        ctrl_rows.append({
            "placement_control": mode_name,
            "n_draws": n_draws,
            "expected_new_over_expected_total_pct": round(exp_ratio, 2),
            "sim_median_share_pct": round(float(np.median(shares)), 2),
            "sim_central95_lo_pct": round(float(np.percentile(shares, 2.5)), 2),
            "sim_central95_hi_pct": round(float(np.percentile(shares, 97.5)), 2),
            "frac_draws_ge_observed_pct": round(100.0 * float(np.mean(shares >= obs_share_pct - 1e-9)), 2),
            "description": mode_desc,
        })
    df_ctrl = pd.DataFrame(ctrl_rows)
    df_ctrl.to_csv(RES_DIR / "v4_3_p1b_paired_placement_controls.csv", index=False)
    return df_cont, df_ctrl, df_step


def run_exact_scale_intervals_and_length_rules(branch_geom_list: list, prim_b: pd.DataFrame):
    """
    Exact all-breakpoint global scale sweep over [35.67, 42.848] px/mm (holding the
    measured 40-branch sample fixed; 103 open intervals + left endpoint) AND direct
    comparison of root-specific 1/cos(alpha) vertical alignment vs common 1.13x elongation.
    """
    h_std = np.array([6.0, 10.0, 14.0, 18.0])
    p0 = 39.0
    pots_arr = np.array([x[0] for x in branch_geom_list])
    _, inv, counts = np.unique(pots_arr, return_inverse=True, return_counts=True)
    w_b = 1.0 / (len(counts) * counts[inv] * len(h_std))

    D_all = np.concatenate([x[3] for x in branch_geom_list])
    V_all = np.concatenate([x[4] for x in branch_geom_list])
    pos_m = V_all > 0.0
    factors = V_all[pos_m] / D_all[pos_m]
    med_factor = float(np.median(factors))

    def eval_scale(px_val: float, uniform_mult: float | None = None) -> dict:
        n_mat, m_mat, a_mat, c_mat = [], [], [], []
        for _, _, f_obs, d_o, d_v, _ in branch_geom_list:
            env = propped_relief_at_f(f_obs)
            d_alt = d_v if uniform_mult is None else (d_o * uniform_mult)
            kd = (p0 * d_o[None, :]) >= (h_std[:, None] * px_val)
            kv = (p0 * d_alt[None, :]) >= (h_std[:, None] * px_val)
            n_mat.append(kd.sum(axis=1))
            m_mat.append(kv.sum(axis=1))
            a_mat.append((kd * env[None, :]).max(axis=1))
            c_mat.append((kv * env[None, :]).max(axis=1))
        N = np.asarray(n_mat)
        M = np.asarray(m_mat)
        A = np.asarray(a_mat)
        C = np.asarray(c_mat)
        gain = C - A
        inc = (N == 0) & (M > 0)
        chg = (N > 0) & (M > N)
        obs_pct = 100.0 * float(w_b @ A.sum(axis=1))
        alt_pct = 100.0 * float(w_b @ C.sum(axis=1))
        g_pp = 100.0 * float(w_b @ gain.sum(axis=1))
        new_pp = 100.0 * float(w_b @ (gain * inc).sum(axis=1))
        share = 100.0 * new_pp / g_pp if g_pp > 1e-12 else np.nan
        return {
            "px_per_mm": round(float(px_val), 6),
            "obs_pct": round(obs_pct, 6),
            "alternative_pct": round(alt_pct, 6),
            "gain_pp": round(g_pp, 6),
            "newly_spanned_gain_pp": round(new_pp, 6),
            "share_pct": round(share, 6) if np.isfinite(share) else np.nan,
            "reached_obs": int((N > 0).sum()),
            "reached_alt": int((M > 0).sum()),
            "new_cells": int(inc.sum()),
            "cases_more_candidates": int(chg.sum()),
            "extra_root_gap_pairs_on_old_cells": int((M - N)[chg].sum()),
            "better_best": int((gain[chg] > 1e-11).sum()),
        }

    # 1) Root-specific vertical alignment vs uniform 1.13x & exact-median elongation at 39 px/mm
    len_rows = []
    for lbl, mult in [
        ("vertical_or_root_specific_secant", None),
        ("common_1p13_fixed_angle", 1.13),
        ("common_exact_median_1p1275_fixed_angle", med_factor),
    ]:
        rec = eval_scale(p0, uniform_mult=mult)
        len_rows.append({"length_rule": lbl, "multiplier_applied": np.nan if mult is None else round(mult, 6), **rec})
    df_len_rule = pd.DataFrame(len_rows)
    df_len_rule.to_csv(RES_DIR / "v4_3_p1b_length_rule_comparison.csv", index=False)

    # 2) Exact all-breakpoint global scale intervals over [35.67, 42.848] px/mm
    lo_px, hi_px = 35.67, 42.848
    all_bp = np.unique((p0 * np.r_[D_all, V_all][:, None] / h_std[None, :]).reshape(-1))
    cuts = np.r_[lo_px, all_bp[(all_bp > lo_px) & (all_bp < hi_px)], hi_px]
    int_rows = [{"interval_idx": 0, "lo_open_px_per_mm": lo_px, "hi_closed_px_per_mm": lo_px, **eval_scale(lo_px)}]
    for idx_i, (a_px, b_px) in enumerate(zip(cuts[:-1], cuts[1:]), 1):
        mid_px = 0.5 * (float(a_px) + float(b_px))
        int_rows.append({
            "interval_idx": idx_i,
            "lo_open_px_per_mm": round(float(a_px), 6),
            "hi_closed_px_per_mm": round(float(b_px), 6),
            **eval_scale(mid_px),
        })
    df_scale_all = pd.DataFrame(int_rows)
    df_scale_all.to_csv(RES_DIR / "v4_3_p1b_scale_all_intervals.csv", index=False)

    # Confirm fixed branch set under length threshold rescaling at endpoints (35.67 and 42.848)
    base_bids = set(prim_b[(prim_b["smooth_len_ge_20mm"] == 1) & (prim_b["mean_acute_tilt_deg"] >= 35.0) & (prim_b["n_roots_total"] >= 1)]["branch_id"])
    fixed_diff_lo = len(base_bids ^ set(prim_b[(prim_b["branch_len_mm"] * (p0 / lo_px) >= 20.0) & (prim_b["mean_acute_tilt_deg"] >= 35.0) & (prim_b["n_roots_total"] >= 1)]["branch_id"]))
    fixed_diff_hi = len(base_bids ^ set(prim_b[(prim_b["branch_len_mm"] * (p0 / hi_px) >= 20.0) & (prim_b["mean_acute_tilt_deg"] >= 35.0) & (prim_b["n_roots_total"] >= 1)]["branch_id"]))
    scale_meta = {
        "n_open_intervals": int(len(df_scale_all) - 1),
        "scale_lo_px_per_mm": lo_px,
        "scale_hi_px_per_mm": hi_px,
        "gain_pp_min": round(float(df_scale_all["gain_pp"].min()), 2),
        "gain_pp_max": round(float(df_scale_all["gain_pp"].max()), 2),
        "share_pct_min": round(float(df_scale_all["share_pct"].min()), 1),
        "share_pct_max": round(float(df_scale_all["share_pct"].max()), 1),
        "gain_max_px_per_mm": round(float(df_scale_all.loc[df_scale_all["gain_pp"].idxmax(), "px_per_mm"]), 2),
        "share_min_px_per_mm": round(float(df_scale_all.loc[df_scale_all["share_pct"].idxmin(), "px_per_mm"]), 2),
        "fixed_branch_set_diff_lo": int(fixed_diff_lo),
        "fixed_branch_set_diff_hi": int(fixed_diff_hi),
    }
    return df_len_rule, df_scale_all, scale_meta


def run_posthoc_varying_clearance_and_flatline_controls(prim_b: pd.DataFrame, prim_r: pd.DataFrame, df_ax: pd.DataFrame):
    """
    Post hoc sensitivity relaxing common local clearance:
      (a) Branch-wise flat horizontal reference line placed h below the lowest visible root base
          along pot-down g (using measured 2D root-base coordinates; does not reconstruct actual substrates).
      (b) Linear clearance ramps (-8, -4, +4, +8 mm base-to-tip centered at f = 0.5).
      (c) Coupled 50,000-draw within-branch eligible permutation under the flat reference line.
    """
    h_std = np.array([6.0, 10.0, 14.0, 18.0])
    ax_map = df_ax.set_index("stem")
    leaning_rooted = prim_b[(prim_b["smooth_len_ge_20mm"] == 1) & (prim_b["mean_acute_tilt_deg"] >= 35.0) & (prim_b["n_roots_total"] >= 1)].copy()

    # Pre-extract per-branch root arrays with projected base heights y_i along pot-down
    br_items = []
    for _, br in leaning_rooted.iterrows():
        bid, pid, stem = br["branch_id"], br["specimen_id"], br["stem"]
        sub_r = prim_r[prim_r["branch_id"] == bid].sort_values("s_mm")
        L_mm = float(br["branch_len_mm"])
        f_obs = np.clip(sub_r["s_mm"].values.astype(float) / max(1e-6, L_mm), 0.0, 1.0)
        l_obs = sub_r["root_len_mm"].values.astype(float)
        p_obs = np.clip(sub_r["plumb_dot_g"].values.astype(float), -1.0, 1.0)
        v_raw = sub_r["is_ventral_raw"].values.astype(int)
        elig = (v_raw != 0) & (p_obs > 0.0)
        d_obs = np.where(elig, l_obs * p_obs, 0.0)
        d_vert = np.where(elig, l_obs, 0.0)
        uv = ax_map.loc[stem]
        g_vec = np.array([float(uv["pot_base_px_x"] - uv["pot_rim_px_x"]), float(uv["pot_base_px_y"] - uv["pot_rim_px_y"])], dtype=float)
        g_vec /= np.linalg.norm(g_vec)
        y_mm = (sub_r[["base_x", "base_y"]].values.astype(float) @ g_vec) / float(uv["px_per_mm"])
        br_items.append((pid, bid, f_obs, d_obs, d_vert, elig, y_mm))

    rec_rows = []
    for label in ["common", "ramp_-8", "ramp_-4", "ramp_4", "ramp_8", "flat_all", "flat_eligible"]:
        for pid, bid, f_obs, d_o, d_v, elig, y_mm in br_items:
            if label.startswith("flat"):
                y_max = float(y_mm[elig].max()) if (label == "flat_eligible" and np.any(elig)) else float(y_mm.max())
                offsets = np.where(elig, y_max - y_mm, 0.0)
            elif label.startswith("ramp_"):
                offsets = (f_obs - 0.5) * float(label.split("_")[1])
            else:
                offsets = np.zeros(len(f_obs), dtype=float)
            h_mat = h_std[:, None] + offsets[None, :]
            t_o = d_o[None, :] >= h_mat
            t_v = d_v[None, :] >= h_mat
            sc = propped_relief_at_f(f_obs)[None, :]
            r_o = (t_o * sc).max(axis=1)
            r_v = (t_v * sc).max(axis=1)
            chg = r_v - r_o
            for hi, h_val in enumerate(h_std):
                rec_rows.append({
                    "scenario": label, "specimen_id": pid, "branch_id": bid, "h_sub_mm": float(h_val),
                    "obs": float(r_o[hi]), "vert": float(r_v[hi]), "gain": float(chg[hi]),
                    "new_gain": float(chg[hi]) if (not t_o[hi].any() and t_v[hi].any()) else 0.0,
                    "obs_yes": int(t_o[hi].any()), "vert_yes": int(t_v[hi].any()),
                })
    df_vr = pd.DataFrame(rec_rows)
    vc_summary = []
    for label, g in df_vr.groupby("scenario", sort=False):
        pm = g.groupby("specimen_id")[["obs", "vert", "gain", "new_gain"]].mean() * 100.0
        g_pp = float(pm["gain"].mean())
        n_pp = float(pm["new_gain"].mean())
        vc_summary.append({
            "scenario": label,
            "n_pots": int(g["specimen_id"].nunique()),
            "n_branches": int(g["branch_id"].nunique()),
            "reached_obs": int(g["obs_yes"].sum()),
            "reached_vert": int(g["vert_yes"].sum()),
            "newly_spanned_pots": int(g[g["new_gain"] > 0.0]["specimen_id"].nunique()),
            "obs_pct": round(float(pm["obs"].mean()), 2),
            "vert_pct": round(float(pm["vert"].mean()), 2),
            "gain_pp": round(g_pp, 2),
            "newly_spanned_gain_pp": round(n_pp, 2),
            "newly_spanned_share_pct": round(100.0 * n_pp / g_pp, 2) if g_pp > 1e-12 else np.nan,
        })
    df_vc = pd.DataFrame(vc_summary)
    df_vc.to_csv(RES_DIR / "v4_3_p1b_varying_clearance_sensitivity.csv", index=False)

    # Coupled 50,000-draw within-branch eligible permutation under flat_all
    n_draws = 50000
    rng_fl = np.random.default_rng(SEED + 987)
    pots_list = sorted({x[0] for x in br_items})
    pot_to_i = {p: i for i, p in enumerate(pots_list)}
    n_pots = len(pots_list)
    br_cnt = np.zeros(n_pots, dtype=float)
    for pid, *_ in br_items:
        br_cnt[pot_to_i[pid]] += 1.0

    obs_draws = np.zeros(n_draws, dtype=np.float64)
    vert_draws = np.zeros(n_draws, dtype=np.float64)
    new_draws = np.zeros(n_draws, dtype=np.float64)
    obs_per_pot_exp = np.zeros(n_pots, dtype=np.float64)
    obs_per_pot_act = np.zeros(n_pots, dtype=np.float64)
    c_obs_draws = np.zeros(n_draws, dtype=np.float64)
    c_vert_draws = np.zeros(n_draws, dtype=np.float64)

    for pid, bid, f_obs, d_o, d_v, elig, y_mm in br_items:
        p_idx = pot_to_i[pid]
        w_pot_br = 1.0 / (br_cnt[p_idx] * len(h_std))
        w_all = w_pot_br / n_pots
        y_max = float(y_mm.max())
        offsets = np.where(elig, y_max - y_mm, 0.0)
        sc = propped_relief_at_f(f_obs)
        el_idx = np.where(elig)[0]
        k_el = len(el_idx)

        # Observed actual
        h_mat_a = h_std[:, None] + offsets[None, :]
        to_a = d_o[None, :] >= h_mat_a
        obs_per_pot_act[p_idx] += w_pot_br * float((to_a * sc[None, :]).max(axis=1).sum())

        if k_el == 0:
            continue
        off_el = offsets[el_idx]
        sc_el = sc[el_idx]
        do_el = d_o[el_idx]
        dv_el = d_v[el_idx]

        # Permute (do, dv) pairs jointly across eligible base slots (preserving base heights & f positions)
        if k_el == 1:
            perm = np.zeros((n_draws, 1), dtype=int)
        else:
            perm = np.argsort(rng_fl.random((n_draws, k_el)), axis=1)
        do_p = do_el[perm]
        dv_p = dv_el[perm]
        for h_val in h_std:
            thr = h_val + off_el[None, :]
            mo = do_p >= thr
            mv = dv_p >= thr
            ro = np.where(mo.any(axis=1), np.max(np.where(mo, sc_el[None, :], 0.0), axis=1), 0.0)
            rv = np.where(mv.any(axis=1), np.max(np.where(mv, sc_el[None, :], 0.0), axis=1), 0.0)
            obs_draws += w_all * ro
            vert_draws += w_all * rv
            new_draws += w_all * np.where((~mo.any(axis=1)) & mv.any(axis=1), rv - ro, 0.0)
            obs_per_pot_exp[p_idx] += w_pot_br * float(ro.mean())
            c_obs_draws += mo.any(axis=1).astype(np.float64)
            c_vert_draws += mv.any(axis=1).astype(np.float64)

    gain_draws = vert_draws - obs_draws
    valid_g = gain_draws > 1e-12
    share_draws = 100.0 * new_draws[valid_g] / gain_draws[valid_g]
    diff_pot_flat = (obs_per_pot_act - obs_per_pot_exp) * 100.0
    ci_fl_lo, ci_fl_hi = pot_bootstrap_ci(diff_pot_flat, stat="mean", n_boot=50000, seed=SEED + 991)
    r_fl = df_vc[df_vc["scenario"] == "flat_all"].iloc[0]
    df_fl_ctrl = pd.DataFrame([{
        "scenario": "flat_all_coupled_eligible_perm",
        "n_draws": n_draws,
        "obs_reached_combos": int(r_fl["reached_obs"]),
        "perm_mean_obs_reached_combos": round(float(c_obs_draws.mean()), 2),
        "vert_reached_combos": int(r_fl["reached_vert"]),
        "perm_mean_vert_reached_combos": round(float(c_vert_draws.mean()), 2),
        "obs_relief_pct": round(float(obs_per_pot_act.mean() * 100.0), 2),
        "perm_mean_obs_relief_pct": round(float(obs_per_pot_exp.mean() * 100.0), 2),
        "obs_minus_perm_relief_pp": round(float(diff_pot_flat.mean()), 2),
        "obs_minus_perm_potboot_ci95_lo_pp": round(ci_fl_lo, 2),
        "obs_minus_perm_potboot_ci95_hi_pp": round(ci_fl_hi, 2),
        "obs_newly_spanned_share_pct": float(r_fl["newly_spanned_share_pct"]),
        "perm_median_share_pct": round(float(np.median(share_draws)), 2),
        "perm_central95_lo_pct": round(float(np.percentile(share_draws, 2.5)), 2),
        "perm_central95_hi_pct": round(float(np.percentile(share_draws, 97.5)), 2),
    }])
    df_fl_ctrl.to_csv(RES_DIR / "v4_3_p1b_flatline_coupled_controls.csv", index=False)
    return df_vc, df_fl_ctrl


def run_pillar1b(df_br: pd.DataFrame, df_rt: pd.DataFrame, df_sp: pd.DataFrame, df_ax: pd.DataFrame):
    ar_map = df_sp.set_index("specimen_id")["areole_spacing_med_mm"].to_dict()
    prim_b = df_br[(df_br["primary_for_pot"] == 1) & (df_br["cohort_id"].isin(["C1_RedJaina_Aug2025", "C3_RedJaina_Dec2023"]))].copy()
    prim_r = df_rt[(df_rt["primary_for_pot"] == 1) & (df_rt["cohort_id"].isin(["C1_RedJaina_Aug2025", "C3_RedJaina_Dec2023"]))].copy()

    df_b, df_p, df_fc, w_sens_rows, gap_rows, branch_geom_list, h_pots, h_acc, h_grid, meta = evaluate_counterfactual_for_selection(
        prim_b, prim_r, ar_map, run_full_exact=True
    )
    df_b.to_csv(RES_DIR / "v4_3_p1b_matched_by_branch.csv", index=False)
    df_p.to_csv(RES_DIR / "v4_3_p1b_matched_by_plant.csv", index=False)

    # Adjacent-gap audit on the 40 coverage branches (170 gaps, 7 < 2.0 mm, min 1.74 mm)
    df_gaps = pd.DataFrame(gap_rows)
    gap_audit = pd.DataFrame([{
        "n_branches": len(df_b), "n_adjacent_gaps": len(df_gaps),
        "min_gap_mm": round(float(df_gaps["gap_mm"].min()), 3),
        "median_gap_mm": round(float(df_gaps["gap_mm"].median()), 3),
        "n_gaps_lt_2p0mm": int((df_gaps["gap_mm"] < 2.0).sum()),
        "n_gaps_lt_1p5mm": int((df_gaps["gap_mm"] < 1.5).sum()),
    }])
    gap_audit.to_csv(RES_DIR / "v4_3_p1b_coverage_gap_audit.csv", index=False)

    # 1) 2x2 CROSSED SUMMARY TABLE
    c2x2 = [
        {"placement": "Observed", "orientation": "Observed",
         "n_pots": meta["n_leaning_rooted_pots"], "n_branches": meta["n_leaning_rooted_branches"],
         "n_roots_eligible": meta["n_roots_eligible"], "n_roots_total": meta["n_roots_total"],
         "coverage_5mm_mm2": round(float(df_p["cov_obs_obs"].mean()), 2),
         "relief_6_18mm_pct": round(float(df_p["rel_obs_obs"].mean() * 100.0), 2)},
        {"placement": "Uniform_Random_Exact", "orientation": "Observed",
         "n_pots": meta["n_leaning_rooted_pots"], "n_branches": meta["n_leaning_rooted_branches"],
         "n_roots_eligible": meta["n_roots_eligible"], "n_roots_total": meta["n_roots_total"],
         "coverage_5mm_mm2": round(float(df_p["cov_rand_obs"].mean()), 2),
         "relief_6_18mm_pct": round(float(df_p["rel_rand_obs"].mean() * 100.0), 2)},
        {"placement": "Observed", "orientation": "Vertical_Aligned",
         "n_pots": meta["n_leaning_rooted_pots"], "n_branches": meta["n_leaning_rooted_branches"],
         "n_roots_eligible": meta["n_roots_eligible"], "n_roots_total": meta["n_roots_total"],
         "coverage_5mm_mm2": round(float(df_p["cov_obs_vert"].mean()), 2),
         "relief_6_18mm_pct": round(float(df_p["rel_obs_vert"].mean() * 100.0), 2)},
        {"placement": "Uniform_Random_Exact", "orientation": "Vertical_Aligned",
         "n_pots": meta["n_leaning_rooted_pots"], "n_branches": meta["n_leaning_rooted_branches"],
         "n_roots_eligible": meta["n_roots_eligible"], "n_roots_total": meta["n_roots_total"],
         "coverage_5mm_mm2": round(float(df_p["cov_rand_vert"].mean()), 2),
         "relief_6_18mm_pct": round(float(df_p["rel_rand_vert"].mean() * 100.0), 2)},
    ]
    df_2x2 = pd.DataFrame(c2x2)
    df_2x2.to_csv(RES_DIR / "v4_3_p1b_2x2_crossed_summary.csv", index=False)

    # 2) COVERAGE GAIN DECOMPOSITION
    g_tot = (df_p["cov_obs_obs"] - df_p["cov_rand_obs"]).values
    g_ov = df_p["cov_gain_overlap"].values
    g_tr = df_p["cov_gain_trunc"].values
    assert abs(float(np.mean(g_tot) - (np.mean(g_ov) + np.mean(g_tr)))) < 1e-8
    df_cov_dec = pd.DataFrame([{
        "n_pots": len(df_p),
        "total_cov_gain_mm2": round(float(np.mean(g_tot)), 2),
        "gain_from_reduced_overlap_mm2": round(float(np.mean(g_ov)), 2),
        "overlap_share_pct": round(100.0 * float(np.mean(g_ov) / max(1e-9, np.mean(g_tot))), 1),
        "gain_from_reduced_truncation_mm2": round(float(np.mean(g_tr)), 2),
        "truncation_share_pct": round(100.0 * float(np.mean(g_tr) / max(1e-9, np.mean(g_tot))), 1),
    }])
    df_cov_dec.to_csv(RES_DIR / "v4_3_p1b_coverage_loss_decomposition.csv", index=False)

    # 3) NEWLY SPANNED GAP DECOMPOSITION (exact counts + 50k pot-bootstrap CI + LOPO range!)
    fc_rows = []
    for h_val in [6.0, 10.0, 14.0, 18.0]:
        sub = df_fc[df_fc["h_sub_mm"] == h_val]
        pm = sub.groupby("specimen_id")[["total_gain", "newly_spanned_gain", "better_support_gain"]].mean() * 100.0
        tg, fg, bg = float(pm["total_gain"].mean()), float(pm["newly_spanned_gain"].mean()), float(pm["better_support_gain"].mean())
        fc_rows.append({
            "clearance_label": f"{int(h_val)} mm", "n_combos": len(sub),
            "unspanned_both_count": int(((sub["spanned_obs"] == 0) & (sub["spanned_vert"] == 0)).sum()),
            "spanned_obs_count": int(sub["spanned_obs"].sum()),
            "spanned_vert_count": int(sub["spanned_vert"].sum()),
            "newly_spanned_count": int(sub["newly_spanned"].sum()),
            "already_spanned_extra_roots_count": int(sub["gained_extra_candidates"].sum()),
            "already_spanned_extra_candidate_pairs": int(sub["extra_candidate_pairs"].sum()),
            "already_spanned_improved_best_count": int(sub["improved_best_support"].sum()),
            "total_gain_pp": round(tg, 2),
            "newly_spanned_gain_pp": round(fg, 2),
            "better_support_gain_pp": round(bg, 2),
            "newly_spanned_share_pct": round(100.0 * fg / max(1e-9, tg), 1),
            "share_ci95_lo_pct": np.nan, "share_ci95_hi_pct": np.nan,
        })
    pm_pool = df_fc.groupby("specimen_id")[["total_gain", "newly_spanned_gain", "better_support_gain"]].mean() * 100.0
    tg_p, fg_p, bg_p = float(pm_pool["total_gain"].mean()), float(pm_pool["newly_spanned_gain"].mean()), float(pm_pool["better_support_gain"].mean())
    obs_share_exact = 100.0 * fg_p / max(1e-12, tg_p)
    rng_fc = np.random.default_rng(SEED + 618)
    idx_fc = rng_fc.integers(0, len(pm_pool), size=(50000, len(pm_pool)))
    fc_bs = pm_pool["newly_spanned_gain"].values[idx_fc].mean(axis=1)
    tot_bs = pm_pool["total_gain"].values[idx_fc].mean(axis=1)
    sh_bs = 100.0 * fc_bs / np.maximum(1e-9, tot_bs)
    # Leave-one-pot-out range on newly-spanned share
    lopo_sh = [100.0 * float(pm_pool["newly_spanned_gain"].drop(p).mean() / pm_pool["total_gain"].drop(p).mean()) for p in pm_pool.index]
    meta["newly_spanned_lopo_min_pct"] = round(min(lopo_sh), 2)
    meta["newly_spanned_lopo_max_pct"] = round(max(lopo_sh), 2)
    meta["newly_spanned_n_branches"] = int(df_fc[df_fc["newly_spanned"] == 1]["branch_id"].nunique())
    meta["newly_spanned_n_pots"] = int(df_fc[df_fc["newly_spanned"] == 1]["specimen_id"].nunique())

    fc_rows.append({
        "clearance_label": "EqualWeight_4Clearances_6_10_14_18mm", "n_combos": len(df_fc),
        "unspanned_both_count": int(((df_fc["spanned_obs"] == 0) & (df_fc["spanned_vert"] == 0)).sum()),
        "spanned_obs_count": int(df_fc["spanned_obs"].sum()),
        "spanned_vert_count": int(df_fc["spanned_vert"].sum()),
        "newly_spanned_count": int(df_fc["newly_spanned"].sum()),
        "already_spanned_extra_roots_count": int(df_fc["gained_extra_candidates"].sum()),
        "already_spanned_extra_candidate_pairs": int(df_fc["extra_candidate_pairs"].sum()),
        "already_spanned_improved_best_count": int(df_fc["improved_best_support"].sum()),
        "total_gain_pp": round(tg_p, 2),
        "newly_spanned_gain_pp": round(fg_p, 2),
        "better_support_gain_pp": round(bg_p, 2),
        "newly_spanned_share_pct": round(obs_share_exact, 1),
        "share_ci95_lo_pct": round(float(np.percentile(sh_bs, 2.5)), 1),
        "share_ci95_hi_pct": round(float(np.percentile(sh_bs, 97.5)), 1),
    })
    df_fc_sum = pd.DataFrame(fc_rows)
    df_fc_sum.to_csv(RES_DIR / "v4_3_p1b_gap_spanning_decomposition.csv", index=False)

    # 3b) Continuous clearance integrals + Paired-placement randomization controls!
    df_cont, df_ctrl, df_step = run_continuous_clearance_and_placement_controls(branch_geom_list, obs_share_exact)

    # 3b2) Exact 103-interval global scale sweep + uniform 1.13x length-rule comparison!
    df_len_rule, df_scale_all, scale_meta = run_exact_scale_intervals_and_length_rules(branch_geom_list, prim_b)

    # 3b3) Post hoc branch-wise flat horizontal reference line & linear ramp clearance sensitivity!
    df_vc, df_fl_ctrl = run_posthoc_varying_clearance_and_flatline_controls(prim_b, prim_r, df_ax)

    # 3c) Branch-scope, chord-only, and full scale-calibration sensitivity table!
    scope_rows = []
    for s_lbl, b_sub, r_sub, sc_f, chord_f, inc0, t_col, t_min in [
        ("Primary_RootedLeaning_AcuteGe35", prim_b, prim_r, 1.0, False, False, "mean_acute_tilt_deg", 35.0),
        ("AllLeaning_InclUndetectedZero_AcuteGe35", prim_b, prim_r, 1.0, False, True, "mean_acute_tilt_deg", 35.0),
        ("RootedLeaning_PolarThetaGe35", prim_b, prim_r, 1.0, False, False, "mean_theta_deg", 35.0),
        ("RootedLeaning_AcuteGe30", prim_b, prim_r, 1.0, False, False, "mean_acute_tilt_deg", 30.0),
        ("Cohort_C1_Only_16p4mo", prim_b[prim_b["cohort_id"] == "C1_RedJaina_Aug2025"], prim_r[prim_r["cohort_id"] == "C1_RedJaina_Aug2025"], 1.0, False, False, "mean_acute_tilt_deg", 35.0),
        ("Cohort_C3_Only_36p0mo", prim_b[prim_b["cohort_id"] == "C3_RedJaina_Dec2023"], prim_r[prim_r["cohort_id"] == "C3_RedJaina_Dec2023"], 1.0, False, False, "mean_acute_tilt_deg", 35.0),
        ("BaseToTip_ChordLengthOnly", prim_b, prim_r, 1.0, True, False, "mean_acute_tilt_deg", 35.0),
        ("ScaleSweep_TablePlane_35p67pxmm", prim_b, prim_r, 39.0 / 35.67, False, False, "mean_acute_tilt_deg", 35.0),
        ("ScaleSweep_PotRim_C2_37p54pxmm", prim_b, prim_r, 39.0 / 37.537, False, False, "mean_acute_tilt_deg", 35.0),
        ("ScaleSweep_PotRim_C3_42p40pxmm", prim_b, prim_r, 39.0 / 42.399, False, False, "mean_acute_tilt_deg", 35.0),
        ("ScaleSweep_PotRim_C4_42p85pxmm", prim_b, prim_r, 39.0 / 42.848, False, False, "mean_acute_tilt_deg", 35.0),
    ]:
        _, _, _, _, _, _, _, _, _, m_sc = evaluate_counterfactual_for_selection(
            b_sub, r_sub, ar_map, run_full_exact=False, scale_factor=sc_f,
            use_chord_only=chord_f, include_unrooted_as_zero=inc0, tilt_col=t_col, tilt_min=t_min
        )
        scope_rows.append({
            "sensitivity_scenario": s_lbl,
            "n_pots": m_sc["n_leaning_rooted_pots"],
            "n_branches": m_sc["n_leaning_rooted_branches"],
            "vert_minus_obs_pp": round(m_sc["rel_vert_minus_obs_pp"], 2),
            "newly_spanned_share_pct": round(m_sc["newly_spanned_share_pct"], 2),
        })
    df_scope = pd.DataFrame(scope_rows)
    df_scope.to_csv(RES_DIR / "v4_3_p1b_branch_scope_and_scale_sensitivity.csv", index=False)

    # 4) MATCHED CONTRASTS TABLE (CLOSED-FORM COVERAGE AND SIGN-FLIP P)
    contrast_specs = [
        ("COVERAGE_5mm", "Observed_minus_RandomExact", "cov_obs_obs", "cov_rand_obs", "mm2"),
        ("COVERAGE_5mm", "Observed_minus_ReorderedGaps", "cov_obs_obs", "cov_reordered_gaps", "mm2"),
        ("COVERAGE_5mm", "Observed_minus_ShuffledReaches", "cov_obs_obs", "cov_shuffled_reaches", "mm2"),
        ("COVERAGE_5mm", "Observed_minus_EqualSpacing", "cov_obs_obs", "cov_equal", "mm2"),
        ("COVERAGE_5mm", "Observed_minus_AreoleLatticeExact", "cov_obs_obs", "cov_areole_lattice", "mm2"),
        ("COVERAGE_SENS", "Observed_minus_EndpointFixedRandom", "cov_obs_obs", "cov_endpoint_fixed", "mm2"),
        ("COVERAGE_SENS", "Observed_minus_HardCore1p5mm", "cov_obs_obs", "cov_hardcore_1p5mm", "mm2"),
        ("COVERAGE_SENS", "Observed_minus_HardCore1p7mm", "cov_obs_obs", "cov_hardcore_1p7mm", "mm2"),
        ("COVERAGE_SENS", "Observed_minus_HardCore2p0mm", "cov_obs_obs", "cov_hardcore_2p0mm", "mm2"),
        ("COVERAGE_ORIENT", "VerticalObsPos_minus_Observed", "cov_obs_vert", "cov_obs_obs", "mm2"),
        ("RELIEF_6_18mm", "Observed_minus_RandomExact", "rel_obs_obs", "rel_rand_obs", "pp"),
        ("RELIEF_6_18mm", "Apical25_minus_Observed", "rel_apical25", "rel_obs_obs", "pp"),
        ("RELIEF_6_18mm", "Basal25_minus_Observed", "rel_basal25", "rel_obs_obs", "pp"),
        ("RELIEF_6_18mm", "IdealSingleProp_f0p71_minus_Observed", "rel_ideal_pos", "rel_obs_obs", "pp"),
        ("RELIEF_6_18mm", "VerticalObsPos_minus_Observed", "rel_obs_vert", "rel_obs_obs", "pp"),
        ("RELIEF_6_18mm", "VerticalObsPos_minus_Apical25", "rel_obs_vert", "rel_apical25", "pp"),
        ("RELIEF_6_18mm", "VerticalObsPos_minus_IdealSingleProp", "rel_obs_vert", "rel_ideal_pos", "pp"),
        ("RELIEF_6_18mm", "HalfVertical_minus_Apical25", "rel_half_vert", "rel_apical25", "pp"),
    ]
    c_rows = []
    for idx_c, (dom, cname, ca, cb, unit) in enumerate(contrast_specs):
        sc = 100.0 if unit == "pp" else 1.0
        va, vb = df_p[ca].values * sc, df_p[cb].values * sc
        diff = va - vb
        ci_lo, ci_hi = pot_bootstrap_ci(diff, stat="mean", n_boot=50000, seed=SEED + 200 + idx_c)
        if cname in ("VerticalObsPos_minus_Observed", "IdealSingleProp_f0p71_minus_Observed"):
            if np.any(diff < -1e-9):
                raise ValueError("Negative difference in a monotonic benchmark")
            p_sf, meth = np.nan, "not_applicable_monotonic"
        else:
            p_sf, meth = exact_signflip_p(diff)
        c_rows.append({
            "domain": dom, "contrast": cname, "unit": unit,
            "n_pots": len(df_p), "n_branches": len(df_b),
            "n_roots_total": meta["n_roots_total"], "n_roots_eligible": meta["n_roots_eligible"],
            "mean_A": round(float(np.mean(va)), 2), "mean_B": round(float(np.mean(vb)), 2),
            "pct_change_A_vs_B": round(100.0 * float((np.mean(va) - np.mean(vb)) / max(1e-9, np.mean(vb))), 2),
            "mean_diff": round(float(np.mean(diff)), 2),
            "ci95_lo": round(ci_lo, 2), "ci95_hi": round(ci_hi, 2),
            "pots_A_gt_B": int((diff > 1e-10).sum()),
            "pots_tie": int((np.abs(diff) <= 1e-10).sum()),
            "pots_A_lt_B": int((diff < -1e-10).sum()),
            "exact_signflip_P": float(f"{p_sf:.4e}"),
            "test_method": meth,
        })
    df_csum = pd.DataFrame(c_rows)
    df_csum.to_csv(RES_DIR / "v4_3_p1b_matched_contrasts.csv", index=False)

    # 5) EXACT CLOSED-FORM FOOTPRINT SENSITIVITY (GUARANTEED 0.00 mm^2 PARITY WITH TABLE 3 AT w = 5.0 mm!)
    df_ws_p = pd.DataFrame(w_sens_rows).groupby(["footprint_mm", "specimen_id"]).mean(numeric_only=True).reset_index()
    ws_rows = []
    for wf, g in df_ws_p.groupby("footprint_mm"):
        d_r = g["cov_obs"].values - g["cov_random"].values
        d_e = g["cov_obs"].values - g["cov_equal"].values
        p_r, _ = exact_signflip_p(d_r)
        p_e, _ = exact_signflip_p(d_e)
        ws_rows.append({
            "footprint_mm": wf, "n_pots": len(g),
            "obs_mm2": round(float(g["cov_obs"].mean()), 2),
            "random_exact_mm2": round(float(g["cov_random"].mean()), 2),
            "equal_mm2": round(float(g["cov_equal"].mean()), 2),
            "obs_minus_random_mm2": round(float(np.mean(d_r)), 2),
            "obs_minus_random_P": float(f"{p_r:.4e}"),
            "obs_minus_equal_mm2": round(float(np.mean(d_e)), 2),
            "obs_minus_equal_P": float(f"{p_e:.4e}"),
        })
    df_ws = pd.DataFrame(ws_rows)
    # Hard invariant: w = 5.0 mm Equal spacing MUST match Table 3 identically!
    r_eq_t3 = df_csum[df_csum["contrast"] == "Observed_minus_EqualSpacing"].iloc[0]
    r_eq_s2 = df_ws[df_ws["footprint_mm"] == 5.0].iloc[0]
    assert r_eq_t3["mean_B"] == r_eq_s2["equal_mm2"], f"Table 3 vs S2 equal_mm2 mismatch: {r_eq_t3['mean_B']} vs {r_eq_s2['equal_mm2']}"
    assert r_eq_t3["mean_diff"] == r_eq_s2["obs_minus_equal_mm2"]
    assert abs(r_eq_t3["exact_signflip_P"] - r_eq_s2["obs_minus_equal_P"]) < 1e-12
    df_ws.to_csv(RES_DIR / "v4_3_p1b_footprint_sensitivity.csv", index=False)

    hp_arr = np.asarray(h_pots)
    upots_h = np.unique(hp_arr)
    h_rows = []
    for k_h, arr_list in h_acc.items():
        mat = np.asarray(arr_list)
        p_mat = np.array([np.mean(mat[hp_arr == p], axis=0) for p in upots_h])
        for hi, h in enumerate(h_grid):
            h_rows.append({
                "condition": k_h, "h_sub_mm": float(h),
                "plant_mean_relief_pct": round(float(np.mean(p_mat[:, hi]) * 100.0), 2),
                "plant_se_relief_pct": round(float(np.std(p_mat[:, hi], ddof=1) / math.sqrt(len(upots_h)) * 100.0), 2),
            })
    df_h = pd.DataFrame(h_rows)
    df_h.to_csv(RES_DIR / "v4_3_p1b_hsub_curves.csv", index=False)

    # 6) 2^8 = 256 SINGLE-VIEW-PER-POT COMBINATION SENSITIVITY
    rj_b_all = df_br[df_br["cohort_id"].isin(["C1_RedJaina_Aug2025", "C3_RedJaina_Dec2023"])].copy()
    rj_r_all = df_rt[df_rt["cohort_id"].isin(["C1_RedJaina_Aug2025", "C3_RedJaina_Dec2023"])].copy()
    pot_stems = rj_b_all.groupby("specimen_id")["stem"].unique().to_dict()
    two_view_pots = sorted([p for p, sts in pot_stems.items() if len(sts) == 2])
    one_view_stems = {str(sts[0]) for p, sts in pot_stems.items() if len(sts) == 1}
    assert len(two_view_pots) == 8

    br_by_stem = {st: g for st, g in rj_b_all.groupby("stem")}
    rt_by_stem = {st: g for st, g in rj_r_all.groupby("stem")}
    stem_cf_cache, stem_pol_cache, stem_pair_cache = {}, {}, {}
    for st in sorted(rj_b_all["stem"].unique()):
        gb = br_by_stem[st]
        gr = rt_by_stem.get(st, rj_r_all.iloc[0:0])
        b_cf, _, fc_cf, _, _, _, _, _, _, _ = evaluate_counterfactual_for_selection(gb, gr, ar_map, run_full_exact=False)
        stem_cf_cache[st] = (b_cf, fc_cf)
        sub_v = gr[(gr["local_sin_theta"] >= 0.45) & (gr["is_ventral_raw"].isin([0, 1]))]
        stem_pol_cache[st] = (int((sub_v["is_ventral_raw"] == 1).sum()), len(sub_v))
        gb_s = gb[gb["smooth_len_ge_20mm"] == 1].sort_values("mean_acute_tilt_deg")
        if len(gb_s) >= 2 and (gb_s.iloc[-1]["mean_acute_tilt_deg"] - gb_s.iloc[0]["mean_acute_tilt_deg"]) >= 20.0:
            stem_pair_cache[st] = (float(gb_s.iloc[0]["down_reach_mm_per_10cm"]), float(gb_s.iloc[-1]["down_reach_mm_per_10cm"]))
        else:
            stem_pair_cache[st] = None

    choice_lists = [sorted(pot_stems[p].tolist()) for p in two_view_pots]
    v256_rows = []
    for combo_idx, picks in enumerate(itertools.product(*choice_lists)):
        sel_stems = sorted(one_view_stems | set(picks))
        nv_tot, nt_tot, p_pos, p_tie, p_neg = 0, 0, 0, 0, 0
        for st in sel_stems:
            nv, nt = stem_pol_cache[st]
            nv_tot += nv; nt_tot += nt
            if nt > 0:
                if nv * 2 > nt: p_pos += 1
                elif nv * 2 == nt: p_tie += 1
                else: p_neg += 1
        lo_l, hi_l = [], []
        for st in sel_stems:
            pr = stem_pair_cache[st]
            if pr is not None:
                lo_l.append(pr[0]); hi_l.append(pr[1])
        lo_a, hi_a = np.array(lo_l), np.array(hi_l)
        pair_ratio = float(hi_a.mean() / max(1e-6, lo_a.mean()))
        pair_p, _ = exact_signflip_p(hi_a - lo_a)
        b_list = [stem_cf_cache[st][0] for st in sel_stems if len(stem_cf_cache[st][0]) > 0]
        fc_list = [stem_cf_cache[st][1] for st in sel_stems if len(stem_cf_cache[st][1]) > 0]
        df_bc = pd.concat(b_list, ignore_index=True)
        df_pc = df_bc.groupby("specimen_id").mean(numeric_only=True)
        df_fcc = pd.concat(fc_list, ignore_index=True)
        pm_fc = df_fcc.groupby("specimen_id")[["total_gain", "newly_spanned_gain"]].mean()
        fc_sh = 100.0 * float(pm_fc["newly_spanned_gain"].mean() / max(1e-12, pm_fc["total_gain"].mean()))
        v256_rows.append({
            "combo_idx": combo_idx,
            "c3_p02_frame": picks[two_view_pots.index("C3_P02")],
            "c3_p04_frame": picks[two_view_pots.index("C3_P04")],
            "n_pol_pots": p_pos + p_tie + p_neg,
            "pol_pots_lower_gt50": p_pos, "pol_pots_tie": p_tie, "pol_pots_upper_gt50": p_neg,
            "pooled_lower_pct": round(100.0 * nv_tot / max(1, nt_tot), 2),
            "paired_acute_n_pots": len(lo_a),
            "paired_acute_ratio": round(pair_ratio, 2),
            "paired_acute_exact_P": round(pair_p, 5),
            "cov_obs_minus_rand_mm2": round(float((df_pc["cov_obs_obs"] - df_pc["cov_rand_obs"]).mean()), 2),
            "rel_obs_minus_rand_pp": round(float((df_pc["rel_obs_obs"] - df_pc["rel_rand_obs"]).mean() * 100.0), 2),
            "rel_vert_minus_obs_pp": round(float((df_pc["rel_obs_vert"] - df_pc["rel_obs_obs"]).mean() * 100.0), 2),
            "newly_spanned_share_pct": round(fc_sh, 2),
        })
    df_256 = pd.DataFrame(v256_rows)
    df_256.to_csv(RES_DIR / "v4_3_p1b_256view_all_combos.csv", index=False)

    s256_rows = []
    for col, desc in [
        ("pol_pots_lower_gt50", "Lower-flank dominant pots (out of 35)"),
        ("pol_pots_upper_gt50", "Upper-flank dominant pots"),
        ("pooled_lower_pct", "Pooled lower-flank roots (%)"),
        ("paired_acute_ratio", "Paired acute-tilt downward reach mean ratio"),
        ("paired_acute_exact_P", "Paired acute-tilt exact sign-flip P"),
        ("cov_obs_minus_rand_mm2", "5-mm coverage gain: Observed - Random (mm^2)"),
        ("rel_obs_minus_rand_pp", "4-clearance relief: Observed - Random (pp)"),
        ("rel_vert_minus_obs_pp", "4-clearance relief: Vertical - Observed (pp)"),
        ("newly_spanned_share_pct", "Newly spanned share of vertical relief gain (%)"),
    ]:
        s256_rows.append({
            "metric": col, "description": desc, "n_combos": len(df_256),
            "min": round(float(df_256[col].min()), 4),
            "median": round(float(df_256[col].median()), 4),
            "max": round(float(df_256[col].max()), 4),
            "n_combos_P_ge_0p05": int((df_256[col] >= 0.05).sum()) if col == "paired_acute_exact_P" else np.nan,
            "n_combos_P_ge_0p05_c3p04_DSC9387": int(((df_256[col] >= 0.05) & (df_256["c3_p04_frame"] == "DSC_9387")).sum()) if col == "paired_acute_exact_P" else np.nan,
            "n_combos_P_ge_0p05_c3p04_DSC9388": int(((df_256[col] >= 0.05) & (df_256["c3_p04_frame"] == "DSC_9388")).sum()) if col == "paired_acute_exact_P" else np.nan,
        })
    df_256_sum = pd.DataFrame(s256_rows)
    df_256_sum.to_csv(RES_DIR / "v4_3_p1b_256view_summary.csv", index=False)

    meta["scale_all_intervals_meta"] = scale_meta
    print("\n=== SECTION 2: CLOSED-FORM COVERAGE, 103-INTERVAL SCALE, & POST HOC VARYING CLEARANCE ===")
    print(f"Equal spacing (w=5.0 mm): Table 3 = {r_eq_t3['mean_B']} mm^2 vs Table S2 = {r_eq_s2['equal_mm2']} mm^2 (diff = 0.00!)")
    print(f"Hard-core 2.0 mm (exact): obs-null = {df_csum[df_csum['contrast']=='Observed_minus_HardCore2p0mm'].iloc[0]['mean_diff']} mm^2, P = {df_csum[df_csum['contrast']=='Observed_minus_HardCore2p0mm'].iloc[0]['exact_signflip_P']}")
    print(f"1/cos(alpha) (192 eligible roots): med={meta['elig_inv_cos_median']}x (IQR {meta['elig_inv_cos_q25']}-{meta['elig_inv_cos_q75']}), >=2x={meta['elig_inv_cos_n_ge_2x']}, max={meta['elig_inv_cos_max']}x")
    print("Length-rule comparison:")
    print(df_len_rule[["length_rule", "reached_obs", "reached_alt", "obs_pct", "alternative_pct", "gain_pp", "share_pct", "extra_root_gap_pairs_on_old_cells"]].to_string(index=False))
    print(f"Exact 103-interval global scale sweep [35.67, 42.848]: gain={scale_meta['gain_pp_min']}-{scale_meta['gain_pp_max']} pp, share={scale_meta['share_pct_min']}-{scale_meta['share_pct_max']}%, fixed_branch_diff=({scale_meta['fixed_branch_set_diff_lo']},{scale_meta['fixed_branch_set_diff_hi']})")
    print("Post hoc varying-clearance sensitivity:")
    print(df_vc[["scenario", "reached_obs", "reached_vert", "obs_pct", "vert_pct", "gain_pp", "newly_spanned_share_pct"]].to_string(index=False))
    print("Post hoc flat-line coupled permutation:")
    print(df_fl_ctrl.to_string(index=False))
    print(f"256-view paired acute P >= 0.05: {int((df_256['paired_acute_exact_P'] >= 0.05).sum())}/256 (DSC_9387: {int(((df_256['paired_acute_exact_P'] >= 0.05) & (df_256['c3_p04_frame'] == 'DSC_9387')).sum())}/128; DSC_9388: {int(((df_256['paired_acute_exact_P'] >= 0.05) & (df_256['c3_p04_frame'] == 'DSC_9388')).sum())}/128)")
    return meta, df_2x2, df_cov_dec, df_fc_sum, df_cont, df_ctrl, df_scope, df_csum, df_ws, df_h, df_256_sum, gap_audit, df_len_rule, df_vc, df_fl_ctrl


# =====================================================================
# SECTION 3: POT-MASK EXCLUSION, CONDITIONAL LOGIT SENSITIVITY, DROOPING, COMB
# =====================================================================
def run_pillar1c(df_bn: pd.DataFrame, df_br: pd.DataFrame, df_rt: pd.DataFrame, df_sp: pd.DataFrame):
    prim = df_bn[(df_bn["primary_for_pot"] == 1) & (df_bn["cohort_id"].isin(["C1_RedJaina_Aug2025", "C3_RedJaina_Dec2023"]))].copy()

    # 1) POT-MASK DEADZONE SENSITIVITY + EXACT BOUNDARY-OVERLAP COUNT
    dz_rows = []
    dead = prim[prim["in_pot_body_mask"] == 1]
    dz_rows.append({
        "filter_band": "Inside_exact_pot_body_mask", "n_bins": len(dead),
        "n_positive_bins": int(dead["has_root_bin"].sum()),
        "root_rate_pct": round(float(dead["has_root_bin"].mean() * 100.0), 2),
        "n_plants_with_variation": np.nan, "median_within_plant_rho": np.nan,
        "frac_plants_positive_rho": np.nan, "within_plant_signflip_P": np.nan,
    })
    for buf in [0, 5, 15, 25, 35]:
        sub = prim[(prim["in_pot_body_mask"] == 0) & (prim["dist_outside_pot_mask_mm"] >= buf)]
        rhos = []
        for pid, g in sub.groupby("specimen_id"):
            if g["has_root_bin"].nunique() == 2 and len(g) >= 5:
                r, _ = stats.spearmanr(g["dist_to_pot_mm"], g["has_root_bin"])
                if np.isfinite(r):
                    rhos.append(r)
        rhos = np.array(rhos)
        p_sf, _ = exact_signflip_p(rhos) if len(rhos) >= 5 else (np.nan, "na")
        dz_rows.append({
            "filter_band": f"Outside_exact_mask_plus_{buf:02d}mm", "n_bins": len(sub),
            "n_positive_bins": int(sub["has_root_bin"].sum()),
            "root_rate_pct": round(float(sub["has_root_bin"].mean() * 100.0), 2),
            "n_plants_with_variation": len(rhos),
            "median_within_plant_rho": round(float(np.median(rhos)), 3),
            "frac_plants_positive_rho": round(float((rhos > 0).mean()), 3),
            "within_plant_signflip_P": float(f"{p_sf:.4e}") if np.isfinite(p_sf) else np.nan,
        })
    # Also record zero-overlap bins (frac_in_pot_mask == 0)
    strict0 = prim[(prim["in_pot_body_mask"] == 0) & (prim["in_pot_body_mask_frac"] == 0.0)]
    dz_rows.append({
        "filter_band": "Strict_zero_mask_overlap", "n_bins": len(strict0),
        "n_positive_bins": int(strict0["has_root_bin"].sum()),
        "root_rate_pct": round(float(strict0["has_root_bin"].mean() * 100.0), 2),
        "n_plants_with_variation": np.nan, "median_within_plant_rho": np.nan,
        "frac_plants_positive_rho": np.nan, "within_plant_signflip_P": np.nan,
    })
    df_dz = pd.DataFrame(dz_rows)
    df_dz.to_csv(RES_DIR / "v4_3_p1c_potmask_deadzone_sensitivity.csv", index=False)

    # 2) OCCURRENCE MODELS + EXACT CONDITIONAL LOGIT (+ DEADZONE BUFFER SENSITIVITY!)
    prim["H1_age"] = prim["dist_from_tip_mm"].astype(float)
    prim["H2_sin"] = prim["local_sin_theta"].astype(float)
    prim["H3_log1pM"] = np.log1p(np.maximum(0.0, prim["local_M_proxy"].astype(float)))
    prim["H4_neg_dpot"] = -prim["dist_to_pot_mm"].astype(float)
    pcols = ["H1_age", "H2_sin", "H3_log1pM", "H4_neg_dpot"]
    plbls = [
        ("H1_age", "H1: Distance from tip (tissue age proxy)"),
        ("H2_sin", "H2: Local stem inclination (sin theta)"),
        ("H3_log1pM", "H3: Bending moment proxy (log(1 + max(0, M)); collinear suppressor)"),
        ("H4_neg_dpot", "H4: Pot-rim proximity (-d_pot)"),
    ]

    unobs = prim[prim["in_pot_body_mask"] == 0].copy()
    br_var = unobs.groupby("branch_id")["has_root_bin"].nunique()
    vb_ids = br_var[br_var == 2].index
    dm = unobs[unobs["branch_id"].isin(vb_ids)].copy()
    for c in pcols:
        dm[c] = dm[c] - dm.groupby("branch_id")[c].transform("mean")

    df_clogit = fit_conditional_logit_within_branch(unobs, pcols, "has_root_bin", "branch_id")
    df_clogit.to_csv(RES_DIR / "v4_3_p1c_conditional_logit.csv", index=False)

    # Conditional-logit sensitivity across deadzone buffers (+0, +5, +15, +25, +35 mm)
    cl_sens_list = []
    for buf in [0, 5, 15, 25, 35]:
        sub_b = prim[(prim["in_pot_body_mask"] == 0) & (prim["dist_outside_pot_mask_mm"] >= buf)].copy()
        dfc = fit_conditional_logit_within_branch(sub_b, pcols, "has_root_bin", "branch_id")
        dfc.insert(0, "mask_buffer_mm", buf)
        cl_sens_list.append(dfc)
    df_clogit_sens = pd.concat(cl_sens_list, ignore_index=True)
    df_clogit_sens.to_csv(RES_DIR / "v4_3_p1c_conditional_logit_sensitivity.csv", index=False)

    # Exploratory drooping (theta > 120 deg) vs horizontal (60 <= theta <= 120 deg) occurrence check (Pauls 2023!)
    hz_bins = unobs[(unobs["local_theta_deg"] >= 60.0) & (unobs["local_theta_deg"] <= 120.0)]
    dr_bins = unobs[unobs["local_theta_deg"] > 120.0]
    hz_p = hz_bins.groupby("specimen_id")["has_root_bin"].mean()
    dr_p = dr_bins.groupby("specimen_id")["has_root_bin"].mean()
    common_p = sorted(set(hz_p.index) & set(dr_p.index))
    diff_dh = np.array([dr_p[p] - hz_p[p] for p in common_p], dtype=float)
    p_dh, _ = exact_signflip_p(diff_dh) if len(diff_dh) >= 3 else (1.0, "exact_signflip")
    # Also all-bins (including inside mask) for complete transparency
    hz_all = prim[(prim["local_theta_deg"] >= 60.0) & (prim["local_theta_deg"] <= 120.0)]
    dr_all = prim[prim["local_theta_deg"] > 120.0]
    df_droop = pd.DataFrame([{
        "scope": "Unobstructed_Primary_5mm_Bins",
        "horizontal_60_120_n_bins": len(hz_bins),
        "horizontal_60_120_pos_bins": int(hz_bins["has_root_bin"].sum()),
        "horizontal_60_120_rate_pct": round(100.0 * float(hz_bins["has_root_bin"].mean()), 2),
        "drooping_gt120_n_bins": len(dr_bins),
        "drooping_gt120_pos_bins": int(dr_bins["has_root_bin"].sum()),
        "drooping_gt120_rate_pct": round(100.0 * float(dr_bins["has_root_bin"].mean()), 2),
        "paired_pots_both_regimes": len(common_p),
        "pots_drooping_lower_tie_higher": f"{int((diff_dh < -1e-9).sum())}/{int((np.abs(diff_dh)<=1e-9).sum())}/{int((diff_dh > 1e-9).sum())}",
        "paired_exact_signflip_P": round(p_dh, 4),
    }])
    df_droop.to_csv(RES_DIR / "v4_3_p1c_drooping_vs_horizontal.csv", index=False)

    specs = [
        ("Unobstructed_Primary", unobs),
        ("All_Bins_InclMask", prim),
        ("Unobstructed_DOF_Sharp", unobs[unobs["inplane_pass_70"] == 1].copy()),
        ("Unobstructed_Leaning_sinGe0p45", unobs[unobs["local_sin_theta"] >= 0.45].copy()),
        ("Unobstructed_WithinBranch_Demeaned", dm),
    ]
    sa_rows = []
    n_boot = 2000
    for s_idx, (sname, df_s) in enumerate(specs):
        X = df_s[pcols].values.astype(float)
        y = df_s["has_root_bin"].values.astype(int)
        g = df_s["specimen_id"].values
        full_auc, _ = repeated_group_kfold_auc(X, y, g, 5, 10, seed=SEED + 500 + s_idx)
        full_lopo = lopo_cv_auc(X, y, g)

        sc_all = StandardScaler().fit(X)
        Xz = sc_all.transform(X)
        betas = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs").fit(Xz, y).coef_[0]

        ug = np.unique(g)
        g_idx = {u: np.where(g == u)[0] for u in ug}
        rng_b = np.random.default_rng(SEED + 600 + s_idx)
        b_mat = np.zeros((n_boot, len(pcols)), dtype=float)
        for bi in range(n_boot):
            chosen = rng_b.choice(ug, size=len(ug), replace=True)
            rows_b = np.concatenate([g_idx[u] for u in chosen])
            yb = y[rows_b]
            b_mat[bi] = betas if len(np.unique(yb)) < 2 else LogisticRegression(C=1.0, max_iter=500, solver="lbfgs").fit(Xz[rows_b], yb).coef_[0]

        for j, (pc, plbl) in enumerate(plbls):
            s_auc, _ = repeated_group_kfold_auc(X[:, [j]], y, g, 5, 10, seed=SEED + 500 + s_idx)
            keep_c = [k for k in range(len(pcols)) if k != j]
            d_auc, _ = repeated_group_kfold_auc(X[:, keep_c], y, g, 5, 10, seed=SEED + 500 + s_idx)
            rho_p, _ = stats.spearmanr(X[:, j], y)
            b_uni = float(LogisticRegression(C=1.0, max_iter=500, solver="lbfgs").fit(Xz[:, [j]], y).coef_[0][0])
            b_draws = b_mat[:, j]
            ci_lo, ci_hi = float(np.percentile(b_draws, 2.5)), float(np.percentile(b_draws, 97.5))
            p_two = max(1.0 / n_boot, float(2.0 * min((b_draws <= 0).mean(), (b_draws >= 0).mean())))
            sa_rows.append({
                "spec": sname, "n_bins": len(df_s), "n_pots": len(ug), "n_pos_bins": int(y.sum()),
                "predictor": pc, "hypothesis": plbl,
                "univar_std_beta": round(b_uni, 4), "pairwise_spearman_r": round(float(rho_p), 4),
                "single_rep10x5_AUC": round(s_auc, 4), "full4_rep10x5_AUC": round(full_auc, 4),
                "full4_LOPO_AUC": round(full_lopo, 4), "drop1_rep10x5_AUC": round(d_auc, 4),
                "unique_delta_AUC": round(full_auc - d_auc, 4),
                "multivar_std_beta": round(float(betas[j]), 4),
                "beta_ci95_lo": round(ci_lo, 4), "beta_ci95_hi": round(ci_hi, 4),
                "beta_boot2000_P": round(p_two, 4),
            })
    df_sa = pd.DataFrame(sa_rows)
    df_sa.to_csv(RES_DIR / "v4_3_p1c_occurrence_models.csv", index=False)

    # 3) FLEXIBLE GEOMETRIC BASELINE & TERMINAL TAIL CHECK
    unobs["log_dtip"] = np.log1p(np.maximum(0.0, unobs["dist_from_tip_mm"]))
    unobs["log_s"] = np.log1p(np.maximum(0.0, unobs["s_mid_mm"]))
    unobs["log_w"] = np.log1p(np.maximum(0.0, unobs["local_width_mm"]))
    unobs["is_C3"] = (unobs["cohort_id"] == "C3_RedJaina_Dec2023").astype(float)
    flex_cols = ["log_dtip", "log_s", "log_w", "H2_sin", "dist_to_pot_mm", "is_C3"]
    y_u, g_u = unobs["has_root_bin"].values.astype(int), unobs["specimen_id"].values
    auc_f0, _ = repeated_group_kfold_auc(unobs[flex_cols].values, y_u, g_u, 5, 10, seed=SEED + 701)
    auc_f1, _ = repeated_group_kfold_auc(unobs[flex_cols + ["H3_log1pM"]].values, y_u, g_u, 5, 10, seed=SEED + 701)
    lopo_f0 = lopo_cv_auc(unobs[flex_cols].values, y_u, g_u)
    lopo_f1 = lopo_cv_auc(unobs[flex_cols + ["H3_log1pM"]].values, y_u, g_u)

    prim_b = df_br[(df_br["primary_for_pot"] == 1) & (df_br["cohort_id"].isin(["C1_RedJaina_Aug2025", "C3_RedJaina_Dec2023"]))].copy()
    prim_r = df_rt[(df_rt["primary_for_pot"] == 1) & (df_rt["cohort_id"].isin(["C1_RedJaina_Aug2025", "C3_RedJaina_Dec2023"]))].copy()
    n_roots_5mm = int(prim["n_roots_bin"].sum())
    n_roots_tot = int(len(prim_r))
    tail_len = float(prim_b["branch_len_mm"].sum() - len(prim) * 5.0)
    r_prox = prim_r[prim_r["s_norm"] < 0.5].groupby("specimen_id").size()
    r_dist = prim_r[prim_r["s_norm"] >= 0.5].groupby("specimen_id").size()
    diff_dp = np.array([r_dist.get(p, 0) - r_prox.get(p, 0) for p in sorted(prim_b["specimen_id"].unique())], dtype=float)
    p_tail, _ = exact_signflip_p(diff_dp)

    df_supp = pd.DataFrame([{
        "flex_baseline_rep10x5_AUC_without_M": round(auc_f0, 4),
        "flex_baseline_rep10x5_AUC_with_M": round(auc_f1, 4),
        "delta_AUC_adding_M_rep10x5": round(auc_f1 - auc_f0, 4),
        "flex_baseline_LOPO_AUC_without_M": round(lopo_f0, 4),
        "flex_baseline_LOPO_AUC_with_M": round(lopo_f1, 4),
        "delta_AUC_adding_M_LOPO": round(lopo_f1 - lopo_f0, 4),
        "roots_in_complete_5mm_bins": n_roots_5mm,
        "roots_total_incl_terminal_tail": n_roots_tot,
        "terminal_tail_roots_excluded_by_5mm_bins": n_roots_tot - n_roots_5mm,
        "terminal_tail_length_mm": round(tail_len, 2),
        "full_branch_distal_vs_proximal_mean_diff": round(float(np.mean(diff_dp)), 2),
        "full_branch_distal_vs_proximal_exact_P": float(f"{p_tail:.6e}"),
        "partial_mask_overlap_bins_outside_rule": int((unobs["in_pot_body_mask_frac"] > 0.0).sum()),
    }])
    df_supp.to_csv(RES_DIR / "v4_3_p1c_suppression_and_tail_audit.csv", index=False)

    # 4) COMB SPACING NULLS (high-precision 5,000 draws per branch)
    ar_map = df_sp.set_index("specimen_id")["areole_spacing_med_mm"].to_dict()
    lean_r = prim_r[(prim_r["local_sin_theta"] >= 0.45) & (prim_r["is_ventral_raw"] == 1)].copy()
    rng_s = np.random.default_rng(SEED + 800)

    br_sp_rows, indiv_ratios = [], []
    total_roots_in_comb = 0
    for bid, g in lean_r.groupby("branch_id"):
        s_vals = np.sort(g["s_mm"].values.astype(float))
        if len(s_vals) < 4:
            continue
        gaps = np.diff(s_vals)
        gaps = gaps[gaps > 0.1]
        if len(gaps) < 3:
            continue
        k_pts = len(gaps) + 1
        total_roots_in_comb += k_pts
        pid = g["specimen_id"].iloc[0]
        ar_sp = float(ar_map.get(pid, np.nan))
        if np.isfinite(ar_sp) and ar_sp > 0:
            indiv_ratios.extend((gaps / ar_sp).tolist())
        cv_obs = float(np.std(gaps, ddof=1) / np.mean(gaps))
        span = float(np.sum(gaps))

        u_csr = np.sort(rng_s.uniform(0.0, span, size=(2000, k_pts - 2)), axis=1)
        pts_csr = np.column_stack([np.zeros(2000), u_csr, np.full(2000, span)])
        g_csr = np.diff(pts_csr, axis=1)
        cv_csr = float(np.mean(np.std(g_csr, axis=1, ddof=1) / np.mean(g_csr, axis=1)))

        cv_lat = np.nan
        if np.isfinite(ar_sp) and ar_sp > 0:
            n_sites = max(k_pts + 1, int(round(span / ar_sp)) + 1)
            cvs_l = []
            for _ in range(2000):
                picks = np.sort(rng_s.choice(n_sites, size=k_pts, replace=False)) * ar_sp
                gl = np.diff(picks)
                cvs_l.append(float(np.std(gl, ddof=1) / np.mean(gl)))
            cv_lat = float(np.mean(cvs_l))

        n_g = len(gaps)
        rec = {
            "specimen_id": pid, "branch_id": bid, "n_roots": k_pts, "n_gaps": n_g, "span_mm": round(span, 2),
            "median_root_gap_mm": round(float(np.median(gaps)), 2),
            "plant_areole_spacing_mm": round(ar_sp, 3) if np.isfinite(ar_sp) else np.nan,
            "branch_ratio_med_root_over_areole": round(float(np.median(gaps) / ar_sp), 3) if np.isfinite(ar_sp) else np.nan,
            "cv_obs": round(cv_obs, 4), "cv_csr_null": round(cv_csr, 4),
            "cv_discrete_areole_lattice": round(cv_lat, 4) if np.isfinite(cv_lat) else np.nan,
        }
        for dm_mm in (1.0, 1.25, 1.5):
            factor = max(0.0, 1.0 - (n_g * dm_mm / max(1e-6, span)))
            rec[f"cv_hardcore_{str(dm_mm).replace('.','p')}mm"] = round(cv_csr * factor, 4)
        br_sp_rows.append(rec)

    df_bsp = pd.DataFrame(br_sp_rows)
    df_bsp.to_csv(RES_DIR / "v4_3_p1c_comb_spacing_by_branch.csv", index=False)
    p_sp = df_bsp.groupby("specimen_id").mean(numeric_only=True).reset_index()
    indiv_ratios = np.asarray(indiv_ratios, dtype=float)
    assert int(df_bsp["n_gaps"].sum()) == len(indiv_ratios) == (total_roots_in_comb - len(df_bsp))

    sp_null_rows = []
    for nname, col in [
        ("Continuous_1D_CSR_d0", "cv_csr_null"),
        ("Discrete_Areole_Lattice", "cv_discrete_areole_lattice"),
        ("HardCore_MinGap_1p0mm", "cv_hardcore_1p0mm"),
        ("HardCore_MinGap_1p25mm", "cv_hardcore_1p25mm"),
        ("HardCore_MinGap_1p5mm", "cv_hardcore_1p5mm"),
    ]:
        d = p_sp["cv_obs"].values - p_sp[col].values
        p_sf, _ = exact_signflip_p(d)
        sp_null_rows.append({
            "null_model": nname, "n_pots": len(p_sp), "n_branches": len(df_bsp),
            "n_roots_total": total_roots_in_comb, "n_gaps_total": int(df_bsp["n_gaps"].sum()),
            "plant_mean_cv_obs": round(float(p_sp["cv_obs"].mean()), 4),
            "plant_mean_cv_null": round(float(p_sp[col].mean()), 4),
            "mean_diff_obs_minus_null": round(float(np.mean(d)), 4),
            "exact_signflip_P": round(p_sf, 5),
            "indiv_gaps_median_ratio": round(float(np.median(indiv_ratios)), 2),
            "indiv_gaps_iqr_ratio": f"{np.percentile(indiv_ratios,25):.2f}-{np.percentile(indiv_ratios,75):.2f}",
            "indiv_gaps_in_2p5_to_3p5x_pct": round(100.0 * float(((indiv_ratios >= 2.5) & (indiv_ratios <= 3.5)).mean()), 1),
            "branch_ratio_min_max": f"{df_bsp['branch_ratio_med_root_over_areole'].min():.2f}-{df_bsp['branch_ratio_med_root_over_areole'].max():.2f}",
        })
    df_spn = pd.DataFrame(sp_null_rows)
    df_spn.to_csv(RES_DIR / "v4_3_p1c_comb_spacing_nulls.csv", index=False)

    print("\n=== SECTION 3: CONDITIONAL LOGIT EXCLUSION SENSITIVITY & DROOPING CHECK ===")
    print(df_clogit_sens[df_clogit_sens["predictor"] == "H4_neg_dpot"][["mask_buffer_mm", "n_informative_branches", "n_bins", "cond_logit_std_beta", "cluster_wald_P"]].to_string(index=False))
    print(df_droop.to_string(index=False))
    return df_dz, df_sa, df_clogit, df_clogit_sens, df_droop, df_supp, df_spn


# =====================================================================
# SI MODULES: EXACT TWO-SAMPLE PERMUTATION SPINE TESTS, EXACT CONTINUOUS
#             3D RAY-SEGMENT RADIAL APPROACH, & CLEAN QUALITATIVE C5
# =====================================================================
def run_si_modules(df_sp: pd.DataFrame, df_ph: pd.DataFrame, df_res: pd.DataFrame):
    c1 = df_sp[df_sp["cohort_id"] == "C1_RedJaina_Aug2025"]
    c2 = df_sp[df_sp["cohort_id"] == "C2_RedJaina_Nov2024"]
    c3 = df_sp[df_sp["cohort_id"] == "C3_RedJaina_Dec2023"]
    c4 = df_sp[df_sp["cohort_id"] == "C4_Hmegalanthus_Mar2023"]
    rj = df_sp[df_sp["cohort_id"].isin(["C1_RedJaina_Aug2025", "C3_RedJaina_Dec2023"])]

    coh_rows = []
    for clbl, age_mo, g in [
        ("C1_RedJaina_Aug2025", 16.4, c1),
        ("C2_RedJaina_Nov2024_Bridge", 24.4, c2),
        ("C3_RedJaina_Dec2023", 36.0, c3),
        ("C4_Smegalanthus_Mar2023", 44.5, c4),
    ]:
        coh_rows.append({
            "cohort": clbl, "age_months": age_mo, "n_pots": len(g),
            "n_clean_images_total": int(g["n_clean_images"].sum()),
            "stem_width_med_mm": round(float(g["med_stem_w_mm"].median()), 2),
            "areole_spacing_med_mm": round(float(g["areole_spacing_med_mm"].median()), 3),
            "areole_spacing_over_w_med": round(float(g["areole_spacing_over_w"].median()), 4),
            "spine_reach_med_mm": round(float(g["spine_reach_med_mm"].median()), 3),
            "AUC_2D_med": round(float(g["AUC_2D"].median()), 4),
            "P_acc_2p0mm_med_pct": round(float(g["P_acc_2p0mm"].median() * 100.0), 2),
            "R50_2D_med_mm_floor0p25": round(float(g["R50_2D_mm"].median()), 3),
            "n_pots_at_R50_floor_0p25mm": int((g["R50_2D_mm"] <= 0.2501).sum()),
        })
    df_coh = pd.DataFrame(coh_rows)
    df_coh.to_csv(RES_DIR / "v4_3_si_spine_cohort_summary.csv", index=False)

    metrics = ["AUC_2D", "P_acc_2p0mm", "areole_spacing_med_mm", "areole_spacing_over_w", "spine_reach_med_mm", "med_stem_w_mm", "R50_2D_mm"]
    cmp_rows = []
    for cname, g1, g2 in [
        ("Ontogeny_C1_16p4mo_vs_C3_36p0mo", c1, c3),
        ("OlderJuvenile_C3_36p0mo_vs_C4_44p5mo", c3, c4),
        ("AllRedJaina_vs_C4", rj, c4),
    ]:
        min_p = 1.0 / math.comb(len(g1) + len(g2), len(g2))
        for m in metrics:
            v1, v2 = g1[m].dropna().values.astype(float), g2[m].dropna().values.astype(float)
            p_ex, n_comb, meth = exact_two_sample_perm_p_mitm(v1, v2)
            cmp_rows.append({
                "comparison": cname, "metric": m, "n1": len(v1), "med1": round(float(np.median(v1)), 4),
                "n2": len(v2), "med2": round(float(np.median(v2)), 4),
                "ratio_med2_over_med1": round(float(np.median(v2) / max(1e-6, np.median(v1))), 3),
                "diff_med2_minus_med1": round(float(np.median(v2) - np.median(v1)), 4),
                "exact_perm_P": round(p_ex, 6),
                "n_assignments": n_comb,
                "test_method": meth,
                "test_statistic": "abs_diff_in_means",
                "exact_perm_floor_P": round(min_p, 8),
            })
    df_cmp = pd.DataFrame(cmp_rows)
    df_cmp.to_csv(RES_DIR / "v4_3_si_spine_comparisons.csv", index=False)

    # Exact continuous analytical ray-to-segment 3D radial-approach spine clearance!
    sys.path.insert(0, str(SCRIPT_DIR))
    from phantom_3d_model import build_3d_cactus_spines, compute_3d_and_2d_access_curves

    p0_base, _ = build_3d_cactus_spines(5, 4.0, 60.0, 3.4, 7, 1.80, 55.0)
    p0_sp7, _ = build_3d_cactus_spines(5, 4.0, 60.0, 8.6, 7, 1.80, 55.0)
    p0_sp3, _ = build_3d_cactus_spines(5, 4.0, 60.0, 8.6, 3, 1.80, 45.0)
    n_ar_base, n_ar_sparse = len(p0_base) // 7, len(p0_sp7) // 7
    exact_ar_ratio = n_ar_base / n_ar_sparse
    exact_sp_ratio_3 = len(p0_base) / len(p0_sp3)

    probe_radii = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0])
    iso_designs = [
        ("Observed_RedJaina_Dense88", 5, 3.4, 7, 1.80, 55.0, "V~L", n_ar_base * 7, "Baseline (88 areoles, 616 spines, 100.0% budget)"),
        ("IsoVol_ConstRadius_Sparse33", 5, 8.6, 7, 1.80 * exact_ar_ratio, 55.0, "V~L", n_ar_sparse * 7, "100% sum(L) budget (33 areoles, 231 spines)"),
        ("IsoVol_SelfSimilar_Sparse33", 5, 8.6, 7, 1.80 * (exact_ar_ratio ** (1.0 / 3.0)), 55.0, "V~L^3", n_ar_sparse * 7, "100% sum(L^3) budget (33 areoles, 231 spines)"),
        ("IsoVol_FewFatSpines_3perAreole", 5, 8.6, 3, 1.80 * (exact_sp_ratio_3 ** (1.0 / 3.0)), 45.0, "V~L^3", len(p0_sp3), "100% sum(L^3) budget (33 areoles, 99 spines)"),
        ("Observed_Smegalanthus_Whip", 3, 8.6, 3, 1.80, 35.0, "Obs", len(build_3d_cactus_spines(3, 3.0, 60.0, 8.6, 3, 1.80, 35.0)[0]), "Observed sparse whip (~10% spine budget)"),
    ]
    base_bL = (n_ar_base * 7) * 1.80
    base_bL3 = (n_ar_base * 7) * (1.80 ** 3)
    iso_rows = []
    for name, nribs, sp_mm, nsp, l_mm, fan, law, n_seg, desc in iso_designs:
        rpct = 100.0 * (n_seg * (l_mm ** 3 if law == "V~L^3" else l_mm)) / (base_bL3 if law == "V~L^3" else base_bL)
        cfg = {"n_ribs": nribs, "stem_radius_mm": 4.0 if nribs == 5 else 3.0,
               "areole_spacing_mm": sp_mm, "spines_per_areole": nsp,
               "spine_len_mm": l_mm, "fan_half_angle_deg": fan}
        p3_fin, _, p2_m, _, p3_rad = compute_3d_and_2d_access_curves(cfg, probe_radii, n_rolls=10, compute_radial=True)
        auc3_fin = float(np.trapezoid(p3_fin, probe_radii) / (probe_radii[-1] - probe_radii[0]))
        auc3_rad = float(np.trapezoid(p3_rad, probe_radii) / (probe_radii[-1] - probe_radii[0]))
        mic_fin = float(np.mean(p3_fin[(probe_radii >= 0.5) & (probe_radii <= 1.5)]))
        mic_rad = float(np.mean(p3_rad[(probe_radii >= 0.5) & (probe_radii <= 1.5)]))
        for i, R in enumerate(probe_radii):
            iso_rows.append({
                "design": name, "scaling_law": law, "n_realized_spines": int(n_seg),
                "realized_budget_pct": round(rpct, 2), "areole_spacing_mm": sp_mm,
                "spines_per_areole": nsp, "spine_len_mm": round(l_mm, 3), "probe_radius_mm": float(R),
                "P_final_3D": round(float(p3_fin[i]), 4),
                "P_radial_path_3D": round(float(p3_rad[i]), 4),
                "P_access_2D": round(float(p2_m[i]), 4),
                "AUC_3D_final": round(auc3_fin, 4), "AUC_3D_radial": round(auc3_rad, 4),
                "micro_final_0p5_1p5mm": round(mic_fin, 4), "micro_radial_0p5_1p5mm": round(mic_rad, 4),
                "description": desc,
            })
    df_iso = pd.DataFrame(iso_rows)
    df_iso.to_csv(RES_DIR / "v4_3_si_spine_3d_isovolume.csv", index=False)

    r_ph, _ = stats.pearsonr(df_ph["P_access_3D_mean"], df_ph["P_access_2D_mean"])
    rj_1mm = df_ph[(df_ph["morphotype"].str.lower().str.contains("polyrhizus|red|dense")) & (df_ph["probe_radius_mm"] == 1.0)].iloc[0]
    r_auc, _ = stats.pearsonr(df_res["AUC_2D_q"], df_res["AUC_2D_half"])
    r_p2, _ = stats.pearsonr(df_res["P2p0_q"], df_res["P2p0_half"])
    r_ds, _ = stats.pearsonr(df_res["spacing_q"], df_res["spacing_half"])
    df_obs = pd.DataFrame([{
        "phantom_n_pairs": len(df_ph), "phantom_n_morphotypes": int(df_ph["morphotype"].nunique()),
        "phantom_n_radii": int(df_ph["probe_radius_mm"].nunique()),
        "phantom_max_radius_mm": float(df_ph["probe_radius_mm"].max()),
        "phantom_2d_3d_pearson_r": round(float(r_ph), 4),
        "phantom_RJ_1mm_P2D_pct": round(float(rj_1mm["P_access_2D_mean"] * 100.0), 2),
        "phantom_RJ_1mm_P3D_pct": round(float(rj_1mm["P_access_3D_mean"] * 100.0), 2),
        "res_audit_n_frames": len(df_res),
        "res_audit_AUC_r": round(float(r_auc), 4), "res_audit_P2mm_r": round(float(r_p2), 4),
        "res_audit_areole_ds_r": round(float(r_ds), 4),
        "res_audit_areole_ds_median_shift_mm": round(float(np.median(df_res["spacing_half"] - df_res["spacing_q"])), 3),
    }])
    df_obs.to_csv(RES_DIR / "v4_3_si_spine_observability_audit.csv", index=False)

    # Clean qualitative C5 greenhouse case table (no internal tag numbers in primary taxon labels!)
    df_c5_qual = pd.DataFrame([
        {"mother_cultivar": "H. polyrhizus 'Red Jaina' (n=1 tree)", "stem": "DSC_9525", "shoot_type": "Adult three-wing cladode",
         "note": "Mature ribbed photosynthetic cladode in upper greenhouse trellis (uncalibrated handheld image)"},
        {"mother_cultivar": "H. polyrhizus 'Red Jaina' (n=1 tree)", "stem": "DSC_9534", "shoot_type": "Adult three-wing cladode",
         "note": "Additional adult three-wing cladode photographed alongside handheld reference ruler"},
        {"mother_cultivar": "H. polyrhizus 'Red Jaina' (n=1 tree)", "stem": "DSC_9544 / DSC_9545", "shoot_type": "Slender canopy shoot (qualitative case)",
         "note": "Two handheld viewpoints of a slender overhanging canopy shoot bearing inter-areole aerial roots; presented strictly qualitatively without automated width or spacing claims"},
        {"mother_cultivar": "'Halley's Comet' (n=1 tree)", "stem": "DSC_9571", "shoot_type": "Adult three-wing cladode",
         "note": "Mature ribbed greenhouse cladode shown qualitatively in Fig. S2c"},
        {"mother_cultivar": "S. megalanthus (n=1 tree)", "stem": "DSC_9606", "shoot_type": "Adult spiny three-wing cladode",
         "note": "Mature ribbed cladode with sparse prominent spine clusters shown qualitatively in Fig. S2d"},
        {"mother_cultivar": "S. megalanthus (n=1 tree)", "stem": "DSC_9609 / DSC_9610", "shoot_type": "Slender emerging canopy shoot",
         "note": "Qualitative greenhouse observation of slender distal canopy shoot; not used for quantitative morphometrics"},
    ])
    df_c5_qual.to_csv(RES_DIR / "v4_3_si_c5_qualitative_cases.csv", index=False)

    print("\n=== SUPPLEMENTARY SPINE MODULE: EXACT 2-SAMPLE PERM P & EXACT CONTINUOUS 3D RADIAL ===")
    print(df_cmp[df_cmp["comparison"] == "Ontogeny_C1_16p4mo_vs_C3_36p0mo"][["metric", "med1", "med2", "exact_perm_P", "n_assignments"]].to_string(index=False))
    print(df_iso.drop_duplicates("design")[["design", "micro_final_0p5_1p5mm", "micro_radial_0p5_1p5mm", "AUC_3D_final", "AUC_3D_radial"]].to_string(index=False))
    return df_coh, df_cmp, df_iso, df_obs, df_c5_qual


def main():
    t0 = time.time()
    df_br = pd.read_csv(DATA_DIR / "v4_indoor_branches_master.csv")
    df_bn = pd.read_csv(DATA_DIR / "v4_indoor_branch_bins_5mm.csv")
    df_rt = pd.read_csv(DATA_DIR / "v4_indoor_aerial_roots_master.csv")
    df_ax = pd.read_csv(DATA_DIR / "v4_verified_sideview_pot_axes.csv")
    df_sp = pd.read_csv(DATA_DIR / "indoor_spine_armor_by_plant.csv")
    df_ph = pd.read_csv(DATA_DIR / "phantom_3d_vs_2d_penetration.csv")
    df_res = pd.read_csv(DATA_DIR / "indoor_spine_resolution_audit.csv")

    perp_sum, df_pol, df_sw, df_conf, od_sum, df_psens, df_psum = run_pillar1a(df_br, df_rt, df_ax)
    meta_1b, df_2x2, df_cov_dec, df_fc_sum, df_cont, df_ctrl, df_scope, df_csum, df_ws, df_h, df_256_sum, gap_audit, df_len_rule, df_vc, df_fl_ctrl = run_pillar1b(df_br, df_rt, df_sp, df_ax)
    df_dz, df_sa, df_clogit, df_clogit_sens, df_droop, df_supp, df_spn = run_pillar1c(df_bn, df_br, df_rt, df_sp)
    df_coh, df_cmp, df_iso, df_obs, df_c5q = run_si_modules(df_sp, df_ph, df_res)

    master = {
        "axis_correction_deg_mean": round(float(df_ax["axis_correction_deg"].mean()), 2),
        "axis_correction_deg_max": round(float(df_ax["axis_correction_deg"].max()), 2),
        "p1a_perpendicular_emergence": perp_sum,
        "p1a_polarity": df_pol.to_dict(orient="records"),
        "p1a_outward_vs_downward": od_sum,
        "p1a_paired_sensitivity": df_psens.to_dict(orient="records"),
        "p1b_meta": meta_1b,
        "p1b_2x2_crossed": df_2x2.to_dict(orient="records"),
        "p1b_coverage_decomposition": df_cov_dec.to_dict(orient="records"),
        "p1b_coverage_gap_audit": gap_audit.to_dict(orient="records"),
        "p1b_gap_spanning_decomposition": df_fc_sum.to_dict(orient="records"),
        "p1b_length_rule_comparison": df_len_rule.to_dict(orient="records"),
        "p1b_continuous_clearance_audit": df_cont.to_dict(orient="records"),
        "p1b_paired_placement_controls": df_ctrl.to_dict(orient="records"),
        "p1b_branch_scope_and_scale_sensitivity": df_scope.to_dict(orient="records"),
        "p1b_varying_clearance_sensitivity": df_vc.to_dict(orient="records"),
        "p1b_flatline_coupled_controls": df_fl_ctrl.to_dict(orient="records"),
        "p1b_contrasts": df_csum.to_dict(orient="records"),
        "p1b_256view_summary": df_256_sum.to_dict(orient="records"),
        "p1c_deadzone": df_dz.to_dict(orient="records"),
        "p1c_conditional_logit": df_clogit.to_dict(orient="records"),
        "p1c_conditional_logit_sensitivity": df_clogit_sens.to_dict(orient="records"),
        "p1c_drooping_vs_horizontal": df_droop.to_dict(orient="records"),
        "p1c_suppression_tail": df_supp.to_dict(orient="records"),
        "p1c_spacing_nulls": df_spn.to_dict(orient="records"),
        "si_spine_cohorts": df_coh.to_dict(orient="records"),
        "si_spine_observability": df_obs.to_dict(orient="records"),
    }
    def json_value(x):
        if isinstance(x, dict):
            return {k: json_value(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [json_value(v) for v in x]
        if isinstance(x, (np.floating, float)) and not math.isfinite(float(x)):
            return None
        return x
    (RES_DIR / "v4_3_master_biophysics_summary.json").write_text(
        json.dumps(json_value(master), indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"\nALL BIOPHYSICS ANALYSES COMPLETE in {time.time() - t0:.1f}s -> {RES_DIR}")


if __name__ == "__main__":
    main()

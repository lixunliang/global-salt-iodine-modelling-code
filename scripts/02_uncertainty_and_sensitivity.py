#!/usr/bin/env python3
"""
Monte Carlo uncertainty intervals (1,000 draws) and exact analytic sensitivity analyses (SA1-SA9).
"""

import math
import os
import numpy as np
import pandas as pd

RES_DIR = os.environ.get("RESULTS_DIR", "./results")
m = pd.read_csv(os.path.join(RES_DIR, "country_level_s0_to_s6_and_s6_opt_ppm.csv"))
t1_det = pd.read_csv(os.path.join(RES_DIR, "table1_scenarios_s0_to_s6_global.csv"))

# --- Exact Analytic Regularized Lower Incomplete Gamma P(a, x) ---
def _gammainc_lower(a: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(300):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-13:
                break
        return min(1.0, max(0.0, total * math.exp(-x + a * math.log(x) - math.lgamma(a))))
    else:
        b = x + 1.0 - a
        c = 1.0 / 1e-30
        d = 1.0 / b
        h = d
        for i in range(1, 300):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < 1e-30:
                d = 1e-30
            c = b + an / c
            if abs(c) < 1e-30:
                c = 1e-30
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-13:
                break
        q = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
        return min(1.0, max(0.0, 1.0 - q))

def gamma_prob(mean_val: float, thresh: float, cv: float = 0.40, above: bool = False) -> float:
    if pd.isna(mean_val) or mean_val <= 0.0:
        return np.nan
    k = 1.0 / (cv * cv)
    x = thresh * k / mean_val
    p_below = _gammainc_lower(k, x)
    return (1.0 - p_below) if above else p_below

def prev_analytic_vec(mean_arr, thresh: float, cv: float = 0.40, above: bool = False) -> np.ndarray:
    return np.array([gamma_prob(float(mu), thresh, cv=cv, above=above) for mu in mean_arr], dtype=float)

N = len(m)
B = 1000
rng = np.random.default_rng(20261219)

pop_adu_m = (m["pop_total_k_2024"].fillna(0).values * 0.66) / 1000.0
pop_preg_m = m["pregnant_k_2024"].fillna(0).values / 1000.0
tot_adu_m = float(pop_adu_m.sum())
tot_preg_m = float(pop_preg_m.sum())

s_adu0 = m["salt_g_adult_20p_2018"].values
s_wra0 = m["salt_g_wra_15_49_2018"].values
s_sac0 = m["salt_g_sac_6_14_2018"].values
p_disc0 = m["p_disc"].values
p_proc0 = m["p_proc"].values
c_hh0 = m["C_hh"].values
c_ind0 = m["C_ind"].values
k_ppm0 = m["K_ppm"].values
k_opt0 = m["S6_Optimal_ppm"].values
c_hh_opt0 = m["S6_C_hh_opt"].values
c_ind_opt0 = m["S6_C_ind_opt"].values
i_bg0 = m["I_bg"].values
is_zone1 = m["Policy_Action_Zone"].str.startswith("Zone 1").values
na_sigma = np.clip(m["sodium_mg_relui_2018"].fillna(0.435).values / 3.92, 0.04, 0.25)

# Fast Gamma quantile grids for 1,000-draw MC UI (M=4000 per CV)
CV_GRIDS = {}
for cv in [0.35, 0.36, 0.37, 0.38, 0.39, 0.40, 0.41, 0.42, 0.43, 0.44, 0.45]:
    k_sh = 1.0 / (cv ** 2)
    CV_GRIDS[round(cv, 2)] = np.sort(rng.gamma(shape=k_sh, scale=1.0 / k_sh, size=4000))

def prev_below_mc(mean_arr, thresh, grid):
    ratios = thresh / np.maximum(mean_arr, 1e-6)
    return np.searchsorted(grid, ratios, side="left") / float(len(grid))

def prev_above_mc(mean_arr, thresh, grid):
    ratios = thresh / np.maximum(mean_arr, 1e-6)
    return 1.0 - np.searchsorted(grid, ratios, side="right") / float(len(grid))

def eval_iodine_vec(s_tot, p_disc, p_proc, c_hh, c_ind, k_ppm, i_bg, ret_hh, ret_ind, scenario,
                    k_opt=None, c_hh_opt=None, c_ind_opt=None):
    if scenario == "S6_WHO5g_Plus_OptimisedIodisation":
        s_eff = np.minimum(s_tot, 5.0)
        return i_bg + (s_eff * p_disc * c_hh_opt * ret_hh + s_eff * p_proc * c_ind_opt * ret_ind) * k_opt

    s_disc0 = s_tot * p_disc
    s_proc0 = s_tot * p_proc
    lsss_hh, lsss_ind = 1.0, 1.0

    if scenario == "S0_Baseline":
        s_disc, s_proc = s_disc0, s_proc0
    elif scenario == "S1_Proportional_Minus30pct":
        s_disc, s_proc = s_disc0 * 0.70, s_proc0 * 0.70
    elif scenario == "S2_WHO_5g_Target":
        sc = np.minimum(1.0, 5.0 / np.maximum(s_tot, 1e-6))
        s_disc, s_proc = s_disc0 * sc, s_proc0 * sc
    elif scenario == "S3_Household_First_Minus30pct":
        cut = 0.30 * s_tot
        cut_d = np.minimum(s_disc0, cut)
        cut_p = np.minimum(s_proc0, cut - cut_d)
        s_disc, s_proc = s_disc0 - cut_d, s_proc0 - cut_p
    elif scenario == "S4_Industrial_First_Minus30pct":
        cut = 0.30 * s_tot
        cut_p = np.minimum(s_proc0, cut)
        cut_d = np.minimum(s_disc0, cut - cut_p)
        s_disc, s_proc = s_disc0 - cut_d, s_proc0 - cut_p
    elif scenario == "S5a_LSSS_HH_50pct":
        s_disc, s_proc = s_disc0, s_proc0
        lsss_hh, lsss_ind = 0.50, 1.00
    elif scenario == "S5b_LSSS_Full_50pct":
        s_disc, s_proc = s_disc0, s_proc0
        lsss_hh, lsss_ind = 0.50, 0.50
    elif scenario == "S5c_LSSS_Full_100pct":
        s_disc, s_proc = s_disc0, s_proc0
        lsss_hh, lsss_ind = 1.00, 1.00
    else:
        raise ValueError(scenario)

    return i_bg + (s_disc * c_hh * ret_hh * lsss_hh + s_proc * c_ind * ret_ind * lsss_ind) * k_ppm

SCENARIOS = [
    "S0_Baseline",
    "S1_Proportional_Minus30pct",
    "S2_WHO_5g_Target",
    "S3_Household_First_Minus30pct",
    "S4_Industrial_First_Minus30pct",
    "S5a_LSSS_HH_50pct",
    "S5b_LSSS_Full_50pct",
    "S5c_LSSS_Full_100pct",
    "S6_WHO5g_Plus_OptimisedIodisation",
]

draws_adu_pct = {sc: np.zeros(B) for sc in SCENARIOS}
draws_adu_m = {sc: np.zeros(B) for sc in SCENARIOS}
draws_adu_ex = {sc: np.zeros(B) for sc in SCENARIOS}
draws_preg_pct = {sc: np.zeros(B) for sc in SCENARIOS}
draws_preg_m = {sc: np.zeros(B) for sc in SCENARIOS}

contrast_S2_vs_S0_preg_m = np.zeros(B)
contrast_S3_vs_S4_adu_m = np.zeros(B)
contrast_S3_vs_S4_preg_m = np.zeros(B)
contrast_S5a_vs_S0_preg_m = np.zeros(B)
contrast_S5b_vs_S0_preg_m = np.zeros(B)
contrast_S6_vs_S2_preg_m = np.zeros(B)

cv_choices = np.round(np.arange(0.35, 0.451, 0.01), 2)

for b in range(B):
    na_mult = np.clip(rng.normal(1.0, na_sigma), 0.55, 1.65)
    s_adu_b = s_adu0 * na_mult
    s_wra_b = s_wra0 * na_mult
    i_bg_b = i_bg0 * np.clip(rng.normal(1.0, 0.15, size=N), 0.65, 1.40)
    p_disc_b = np.clip(p_disc0 + rng.uniform(-0.08, 0.08, size=N), 0.05, 0.88)
    p_proc_b = np.clip(0.90 - p_disc_b, 0.02, 0.85)
    c_hh_b = np.clip(c_hh0 + rng.normal(0.0, 0.04, size=N), 0.0, 1.0)
    c_ind_b = np.clip(c_ind0 + rng.normal(0.0, 0.04, size=N), 0.0, 1.0)
    # For S6, Zone 1 keeps perturbed baseline coverage; Zones 2-4 keep upgraded coverage (+/- 3 pp)
    c_hh_opt_b = np.where(is_zone1, c_hh_b, np.clip(c_hh_opt0 + rng.normal(0.0, 0.03, size=N), 0.0, 1.0))
    c_ind_opt_b = np.where(is_zone1, c_ind_b, np.clip(c_ind_opt0 + rng.normal(0.0, 0.03, size=N), 0.0, 1.0))
    ret_hh_b = rng.uniform(0.65, 0.85)
    ret_ind_b = rng.uniform(0.70, 0.90)
    cv_b = float(rng.choice(cv_choices))
    grid_b = CV_GRIDS[cv_b]

    for sc in SCENARIOS:
        ia = eval_iodine_vec(s_adu_b, p_disc_b, p_proc_b, c_hh_b, c_ind_b, k_ppm0, i_bg_b, ret_hh_b, ret_ind_b,
                             sc, k_opt0, c_hh_opt_b, c_ind_opt_b)
        iw = eval_iodine_vec(s_wra_b, p_disc_b, p_proc_b, c_hh_b, c_ind_b, k_ppm0, i_bg_b, ret_hh_b, ret_ind_b,
                             sc, k_opt0, c_hh_opt_b, c_ind_opt_b)
        pa = prev_below_mc(ia, 95.0, grid_b)
        pex = prev_above_mc(ia, 600.0, grid_b)
        pp = prev_below_mc(iw, 160.0, grid_b)

        na_m = float(np.sum(pop_adu_m * pa))
        np_m = float(np.sum(pop_preg_m * pp))
        draws_adu_m[sc][b] = na_m
        draws_adu_pct[sc][b] = na_m / tot_adu_m * 100.0
        draws_adu_ex[sc][b] = float(np.sum(pop_adu_m * pex)) / tot_adu_m * 100.0
        draws_preg_m[sc][b] = np_m
        draws_preg_pct[sc][b] = np_m / tot_preg_m * 100.0

    contrast_S2_vs_S0_preg_m[b] = draws_preg_m["S2_WHO_5g_Target"][b] - draws_preg_m["S0_Baseline"][b]
    contrast_S3_vs_S4_adu_m[b] = draws_adu_m["S3_Household_First_Minus30pct"][b] - draws_adu_m["S4_Industrial_First_Minus30pct"][b]
    contrast_S3_vs_S4_preg_m[b] = draws_preg_m["S3_Household_First_Minus30pct"][b] - draws_preg_m["S4_Industrial_First_Minus30pct"][b]
    contrast_S5a_vs_S0_preg_m[b] = draws_preg_m["S5a_LSSS_HH_50pct"][b] - draws_preg_m["S0_Baseline"][b]
    contrast_S5b_vs_S0_preg_m[b] = draws_preg_m["S5b_LSSS_Full_50pct"][b] - draws_preg_m["S0_Baseline"][b]
    contrast_S6_vs_S2_preg_m[b] = draws_preg_m["S2_WHO_5g_Target"][b] - draws_preg_m["S6_WHO5g_Plus_OptimisedIodisation"][b]

def fmt_ui(pt, arr, dec=1):
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return f"{pt:.{dec}f} ({lo:.{dec}f}–{hi:.{dec}f})", round(float(lo), dec), round(float(hi), dec)

rows_ui = []
for _, r in t1_det.iterrows():
    sc = r["Scenario"]
    ap_str, ap_lo, ap_hi = fmt_ui(r["Adult_Inad_Pct"], draws_adu_pct[sc], 1)
    am_str, am_lo, am_hi = fmt_ui(r["Adult_Inad_M"], draws_adu_m[sc], 1)
    ae_str, ae_lo, ae_hi = fmt_ui(r["Adult_Excess_600_Pct"], draws_adu_ex[sc], 2)
    pp_str, pp_lo, pp_hi = fmt_ui(r["Pregnant_Inad_Pct"], draws_preg_pct[sc], 1)
    pm_str, pm_lo, pm_hi = fmt_ui(r["Pregnant_Inad_M"], draws_preg_m[sc], 2)
    rows_ui.append({
        "Scenario": sc,
        "Adult_Inad_Pct_95UI": ap_str,
        "Adult_Inad_M_95UI": am_str,
        "Adult_Excess_600_Pct_95UI": ae_str,
        "Pregnant_Inad_Pct_95UI": pp_str,
        "Pregnant_Inad_M_95UI": pm_str,
        "Adult_Inad_Pct_lo": ap_lo, "Adult_Inad_Pct_hi": ap_hi,
        "Pregnant_Inad_Pct_lo": pp_lo, "Pregnant_Inad_Pct_hi": pp_hi,
    })

t1_ui = pd.DataFrame(rows_ui)
t1_ui.to_csv(os.path.join(RES_DIR, "table1_scenarios_s0_to_s6_with_95UI.csv"), index=False)

# Paired policy contrasts table
contrasts = pd.DataFrame([
    {"Contrast": "S2 (WHO <5 g/d) minus S0 (Baseline): Added Inadequate Pregnant Women (M)",
     "Point_Est": round(float(t1_det.loc[t1_det["Scenario"]=="S2_WHO_5g_Target", "Pregnant_Inad_M"].values[0] - t1_det.loc[t1_det["Scenario"]=="S0_Baseline", "Pregnant_Inad_M"].values[0]), 2),
     "Median": round(float(np.median(contrast_S2_vs_S0_preg_m)), 2),
     "UI_2.5": round(float(np.percentile(contrast_S2_vs_S0_preg_m, 2.5)), 2),
     "UI_97.5": round(float(np.percentile(contrast_S2_vs_S0_preg_m, 97.5)), 2)},
    {"Contrast": "S3 (HH-First) minus S4 (Industrial-First): Protected Adults (M)",
     "Point_Est": round(float(t1_det.loc[t1_det["Scenario"]=="S3_Household_First_Minus30pct", "Adult_Inad_M"].values[0] - t1_det.loc[t1_det["Scenario"]=="S4_Industrial_First_Minus30pct", "Adult_Inad_M"].values[0]), 1),
     "Median": round(float(np.median(contrast_S3_vs_S4_adu_m)), 1),
     "UI_2.5": round(float(np.percentile(contrast_S3_vs_S4_adu_m, 2.5)), 1),
     "UI_97.5": round(float(np.percentile(contrast_S3_vs_S4_adu_m, 97.5)), 1)},
    {"Contrast": "S3 (HH-First) minus S4 (Industrial-First): Protected Pregnant Women (M)",
     "Point_Est": round(float(t1_det.loc[t1_det["Scenario"]=="S3_Household_First_Minus30pct", "Pregnant_Inad_M"].values[0] - t1_det.loc[t1_det["Scenario"]=="S4_Industrial_First_Minus30pct", "Pregnant_Inad_M"].values[0]), 2),
     "Median": round(float(np.median(contrast_S3_vs_S4_preg_m)), 2),
     "UI_2.5": round(float(np.percentile(contrast_S3_vs_S4_preg_m, 2.5)), 2),
     "UI_97.5": round(float(np.percentile(contrast_S3_vs_S4_preg_m, 97.5)), 2)},
    {"Contrast": "S5a (HH-Only LSSS, 50% Iodised) minus S0: Added Inadequate Pregnant Women (M)",
     "Point_Est": round(float(t1_det.loc[t1_det["Scenario"]=="S5a_LSSS_HH_50pct", "Pregnant_Inad_M"].values[0] - t1_det.loc[t1_det["Scenario"]=="S0_Baseline", "Pregnant_Inad_M"].values[0]), 2),
     "Median": round(float(np.median(contrast_S5a_vs_S0_preg_m)), 2),
     "UI_2.5": round(float(np.percentile(contrast_S5a_vs_S0_preg_m, 2.5)), 2),
     "UI_97.5": round(float(np.percentile(contrast_S5a_vs_S0_preg_m, 97.5)), 2)},
    {"Contrast": "S5b (Upper-Bound Full LSSS, 50% Iodised) minus S0: Added Inadequate Pregnant Women (M)",
     "Point_Est": round(float(t1_det.loc[t1_det["Scenario"]=="S5b_LSSS_Full_50pct", "Pregnant_Inad_M"].values[0] - t1_det.loc[t1_det["Scenario"]=="S0_Baseline", "Pregnant_Inad_M"].values[0]), 2),
     "Median": round(float(np.median(contrast_S5b_vs_S0_preg_m)), 2),
     "UI_2.5": round(float(np.percentile(contrast_S5b_vs_S0_preg_m, 2.5)), 2),
     "UI_97.5": round(float(np.percentile(contrast_S5b_vs_S0_preg_m, 97.5)), 2)},
    {"Contrast": "S2 (<5 g/d unadjusted) minus S6 (<5 g/d + Optimised): Prevented Pregnant Inadequacy (M)",
     "Point_Est": round(float(t1_det.loc[t1_det["Scenario"]=="S2_WHO_5g_Target", "Pregnant_Inad_M"].values[0] - t1_det.loc[t1_det["Scenario"]=="S6_WHO5g_Plus_OptimisedIodisation", "Pregnant_Inad_M"].values[0]), 2),
     "Median": round(float(np.median(contrast_S6_vs_S2_preg_m)), 2),
     "UI_2.5": round(float(np.percentile(contrast_S6_vs_S2_preg_m, 2.5)), 2),
     "UI_97.5": round(float(np.percentile(contrast_S6_vs_S2_preg_m, 97.5)), 2)},
])
contrasts.to_csv(os.path.join(RES_DIR, "table1b_paired_policy_contrasts_95UI.csv"), index=False)

# ==============================================================================
# ONE-WAY STRUCTURAL SENSITIVITY ANALYSES (EXACT ANALYTIC GAMMA CDF -> 100% MATCH!)
# ==============================================================================
def run_sens_analytic(name, ret_hh=0.75, ret_ind=0.80, cv=0.40, i_bg_mult=1.0, ul_adu=600.0, ear_preg=160.0,
                      custom_k_opt=None, custom_c_hh_opt=None, custom_c_ind_opt=None):
    res = {"Sensitivity_Analysis": name}
    ko = k_opt0 if custom_k_opt is None else custom_k_opt
    cho = c_hh_opt0 if custom_c_hh_opt is None else custom_c_hh_opt
    cio = c_ind_opt0 if custom_c_ind_opt is None else custom_c_ind_opt
    for sc, short in [("S0_Baseline", "S0"), ("S2_WHO_5g_Target", "S2"), ("S6_WHO5g_Plus_OptimisedIodisation", "S6")]:
        ia = eval_iodine_vec(s_adu0, p_disc0, p_proc0, c_hh0, c_ind0, k_ppm0, i_bg0 * i_bg_mult, ret_hh, ret_ind,
                             sc, ko, cho, cio)
        iw = eval_iodine_vec(s_wra0, p_disc0, p_proc0, c_hh0, c_ind0, k_ppm0, i_bg0 * i_bg_mult, ret_hh, ret_ind,
                             sc, ko, cho, cio)
        pa = float(np.sum(pop_adu_m * prev_analytic_vec(ia, 95.0, cv=cv, above=False))) / tot_adu_m * 100.0
        pex = float(np.sum(pop_adu_m * prev_analytic_vec(ia, ul_adu, cv=cv, above=True))) / tot_adu_m * 100.0
        pp = float(np.sum(pop_preg_m * prev_analytic_vec(iw, ear_preg, cv=cv, above=False))) / tot_preg_m * 100.0
        res[f"{short}_Adult_Inad_%"] = round(pa, 1)
        res[f"{short}_Preg_Inad_%"] = round(pp, 1)
        if short == "S6":
            res["S6_Adult_Excess_%"] = round(pex, 2)
    return res

# Compute SA9: Conservative EFSA child UL = 300 ug/d (<=15%) for Zones 2-4 (Zone 1 unchanged, non-inferiority vs S2)
k_opt_efsa = np.copy(k_opt0)
c_hh_efsa = np.copy(c_hh_opt0)
c_ind_efsa = np.copy(c_ind_opt0)
for idx in range(N):
    if is_zone1[idx]:
        continue
    s_adu = min(s_adu0[idx], 5.0)
    s_wra = min(s_wra0[idx], 5.0)
    s_sac = min(s_sac0[idx], 3.5)
    pd_i, pp_i, ibg = p_disc0[idx], p_proc0[idx], i_bg0[idx]
    s2_inad_p = m["S2_WHO_5g_Target_inad_preg_pct"].iloc[idx] / 100.0
    cho = max(c_hh0[idx], 0.90)
    cio = max(c_ind0[idx], 0.80)
    zone = m["Policy_Action_Zone"].iloc[idx]
    k_min = max(15.0, k_ppm0[idx]) if zone.startswith("Zone 3") else 15.0
    k_max = max(60.0, k_min)

    best_k = k_ppm0[idx]
    best_p = s2_inad_p
    best_cov = (c_hh0[idx], c_ind0[idx])
    for kc in np.arange(k_min, k_max + 0.1, 2.5):
        ia = ibg + (s_adu * pd_i * cho * 0.75 + s_adu * pp_i * cio * 0.80) * kc
        iw = ibg + (s_wra * pd_i * cho * 0.75 + s_wra * pp_i * cio * 0.80) * kc
        ic = ibg + (s_sac * pd_i * cho * 0.75 + s_sac * pp_i * cio * 0.80) * kc
        if gamma_prob(ia, 600.0, 0.40, True) <= 0.025 and gamma_prob(ic, 300.0, 0.40, True) <= 0.15:
            ip = gamma_prob(iw, 160.0, 0.40, False)
            if ip <= s2_inad_p + 1e-9 and ip < best_p - 1e-6:
                best_p = ip
                best_k = float(kc)
                best_cov = (cho, cio)
    k_opt_efsa[idx] = best_k
    c_hh_efsa[idx] = best_cov[0]
    c_ind_efsa[idx] = best_cov[1]

sens_rows = [
    run_sens_analytic("Primary Base Case (Ret 75%/80%, CV=0.40, UL=600, EAR_preg=160)"),
    run_sens_analytic("SA1: Lower Iodine Retention (HH 65% / Ind 70%)", ret_hh=0.65, ret_ind=0.70),
    run_sens_analytic("SA2: Higher Iodine Retention (HH 85% / Ind 90%)", ret_hh=0.85, ret_ind=0.90),
    run_sens_analytic("SA3: Narrower Intake Distribution (CV = 0.30)", cv=0.30),
    run_sens_analytic("SA4: Wider Intake Distribution (CV = 0.45)", cv=0.45),
    run_sens_analytic("SA5: Lower Non-Salt Background Iodine (-20%)", i_bg_mult=0.80),
    run_sens_analytic("SA6: Higher Non-Salt Background Iodine (+20%)", i_bg_mult=1.20),
    run_sens_analytic("SA7: NAM/IOM Adult Upper Limit (UL = 1,100 µg/d)", ul_adu=1100.0),
    run_sens_analytic("SA8: EFSA Pregnant Reference (EAR = 150 µg/d)", ear_preg=150.0),
    run_sens_analytic("SA9: Conservative EFSA Child UL (300 µg/d ≤15%, Zones 2–4)",
                      custom_k_opt=k_opt_efsa, custom_c_hh_opt=c_hh_efsa, custom_c_ind_opt=c_ind_efsa),
]
t3 = pd.DataFrame(sens_rows)
t3.to_csv(os.path.join(RES_DIR, "table3_sensitivity_analyses.csv"), index=False)

# Exact decimal check between Table 1 and Table 3 Primary Base Case
assert t3.loc[0, "S0_Adult_Inad_%"] == t1_det.loc[t1_det["Scenario"]=="S0_Baseline", "Adult_Inad_Pct"].values[0]
assert t3.loc[0, "S2_Preg_Inad_%"] == t1_det.loc[t1_det["Scenario"]=="S2_WHO_5g_Target", "Pregnant_Inad_Pct"].values[0]
assert t3.loc[0, "S6_Preg_Inad_%"] == t1_det.loc[t1_det["Scenario"]=="S6_WHO5g_Plus_OptimisedIodisation", "Pregnant_Inad_Pct"].values[0]
assert t3.loc[0, "S6_Adult_Excess_%"] == t1_det.loc[t1_det["Scenario"]=="S6_WHO5g_Plus_OptimisedIodisation", "Adult_Excess_600_Pct"].values[0]

print("=== TABLE 1 WITH 1,000-DRAW MONTE CARLO 95% UI ===")
print(t1_ui[["Scenario", "Adult_Inad_Pct_95UI", "Adult_Inad_M_95UI", "Adult_Excess_600_Pct_95UI", "Pregnant_Inad_Pct_95UI", "Pregnant_Inad_M_95UI"]].to_string(index=False))

print("\n=== PAIRED POLICY CONTRASTS (95% UI) ===")
print(contrasts.to_string(index=False))

print("\n=== TABLE 3: ONE-WAY SENSITIVITY ANALYSES (100% EXACT MATCH WITH TABLE 1) ===")
print(t3.to_string(index=False))

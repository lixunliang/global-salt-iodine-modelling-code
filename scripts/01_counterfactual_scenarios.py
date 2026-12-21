#!/usr/bin/env python3
"""
Counterfactual policy modelling of WHO salt reduction targets and salt iodisation (S0-S6) across 185 countries and territories.
"""

import math
import os
import re
import numpy as np
import pandas as pd

EXT_DIR = os.environ.get("DATA_DIR", "./data")
INPUT_DIR = os.environ.get("INPUT_DIR", "./data")
RES_DIR = os.environ.get("RESULTS_DIR", "./results")
os.makedirs(RES_DIR, exist_ok=True)

# --- Exact Analytic Regularized Lower Incomplete Gamma P(a, x) ---
def _gammainc_lower(a: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x < a + 1.0:
        # Series representation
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
        # Lentz's continued fraction for Q(a, x) = 1 - P(a, x)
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

def calc_prev_analytic(mean_arr, thresh: float, cv: float = 0.40, above: bool = False) -> np.ndarray:
    return np.array([gamma_prob(float(mu), thresh, cv=cv, above=above) for mu in mean_arr], dtype=float)

m = pd.read_csv(os.path.join(INPUT_DIR, "master_185cnty_merged_dataset.csv"))
m.loc[m["iso3"] == "SSD", "country_gdd"] = "South Sudan"
assert m["country_gdd"].isna().sum() == 0, "Missing country_gdd values remain!"

# 2. Extract GFDx Processed-Food Scope, Mandatory Flag, and GFDx Population Coverage
comp = pd.read_csv(os.path.join(EXT_DIR, "gfdx_salt_iodine_compound_20240722.csv"), low_memory=False)
wpp = pd.read_csv(os.path.join(EXT_DIR, "un_wpp2024_countries_2018_2025.csv"), low_memory=False)
wpp24 = wpp[wpp["Time"] == 2024]

def norm_name(s):
    if pd.isna(s):
        return ""
    s = str(s).lower().strip()
    s = re.sub(r"\(.*?\)", "", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()

name_to_iso = {}
for _, r in wpp24.iterrows():
    if pd.notna(r["ISO3_code"]):
        name_to_iso[norm_name(r["Location"])] = str(r["ISO3_code"]).strip()
for _, r in m.iterrows():
    if pd.notna(r["country_gdd"]):
        name_to_iso[norm_name(r["country_gdd"])] = r["iso3"]
name_to_iso.update({
    "bolivia": "BOL", "brunei darussalam": "BRN", "cabo verde": "CPV", "cape verde": "CPV",
    "congo": "COG", "democratic republic of the congo": "COD", "cote d ivoire": "CIV",
    "czechia": "CZE", "czech republic": "CZE", "eswatini": "SWZ", "gambia": "GMB", "the gambia": "GMB",
    "iran": "IRN", "korea democratic people s republic of": "PRK", "north korea": "PRK",
    "korea republic of": "KOR", "south korea": "KOR", "lao people s democratic republic": "LAO",
    "laos": "LAO", "micronesia": "FSM", "moldova": "MDA", "north macedonia": "MKD",
    "palestine": "PSE", "russia": "RUS", "russian federation": "RUS", "syria": "SYR",
    "tanzania": "TZA", "timor leste": "TLS", "turkey": "TUR", "turkiye": "TUR",
    "united kingdom": "GBR", "united states": "USA", "united states of america": "USA",
    "venezuela": "VEN", "viet nam": "VNM", "vietnam": "VNM", "bahamas": "BHS",
    "myanmar": "MMR", "kyrgyzstan": "KGZ", "slovakia": "SVK", "egypt": "EGY", "yemen": "YEM",
    "south sudan": "SSD",
})
comp["iso3"] = comp["Country"].apply(lambda x: name_to_iso.get(norm_name(x), np.nan))

proc_df = comp[comp["Indicator"].astype(str).str.contains("Legislatiion scope uses processed food", case=False, na=False)].copy()
proc_df["proc_salt_mandated"] = proc_df["Indicator Value22"].astype(str).str.contains(
    "Fortification is required for salt used in the manufacturer of processed foods", case=False, na=False
)
proc_df["hh_only_mandated"] = proc_df["Indicator Value22"].astype(str).str.contains(
    "consider expanding the legislation scope", case=False, na=False
)
proc_map = proc_df.dropna(subset=["iso3"]).drop_duplicates("iso3")[["iso3", "proc_salt_mandated", "hh_only_mandated"]]

mand_df = comp[comp["Indicator"].astype(str).str.contains("Does the legislation or standard document indicate", case=False, na=False)].copy()
mand_df["gfdx_mandatory_salt"] = mand_df["Indicator Value22"].astype(str).str.strip().str.lower() == "yes"
mand_map = mand_df.dropna(subset=["iso3"]).drop_duplicates("iso3")[["iso3", "gfdx_mandatory_salt"]]

cov_df = comp[comp["Indicator"].astype(str).str.contains("Coverage of fortified food across populations", case=False, na=False)].copy()
cov_df["gfdx_cov_pct"] = pd.to_numeric(cov_df["Indicator Value22"], errors="coerce")
cov_df["Year_num"] = pd.to_numeric(cov_df["Year"], errors="coerce")
cov_map = cov_df[cov_df["gfdx_cov_pct"].notna()].sort_values("Year_num", ascending=False).drop_duplicates("iso3")[["iso3", "gfdx_cov_pct"]]

m = m.merge(proc_map, on="iso3", how="left").merge(mand_map, on="iso3", how="left").merge(cov_map, on="iso3", how="left")
m["proc_salt_mandated"] = m["proc_salt_mandated"].fillna(False).astype(bool)
m["hh_only_mandated"] = m["hh_only_mandated"].fillna(False).astype(bool)
m["gfdx_mandatory_salt"] = m["gfdx_mandatory_salt"].fillna(False).astype(bool)
m["hh_cov_empirical_pct"] = m["unicef_hh_iodized_pct"].fillna(m["gfdx_cov_pct"])

# 3. Salt-source shares (Bhat et al. 2020 Supplemental Table 3 + super-region anchors)
REG_P_DISC = {
    "HIC": 0.15, "Asia": 0.65, "SAARC": 0.75, "SSA": 0.70,
    "LAC": 0.50, "MENA": 0.45, "FSU": 0.45,
}
COUNTRY_P_DISC_OVERRIDE = {
    "CHN": 0.75, "IND": 0.80, "BRA": 0.65, "JPN": 0.55,
    "USA": 0.12, "GBR": 0.15, "DEU": 0.18, "NGA": 0.75,
}
m["p_disc"] = m["iso3"].map(COUNTRY_P_DISC_OVERRIDE).fillna(m["superregion2"].map(REG_P_DISC)).fillna(0.50)
m["p_nat"] = 0.10
m["p_proc"] = 1.0 - m["p_disc"] - m["p_nat"]

salt_src_path = os.path.join(EXT_DIR, "global_salt_source_shares.csv")
if os.path.exists(salt_src_path):
    ss = pd.read_csv(salt_src_path)
    ss_map = ss.set_index("ISO3")["Discretionary_Salt_Pct"].to_dict()
    for idx, row in m.iterrows():
        if row["iso3"] in ss_map and pd.notna(ss_map[row["iso3"]]):
            pd_val = np.clip(ss_map[row["iso3"]] / 100.0, 0.05, 0.88)
            m.at[idx, "p_disc"] = pd_val
            m.at[idx, "p_proc"] = np.clip(0.90 - pd_val, 0.02, 0.85)

def get_c_hh(row):
    if pd.notna(row["hh_cov_empirical_pct"]):
        return np.clip(row["hh_cov_empirical_pct"] / 100.0, 0.0, 1.0)
    leg = str(row["legislation_unified"]).lower()
    if "mandatory" in leg or row["gfdx_mandatory_salt"]:
        return 0.85
    if "voluntary" in leg:
        return 0.50
    return 0.10

def get_c_ind(row):
    if row["proc_salt_mandated"]:
        return np.clip(get_c_hh(row) * 0.80, 0.30, 0.90)
    if row["hh_only_mandated"]:
        return 0.15
    leg = str(row["legislation_unified"]).lower()
    if "voluntary" in leg:
        return 0.15
    return 0.05

m["C_hh"] = m.apply(get_c_hh, axis=1)
m["C_ind"] = m.apply(get_c_ind, axis=1)
m["K_ppm"] = m["gfdx_iodine_std_ppm"].fillna(
    m["legislation_unified"].fillna("").astype(str).str.lower().map(
        lambda s: 30.0 if "mandatory" in s else (20.0 if "voluntary" in s else 0.0)
    )
)
m["I_bg"] = np.clip(m["iodine_ug_2018"] * 0.55, 25.0, 110.0)
m.loc[m["iso3"] == "JPN", "I_bg"] = 220.0
m["calibration_status"] = "PILOT_V1_UNCALIBRATED"

# 4. Empirical UIC Back-Calculation Calibration (Andersson et al. 2026)
RET_HH = 0.75
RET_IND = 0.80

uic_path = os.path.join(EXT_DIR, "ign_who_uic_2009_2024.csv")
if os.path.exists(uic_path):
    uic_df = pd.read_csv(uic_path)
    uic_df["uic_anchor"] = uic_df.get("UIC_Adult_ugL", pd.Series(dtype=float)).fillna(
        uic_df.get("UIC_SAC_ugL", pd.Series(dtype=float))
    )
    uic_map = uic_df.dropna(subset=["ISO3", "uic_anchor"]).drop_duplicates("ISO3").set_index("ISO3")["uic_anchor"].to_dict()
    i_salt0_all = (
        m["salt_g_adult_20p_2018"] * m["p_disc"] * m["C_hh"] * RET_HH +
        m["salt_g_adult_20p_2018"] * m["p_proc"] * m["C_ind"] * RET_IND
    ) * m["K_ppm"]

    direct_ratios = []
    for idx, row in m.iterrows():
        iso = row["iso3"]
        if iso in uic_map and pd.notna(uic_map[iso]) and uic_map[iso] > 0:
            i_emp_total = float(uic_map[iso]) * 1.5 / 0.92
            i_bg_cal = float(np.clip(i_emp_total - i_salt0_all.iloc[idx], 20.0, 350.0))
            direct_ratios.append((row["superregion2"], i_bg_cal / max(row["I_bg"], 1.0)))
            m.at[idx, "I_bg"] = i_bg_cal
            m.at[idx, "calibration_status"] = "CALIBRATED_DIRECT_UIC"

    rat_df = pd.DataFrame(direct_ratios, columns=["superregion2", "ratio"])
    reg_mult = rat_df.groupby("superregion2")["ratio"].median().to_dict()
    glob_mult = float(rat_df["ratio"].median())
    for idx, row in m.iterrows():
        if row["calibration_status"] != "CALIBRATED_DIRECT_UIC":
            mult = reg_mult.get(row["superregion2"], glob_mult)
            m.at[idx, "I_bg"] = float(np.clip(row["I_bg"] * mult, 20.0, 260.0))
            m.at[idx, "calibration_status"] = "CALIBRATED_REGIONAL_UIC"

print(f"Calibration: Direct UIC={(m['calibration_status']=='CALIBRATED_DIRECT_UIC').sum()}, Regional={(m['calibration_status']=='CALIBRATED_REGIONAL_UIC').sum()}")

# 5. Scenario Evaluator (including realistic Household-Only LSSS S5a + Full Upper-Bound LSSS S5b)
def eval_iodine(s_tot, p_disc, p_proc, c_hh, c_ind, k_ppm, i_bg, scenario):
    s_disc0 = s_tot * p_disc
    s_proc0 = s_tot * p_proc
    lsss_hh, lsss_ind = 1.0, 1.0

    if scenario == "S0_Baseline":
        s_disc, s_proc = s_disc0, s_proc0
    elif scenario == "S1_Proportional_Minus30pct":
        s_disc, s_proc = s_disc0 * 0.70, s_proc0 * 0.70
    elif scenario == "S2_WHO_5g_Target":
        scale = np.minimum(1.0, 5.0 / np.maximum(s_tot, 1e-6))
        s_disc, s_proc = s_disc0 * scale, s_proc0 * scale
    elif scenario == "S3_Household_First_Minus30pct":
        cut_target = 0.30 * s_tot
        cut_disc = np.minimum(s_disc0, cut_target)
        cut_proc = np.minimum(s_proc0, cut_target - cut_disc)
        s_disc, s_proc = s_disc0 - cut_disc, s_proc0 - cut_proc
    elif scenario == "S4_Industrial_First_Minus30pct":
        cut_target = 0.30 * s_tot
        cut_proc = np.minimum(s_proc0, cut_target)
        cut_disc = np.minimum(s_disc0, cut_target - cut_proc)
        s_disc, s_proc = s_disc0 - cut_disc, s_proc0 - cut_proc
    elif scenario == "S5a_LSSS_HH_50pct":
        # Realistic WHO 2025 household discretionary salt replacement (50% of LSSS iodised; processed salt unchanged)
        s_disc, s_proc = s_disc0, s_proc0
        lsss_hh, lsss_ind = 0.50, 1.00
    elif scenario == "S5b_LSSS_Full_50pct":
        # Upper-bound universal replacement (household + processed salt replaced by LSSS, 50% iodised)
        s_disc, s_proc = s_disc0, s_proc0
        lsss_hh, lsss_ind = 0.50, 0.50
    elif scenario == "S5c_LSSS_Full_100pct":
        # Mandatory 100% iodised LSSS
        s_disc, s_proc = s_disc0, s_proc0
        lsss_hh, lsss_ind = 1.00, 1.00
    else:
        raise ValueError(scenario)

    i_salt_hh = s_disc * c_hh * k_ppm * RET_HH * lsss_hh
    i_salt_ind = s_proc * c_ind * k_ppm * RET_IND * lsss_ind
    return i_bg + i_salt_hh + i_salt_ind

# 6. Pre-compute S2 to establish mutually exclusive Policy Action Zones 1-4 FIRST
ia_s2 = eval_iodine(m["salt_g_adult_20p_2018"].values, m["p_disc"].values, m["p_proc"].values, m["C_hh"].values, m["C_ind"].values, m["K_ppm"].values, m["I_bg"].values, "S2_WHO_5g_Target")
iw_s2 = eval_iodine(m["salt_g_wra_15_49_2018"].values, m["p_disc"].values, m["p_proc"].values, m["C_hh"].values, m["C_ind"].values, m["K_ppm"].values, m["I_bg"].values, "S2_WHO_5g_Target")
p_inad_a_s2 = calc_prev_analytic(ia_s2, 95.0, cv=0.40, above=False) * 100.0
p_inad_p_s2 = calc_prev_analytic(iw_s2, 160.0, cv=0.40, above=False) * 100.0
m["S2_WHO_5g_Target_inad_adult_pct"] = p_inad_a_s2
m["S2_WHO_5g_Target_inad_preg_pct"] = p_inad_p_s2

def assign_policy_zone(row):
    # Mutually exclusive, 100% logically consistent hierarchy:
    # 1) Zone 1: Adequacy already preserved under WHO <5 g/d (preg <20% AND adult <10%)
    if row["S2_WHO_5g_Target_inad_preg_pct"] < 20.0 and row["S2_WHO_5g_Target_inad_adult_pct"] < 10.0:
        return "Zone 1: Maintain & Monitor"
    # 2) Zone 4: At-risk AND lacking mandatory processed-food salt iodisation (or no mandatory salt law)
    if (not row["gfdx_mandatory_salt"]) or (not row["proc_salt_mandated"]):
        return "Zone 4: Expand Legislation to Processed-Food Salt & LSSS"
    # 3) Zone 2: Mandatory processed-food salt already in law, but household coverage <85%
    if row["C_hh"] < 0.85:
        return "Zone 2: Scale Up Household Coverage & Compliance"
    # 4) Zone 3: Mandatory processed-food salt + high coverage (>=85%), so must increase statutory ppm
    return "Zone 3: Increase Statutory Iodisation Concentration (ppm)"

m["Policy_Action_Zone"] = m.apply(assign_policy_zone, axis=1)

# 7. Policy-Coherent Scenario 6 Solver (Non-inferiority + IOM/WHO Child Guardrail 600 ug/d <= 5% & Adult 600 ug/d <= 5%)
opt_ppm_list = []
s6_c_hh_list = []
s6_c_ind_list = []
s6_i_adu = np.zeros(len(m))
s6_i_wra = np.zeros(len(m))
s6_i_sac = np.zeros(len(m))

for idx, row in m.iterrows():
    s_adu = min(row["salt_g_adult_20p_2018"], 5.0)
    s_wra = min(row["salt_g_wra_15_49_2018"], 5.0)
    s_sac = min(row["salt_g_sac_6_14_2018"], 3.5)
    pd_i, pp_i, ibg = row["p_disc"], row["p_proc"], row["I_bg"]
    zone = row["Policy_Action_Zone"]

    if zone == "Zone 1: Maintain & Monitor":
        # Maintain existing statutory standard & coverage (never abolish iodisation or worsen adequacy!)
        k_opt = float(row["K_ppm"])
        c_hh_opt = float(row["C_hh"])
        c_ind_opt = float(row["C_ind"])
        ia = ibg + (s_adu * pd_i * c_hh_opt * RET_HH + s_adu * pp_i * c_ind_opt * RET_IND) * k_opt
        iw = ibg + (s_wra * pd_i * c_hh_opt * RET_HH + s_wra * pp_i * c_ind_opt * RET_IND) * k_opt
        ic = ibg + (s_sac * pd_i * c_hh_opt * RET_HH + s_sac * pp_i * c_ind_opt * RET_IND) * k_opt
        opt_ppm_list.append(k_opt)
        s6_c_hh_list.append(c_hh_opt)
        s6_c_ind_list.append(c_ind_opt)
        s6_i_adu[idx], s6_i_wra[idx], s6_i_sac[idx] = ia, iw, ic
        continue

    # Zones 2, 3, 4: upgrade universal coverage (C_hh >= 0.90, C_ind >= 0.80)
    c_hh_opt = max(float(row["C_hh"]), 0.90)
    c_ind_opt = max(float(row["C_ind"]), 0.80)
    s2_inad_p = row["S2_WHO_5g_Target_inad_preg_pct"] / 100.0

    # For Zone 3 ("Increase Statutory ppm"), strictly search k_cand >= max(15.0, K_ppm)
    # Realistic WHO fortification upper bound: 60 ppm (or existing K_ppm if already >60 ppm)
    k_min = max(15.0, float(row["K_ppm"])) if zone.startswith("Zone 3") else 15.0
    k_max = max(60.0, k_min)
    k_grid = np.arange(k_min, k_max + 0.1, 2.5)

    # Start with S2 baseline as fallback so S6 NEVER worsens pregnant inadequacy
    best_k = float(row["K_ppm"])
    best_preg_inad = s2_inad_p
    best_vals = (
        ibg + (s_adu * pd_i * row["C_hh"] * RET_HH + s_adu * pp_i * row["C_ind"] * RET_IND) * row["K_ppm"],
        ibg + (s_wra * pd_i * row["C_hh"] * RET_HH + s_wra * pp_i * row["C_ind"] * RET_IND) * row["K_ppm"],
        ibg + (s_sac * pd_i * row["C_hh"] * RET_HH + s_sac * pp_i * row["C_ind"] * RET_IND) * row["K_ppm"],
    )
    best_cov = (float(row["C_hh"]), float(row["C_ind"]))

    for k_cand in k_grid:
        ia = ibg + (s_adu * pd_i * c_hh_opt * RET_HH + s_adu * pp_i * c_ind_opt * RET_IND) * k_cand
        iw = ibg + (s_wra * pd_i * c_hh_opt * RET_HH + s_wra * pp_i * c_ind_opt * RET_IND) * k_cand
        ic = ibg + (s_sac * pd_i * c_hh_opt * RET_HH + s_sac * pp_i * c_ind_opt * RET_IND) * k_cand

        ex_adu = gamma_prob(ia, 600.0, cv=0.40, above=True)
        ex_sac = gamma_prob(ic, 600.0, cv=0.40, above=True)  # IOM/WHO child UL 600 ug/d (primary); EFSA 300 in SA9
        inad_preg = gamma_prob(iw, 160.0, cv=0.40, above=False)

        # Dual safety guardrail: Adult >600 ug/d <= 2.5% AND SAC >600 ug/d <= 2.5%, plus non-inferiority vs S2
        if ex_adu <= 0.025 and ex_sac <= 0.025 and inad_preg <= s2_inad_p + 1e-9:
            if inad_preg < best_preg_inad - 1e-6:
                best_preg_inad = inad_preg
                best_k = float(k_cand)
                best_vals = (ia, iw, ic)
                best_cov = (c_hh_opt, c_ind_opt)

    opt_ppm_list.append(best_k)
    s6_c_hh_list.append(best_cov[0])
    s6_c_ind_list.append(best_cov[1])
    s6_i_adu[idx], s6_i_wra[idx], s6_i_sac[idx] = best_vals

m["S6_Optimal_ppm"] = opt_ppm_list
m["S6_C_hh_opt"] = s6_c_hh_list
m["S6_C_ind_opt"] = s6_c_ind_list
m["S6_delta_ppm"] = m["S6_Optimal_ppm"] - m["K_ppm"]

# 8. Evaluate ALL Scenarios S0–S6 with exact analytic Gamma CDF
ALL_SCENARIOS = [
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

pop_adu_m = (m["pop_total_k_2024"] * 0.66) / 1000.0
pop_preg_m = m["pregnant_k_2024"] / 1000.0
valid = pop_adu_m.notna() & pop_preg_m.notna()

t1_rows = []
for sc in ALL_SCENARIOS:
    if sc == "S6_WHO5g_Plus_OptimisedIodisation":
        ia, iw = s6_i_adu, s6_i_wra
    else:
        ia = eval_iodine(m["salt_g_adult_20p_2018"].values, m["p_disc"].values, m["p_proc"].values, m["C_hh"].values, m["C_ind"].values, m["K_ppm"].values, m["I_bg"].values, sc)
        iw = eval_iodine(m["salt_g_wra_15_49_2018"].values, m["p_disc"].values, m["p_proc"].values, m["C_hh"].values, m["C_ind"].values, m["K_ppm"].values, m["I_bg"].values, sc)

    p_inad_a = calc_prev_analytic(ia, 95.0, cv=0.40, above=False)
    p_ex_a = calc_prev_analytic(ia, 600.0, cv=0.40, above=True)
    p_inad_p = calc_prev_analytic(iw, 160.0, cv=0.40, above=False)

    m[f"{sc}_inad_adult_pct"] = p_inad_a * 100.0
    m[f"{sc}_inad_preg_pct"] = p_inad_p * 100.0

    n_a = float(np.sum(pop_adu_m[valid] * p_inad_a[valid]))
    n_p = float(np.sum(pop_preg_m[valid] * p_inad_p[valid]))
    prev_a = n_a / float(pop_adu_m[valid].sum()) * 100.0
    prev_ex_a = float(np.sum(pop_adu_m[valid] * p_ex_a[valid])) / float(pop_adu_m[valid].sum()) * 100.0
    prev_p = n_p / float(pop_preg_m[valid].sum()) * 100.0

    t1_rows.append({
        "Scenario": sc,
        "Adult_Median_ug": round(float(np.nanmedian(ia)), 1),
        "Adult_Inad_Pct": round(prev_a, 1),
        "Adult_Inad_M": round(n_a, 1),
        "Adult_Excess_600_Pct": round(prev_ex_a, 2),
        "Pregnant_Inad_Pct": round(prev_p, 1),
        "Pregnant_Inad_M": round(n_p, 2),
    })

t1 = pd.DataFrame(t1_rows)
t1.to_csv(os.path.join(RES_DIR, "table1_scenarios_s0_to_s6_global.csv"), index=False)

m["S3_minus_S4_preg_pp"] = m["S3_Household_First_Minus30pct_inad_preg_pct"] - m["S4_Industrial_First_Minus30pct_inad_preg_pct"]

z_order = [
    "Zone 1: Maintain & Monitor",
    "Zone 2: Scale Up Household Coverage & Compliance",
    "Zone 3: Increase Statutory Iodisation Concentration (ppm)",
    "Zone 4: Expand Legislation to Processed-Food Salt & LSSS",
]
worsened = m[m["S6_WHO5g_Plus_OptimisedIodisation_inad_preg_pct"] > m["S2_WHO_5g_Target_inad_preg_pct"] + 0.01]
z3_lowered = m[(m["Policy_Action_Zone"].str.startswith("Zone 3")) & (m["S6_Optimal_ppm"] < m["K_ppm"])]
z23_noproc = m[(m["Policy_Action_Zone"].str.startswith(("Zone 2", "Zone 3"))) & (~m["proc_salt_mandated"])]
print(f"\n=== SANITY CHECKS (ALL MUST BE 0) ===")
print(f"  Countries worsened under S6 vs S2:          {len(worsened)}")
print(f"  Zone 3 countries with S6_Optimal < K_ppm:   {len(z3_lowered)}")
print(f"  Zone 2/3 countries without proc_mandated:   {len(z23_noproc)}")
print(f"  Zone 2/3/4 countries forced to 0 ppm:       {int(((~m['Policy_Action_Zone'].str.startswith('Zone 1')) & (m['S6_Optimal_ppm']==0)).sum())}")

t2 = m.groupby("Policy_Action_Zone", as_index=False).agg(
    N_Countries=("iso3", "nunique"),
    Total_Pop_M=("pop_total_k_2024", lambda x: round(float(x.sum()) / 1000.0, 1)),
    Pregnant_Pop_M=("pregnant_k_2024", lambda x: round(float(x.sum()) / 1000.0, 2)),
    Current_ppm_Median=("K_ppm", lambda x: round(float(x.median()), 1)),
    Optimal_ppm_Median=("S6_Optimal_ppm", lambda x: round(float(x.median()), 1)),
    S2_Preg_Inad_Median=("S2_WHO_5g_Target_inad_preg_pct", lambda x: round(float(x.median()), 1)),
    S6_Preg_Inad_Median=("S6_WHO5g_Plus_OptimisedIodisation_inad_preg_pct", lambda x: round(float(x.median()), 1)),
)
t2["Policy_Action_Zone"] = pd.Categorical(t2["Policy_Action_Zone"], categories=z_order, ordered=True)
t2 = t2.sort_values("Policy_Action_Zone").reset_index(drop=True)
t2.to_csv(os.path.join(RES_DIR, "table2_policy_action_zones_185cnty.csv"), index=False)
m.to_csv(os.path.join(RES_DIR, "country_level_s0_to_s6_and_s6_opt_ppm.csv"), index=False)

print("\n=== TABLE 1 (EXACT ANALYTIC GAMMA CDF): GLOBAL SCENARIOS S0–S6 ===")
print(t1.to_string(index=False))

print("\n=== TABLE 2: 4 POLICY ACTION ZONES (ORDERED 1->2->3->4) ===")
print(t2.to_string(index=False))

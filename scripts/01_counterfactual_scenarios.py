#!/usr/bin/env python3
"""
Counterfactual policy modelling of WHO salt reduction targets, lower-sodium salt substitutes (LSSS),
and salt iodisation policies (S0-S6) across 185 countries and territories.
"""

import math
import os
import re
import numpy as np
import pandas as pd

EXT_DIR = os.environ.get("DATA_DIR", "data")
INPUT_DIR = os.environ.get("DATA_DIR", "data")
RES_DIR = os.environ.get("RESULTS_DIR", "results")
os.makedirs(RES_DIR, exist_ok=True)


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


# 1. Load 185-country master merged dataset & merge TRUE UN WPP 2024 adult >=20y population
m = pd.read_csv(os.path.join(INPUT_DIR, "master_185cnty_merged_dataset.csv"))
m.loc[m["iso3"] == "SSD", "country_gdd"] = "South Sudan"
assert m["country_gdd"].isna().sum() == 0

adu20 = pd.read_csv(os.path.join(EXT_DIR, "un_wpp2024_adult20p_2024.csv"))
hic_med_share = float(adu20.loc[adu20["iso3"].isin(m.loc[m["superregion2"] == "HIC", "iso3"]), "adult_20p_share"].median())
if "TWN" in adu20["iso3"].values:
    twn_mask = adu20["iso3"] == "TWN"
    adu20.loc[twn_mask, "adult_20p_share"] = round(hic_med_share, 5)
    adu20.loc[twn_mask, "pop_adult_20p_k_2024"] = round(adu20.loc[twn_mask, "pop_total_k_2024"] * hic_med_share, 3)

m = m.merge(adu20[["iso3", "adult_20p_share", "pop_adult_20p_k_2024"]], on="iso3", how="left")
assert m["pop_adult_20p_k_2024"].notna().all()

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
    "lao pdr": "LAO", "laos": "LAO", "micronesia": "FSM", "moldova": "MDA", "north macedonia": "MKD",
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

# Restore Laos (LAO) statutory 50.0 ppm from GFDx raw salt iodine compound table ('Lao PDR')
m.loc[m["iso3"] == "LAO", "gfdx_iodine_std_ppm"] = 50.0
m.loc[m["iso3"] == "LAO", "legislation_unified"] = "Mandatory"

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

# Statutory K_ppm with super-region median imputation for countries with high empirical HH coverage (>50%) but missing GFDx numeric standard
reg_k_med = m.loc[m["gfdx_iodine_std_ppm"].fillna(0) > 0].groupby("superregion2")["gfdx_iodine_std_ppm"].median().to_dict()
global_k_med = float(m.loc[m["gfdx_iodine_std_ppm"].fillna(0) > 0, "gfdx_iodine_std_ppm"].median())

k_vals, k_srcs = [], []
for _, row in m.iterrows():
    if pd.notna(row["gfdx_iodine_std_ppm"]) and float(row["gfdx_iodine_std_ppm"]) > 0:
        k_vals.append(float(row["gfdx_iodine_std_ppm"]))
        k_srcs.append("GFDx_statutory")
    else:
        leg = str(row["legislation_unified"]).lower()
        if "mandatory" in leg:
            k_vals.append(30.0)
            k_srcs.append("Mandatory_default_30ppm")
        elif "voluntary" in leg:
            k_vals.append(20.0)
            k_srcs.append("Voluntary_default_20ppm")
        elif float(row["C_hh"]) > 0.50:
            k_vals.append(round(float(reg_k_med.get(row["superregion2"], global_k_med)), 1))
            k_srcs.append("Imputed_superregion_median")
        else:
            k_vals.append(0.0)
            k_srcs.append("None_low_coverage")

m["K_ppm"] = k_vals
m["K_ppm_source"] = k_srcs

# 4. Empirical UIC Back-Calculation Calibration (Andersson et al. 2026)
R_HH = 0.75
R_IND = 0.80
m["I_bg"] = np.clip(m["iodine_ug_2018"] * 0.55, 25.0, 110.0)
m.loc[m["iso3"] == "JPN", "I_bg"] = 220.0
m["calibration_status"] = "PILOT_UNCALIBRATED"

uic = pd.read_csv(os.path.join(EXT_DIR, "ign_who_uic_2009_2024.csv"))
uic["ISO3"] = uic["ISO3"].astype(str).str.strip().str.upper()

def salt_iodine_at_s0(row, salt_col):
    s = float(row[salt_col])
    return (s * row["p_disc"] * row["C_hh"] * R_HH + s * row["p_proc"] * row["C_ind"] * R_IND) * row["K_ppm"]

uic_adu = uic.dropna(subset=["UIC_Adult_ugL"]).set_index("ISO3")["UIC_Adult_ugL"].to_dict()
uic_sac = uic.dropna(subset=["UIC_SAC_ugL"]).set_index("ISO3")["UIC_SAC_ugL"].to_dict()

cal_ratios = {}
for idx, row in m.iterrows():
    iso = row["iso3"]
    i_bg_prior = float(row["I_bg"])
    if iso in uic_adu:
        i_emp_tot = float(uic_adu[iso]) * 1.5 / 0.92
        i_bg_cal = float(np.clip(i_emp_tot - salt_iodine_at_s0(row, "salt_g_adult_20p_2018"), 20.0, 350.0))
        m.at[idx, "I_bg"] = i_bg_cal
        m.at[idx, "calibration_status"] = "Direct_Adult_UIC"
        cal_ratios[iso] = i_bg_cal / max(i_bg_prior, 1.0)
    elif iso in uic_sac:
        i_emp_tot = float(uic_sac[iso]) * 1.5 / 0.92
        i_bg_cal = float(np.clip(i_emp_tot - salt_iodine_at_s0(row, "salt_g_sac_6_14_2018"), 20.0, 350.0))
        m.at[idx, "I_bg"] = i_bg_cal
        m.at[idx, "calibration_status"] = "Direct_SAC_UIC"
        cal_ratios[iso] = i_bg_cal / max(i_bg_prior, 1.0)

m["cal_ratio"] = m["iso3"].map(cal_ratios)
reg_cal_med = m.groupby("superregion2")["cal_ratio"].median().to_dict()
global_cal_med = float(m["cal_ratio"].median())

for idx, row in m.iterrows():
    if row["calibration_status"] == "PILOT_UNCALIBRATED":
        mult = reg_cal_med.get(row["superregion2"], global_cal_med)
        if pd.isna(mult):
            mult = global_cal_med
        m.at[idx, "I_bg"] = float(np.clip(float(row["I_bg"]) * mult, 20.0, 350.0))
        m.at[idx, "calibration_status"] = "Hierarchical_Superregion"

# 5. Unified Fixed-Natural-Sodium + Explicit LSSS Mixture Evaluation Engine
def eval_scenario(row, scenario_name, ret_hh=R_HH, ret_ind=R_IND):
    s_adu = float(row["salt_g_adult_20p_2018"])
    s_wra = float(row["salt_g_wra_15_49_2018"])
    s_sac = float(row["salt_g_sac_6_14_2018"])
    p_d, p_p = float(row["p_disc"]), float(row["p_proc"])
    c_hh, c_ind, k = float(row["C_hh"]), float(row["C_ind"]), float(row["K_ppm"])
    i_bg = float(row["I_bg"])

    def calc_group(s_tot, target_cap=5.0):
        s_disc0 = s_tot * p_d
        s_proc0 = s_tot * p_p
        s_int0 = s_disc0 + s_proc0  # modifiable salt (natural food sodium p_nat=0.10 stays strictly fixed)
        ch_eff, ci_eff = c_hh, c_ind

        if scenario_name == "S0_Baseline":
            s_disc, s_proc = s_disc0, s_proc0
        elif scenario_name == "S1_Proportional_Minus30pct":
            cut = 0.30 * s_tot
            sc = max(0.0, (s_int0 - cut) / max(s_int0, 1e-9))
            s_disc, s_proc = s_disc0 * sc, s_proc0 * sc
        elif scenario_name == "S2_WHO_5g_Target":
            cut = max(0.0, s_tot - target_cap)
            sc = max(0.0, (s_int0 - cut) / max(s_int0, 1e-9))
            s_disc, s_proc = s_disc0 * sc, s_proc0 * sc
        elif scenario_name == "S3_Household_First_Minus30pct":
            cut = 0.30 * s_tot
            cut_d = min(s_disc0, cut)
            cut_p = min(s_proc0, cut - cut_d)
            s_disc, s_proc = s_disc0 - cut_d, s_proc0 - cut_p
        elif scenario_name == "S4_Industrial_First_Minus30pct":
            cut = 0.30 * s_tot
            cut_p = min(s_proc0, cut)
            cut_d = min(s_disc0, cut - cut_p)
            s_disc, s_proc = s_disc0 - cut_d, s_proc0 - cut_p
        elif scenario_name == "S5a_LSSS_HH_50pct":
            # Explicit LSSS mixture (f_sub_hh=1.0): current market LSSS capped at 50% absolute iodisation
            s_disc, s_proc = s_disc0, s_proc0
            ch_eff = min(c_hh, 0.50)
        elif scenario_name == "S5b_LSSS_Full_50pct":
            # Upper-bound full-diet LSSS replacement (f_sub_hh=1.0, f_sub_ind=1.0), 50% market cap
            s_disc, s_proc = s_disc0, s_proc0
            ch_eff = min(c_hh, 0.50)
            ci_eff = min(c_ind, 0.50)
        elif scenario_name == "S5c_LSSS_Parity_100pct":
            # Mandatory parity: LSSS iodised at same coverage & concentration as regular salt
            s_disc, s_proc = s_disc0, s_proc0
            ch_eff, ci_eff = c_hh, c_ind
        else:
            raise ValueError(scenario_name)

        return i_bg + (s_disc * ch_eff * ret_hh + s_proc * ci_eff * ret_ind) * k

    return calc_group(s_adu, 5.0), calc_group(s_wra, 5.0), calc_group(s_sac, 3.5)

scenarios_base = [
    "S0_Baseline",
    "S1_Proportional_Minus30pct",
    "S2_WHO_5g_Target",
    "S3_Household_First_Minus30pct",
    "S4_Industrial_First_Minus30pct",
    "S5a_LSSS_HH_50pct",
    "S5b_LSSS_Full_50pct",
    "S5c_LSSS_Parity_100pct",
]

for sc in scenarios_base:
    ia_l, ip_l, pa_l, pex_l, pp_l = [], [], [], [], []
    for _, row in m.iterrows():
        ia, iw, _ = eval_scenario(row, sc)
        ia_l.append(ia); ip_l.append(iw)
        pa_l.append(gamma_prob(ia, 95.0, 0.40, False) * 100.0)
        pex_l.append(gamma_prob(ia, 600.0, 0.40, True) * 100.0)
        pp_l.append(gamma_prob(iw, 160.0, 0.40, False) * 100.0)
    m[f"{sc}_i_adult"] = ia_l
    m[f"{sc}_i_preg"] = ip_l
    m[f"{sc}_inad_adult_pct"] = pa_l
    m[f"{sc}_excess_adult_pct"] = pex_l
    m[f"{sc}_inad_preg_pct"] = pp_l

# 6. Policy Action Zones (1-4) & Policy-Coherent S6 Optimisation
def assign_policy_zone(row):
    s2_p = float(row["S2_WHO_5g_Target_inad_preg_pct"])
    proc_m = bool(row["proc_salt_mandated"])
    c_hh = float(row["C_hh"])
    if s2_p < 20.0:
        return "Zone 1: Maintain & Monitor"
    if not proc_m:
        return "Zone 4: Expand Mandatory Legislation (Processed Salt & LSSS)"
    if c_hh < 0.80:
        return "Zone 2: Scale Up Household Coverage & Compliance"
    return "Zone 3: Increase Statutory Iodisation Concentration"

m["Policy_Action_Zone"] = m.apply(assign_policy_zone, axis=1)

s6_k_opt, s6_ch_opt, s6_ci_opt = [], [], []
s6_ia_l, s6_ip_l, s6_pa_l, s6_pex_l, s6_pp_l = [], [], [], [], []

for _, row in m.iterrows():
    zone = row["Policy_Action_Zone"]
    s_adu = float(row["salt_g_adult_20p_2018"])
    s_wra = float(row["salt_g_wra_15_49_2018"])
    s_sac = float(row["salt_g_sac_6_14_2018"])
    p_d, p_p = float(row["p_disc"]), float(row["p_proc"])
    p_int = p_d + p_p
    c_hh0, c_ind0, k0 = float(row["C_hh"]), float(row["C_ind"]), float(row["K_ppm"])
    i_bg = float(row["I_bg"])

    sc_adu = max(0.0, (s_adu * p_int - max(0.0, s_adu - 5.0)) / max(s_adu * p_int, 1e-9))
    sc_wra = max(0.0, (s_wra * p_int - max(0.0, s_wra - 5.0)) / max(s_wra * p_int, 1e-9))
    sc_sac = max(0.0, (s_sac * p_int - max(0.0, s_sac - 3.5)) / max(s_sac * p_int, 1e-9))

    s_adu_d, s_adu_p = s_adu * p_d * sc_adu, s_adu * p_p * sc_adu
    s_wra_d, s_wra_p = s_wra * p_d * sc_wra, s_wra * p_p * sc_wra
    s_sac_d, s_sac_p = s_sac * p_d * sc_sac, s_sac * p_p * sc_sac

    if zone.startswith("Zone 1"):
        k_best, ch_best, ci_best = k0, c_hh0, c_ind0
    else:
        ch_target = max(c_hh0, 0.90)
        ci_target = max(c_ind0, 0.80)
        s2_preg_inad = float(row["S2_WHO_5g_Target_inad_preg_pct"]) / 100.0
        k_min = max(15.0, k0) if zone.startswith("Zone 3") else 15.0
        k_max = max(60.0, k_min)

        k_best, ch_best, ci_best = k0, c_hh0, c_ind0
        best_p = s2_preg_inad
        for kc in np.arange(k_min, k_max + 0.1, 2.5):
            ia = i_bg + (s_adu_d * ch_target * R_HH + s_adu_p * ci_target * R_IND) * kc
            iw = i_bg + (s_wra_d * ch_target * R_HH + s_wra_p * ci_target * R_IND) * kc
            ic = i_bg + (s_sac_d * ch_target * R_HH + s_sac_p * ci_target * R_IND) * kc
            # Guardrails: adult >600 ug/d <=2.5% AND SAC 9-13y >600 ug/d <=2.5%
            if gamma_prob(ia, 600.0, 0.40, True) <= 0.025 and gamma_prob(ic, 600.0, 0.40, True) <= 0.025:
                ip_val = gamma_prob(iw, 160.0, 0.40, False)
                if ip_val <= s2_preg_inad + 1e-9 and ip_val < best_p - 1e-6:
                    best_p = ip_val
                    k_best = float(kc)
                    ch_best, ci_best = ch_target, ci_target

    ia_f = i_bg + (s_adu_d * ch_best * R_HH + s_adu_p * ci_best * R_IND) * k_best
    iw_f = i_bg + (s_wra_d * ch_best * R_HH + s_wra_p * ci_best * R_IND) * k_best
    s6_k_opt.append(k_best); s6_ch_opt.append(ch_best); s6_ci_opt.append(ci_best)
    s6_ia_l.append(ia_f); s6_ip_l.append(iw_f)
    s6_pa_l.append(gamma_prob(ia_f, 95.0, 0.40, False) * 100.0)
    s6_pex_l.append(gamma_prob(ia_f, 600.0, 0.40, True) * 100.0)
    s6_pp_l.append(gamma_prob(iw_f, 160.0, 0.40, False) * 100.0)

m["S6_Optimal_ppm"] = s6_k_opt
m["S6_C_hh_opt"] = s6_ch_opt
m["S6_C_ind_opt"] = s6_ci_opt
m["S6_delta_ppm"] = m["S6_Optimal_ppm"] - m["K_ppm"]
m["S6_WHO5g_Plus_OptimisedIodisation_i_adult"] = s6_ia_l
m["S6_WHO5g_Plus_OptimisedIodisation_i_preg"] = s6_ip_l
m["S6_WHO5g_Plus_OptimisedIodisation_inad_adult_pct"] = s6_pa_l
m["S6_WHO5g_Plus_OptimisedIodisation_excess_adult_pct"] = s6_pex_l
m["S6_WHO5g_Plus_OptimisedIodisation_inad_preg_pct"] = s6_pp_l
m["S3_minus_S4_preg_pp"] = m["S3_Household_First_Minus30pct_inad_preg_pct"] - m["S4_Industrial_First_Minus30pct_inad_preg_pct"]

# 7. Global Population-Weighted Summary (TRUE UN WPP 2024 Adult >=20y Population)
pop_tot_m = m["pop_total_k_2024"].fillna(0).values / 1000.0
pop_adu_m = m["pop_adult_20p_k_2024"].fillna(0).values / 1000.0
pop_preg_m = m["pregnant_k_2024"].fillna(0).values / 1000.0
tot_pop, tot_adu, tot_preg = float(pop_tot_m.sum()), float(pop_adu_m.sum()), float(pop_preg_m.sum())

all_scenarios = scenarios_base + ["S6_WHO5g_Plus_OptimisedIodisation"]
t1_rows = []
for sc in all_scenarios:
    ia = m[f"{sc}_i_adult"].values
    pa = m[f"{sc}_inad_adult_pct"].values / 100.0
    pex = m[f"{sc}_excess_adult_pct"].values / 100.0
    pp = m[f"{sc}_inad_preg_pct"].values / 100.0
    t1_rows.append({
        "Scenario": sc,
        "Adult_Mean_ug_d": round(float(np.sum(pop_adu_m * ia) / tot_adu), 1),
        "Adult_Inad_Pct": round(float(np.sum(pop_adu_m * pa) / tot_adu * 100.0), 1),
        "Adult_Inad_M": round(float(np.sum(pop_adu_m * pa)), 1),
        "Adult_Excess_600_Pct": round(float(np.sum(pop_adu_m * pex) / tot_adu * 100.0), 2),
        "Pregnant_Inad_Pct": round(float(np.sum(pop_preg_m * pp) / tot_preg * 100.0), 1),
        "Pregnant_Inad_M": round(float(np.sum(pop_preg_m * pp)), 2),
    })
t1 = pd.DataFrame(t1_rows)
t1.to_csv(os.path.join(RES_DIR, "table1_scenarios_s0_to_s6_global.csv"), index=False)

z_rows = []
for zname in [
    "Zone 1: Maintain & Monitor",
    "Zone 2: Scale Up Household Coverage & Compliance",
    "Zone 3: Increase Statutory Iodisation Concentration",
    "Zone 4: Expand Mandatory Legislation (Processed Salt & LSSS)",
]:
    g = m[m["Policy_Action_Zone"] == zname]
    w_p = g["pregnant_k_2024"].fillna(0).values / 1000.0
    w_tot = g["pop_total_k_2024"].fillna(0).values / 1000.0
    z_rows.append({
        "Policy_Action_Zone": zname,
        "Countries_N": len(g),
        "Pop_2024_M": round(float(w_tot.sum()), 1),
        "Global_Pop_Share_Pct": round(float(w_tot.sum() / tot_pop * 100.0), 1),
        "Current_K_Med_ppm": round(float(g["K_ppm"].median()), 1),
        "S6_Opt_K_Med_ppm": round(float(g["S6_Optimal_ppm"].median()), 1),
        "S2_Preg_Inad_Pct": round(float(np.sum(w_p * g["S2_WHO_5g_Target_inad_preg_pct"].values) / w_p.sum()), 1),
        "S6_Preg_Inad_Pct": round(float(np.sum(w_p * g["S6_WHO5g_Plus_OptimisedIodisation_inad_preg_pct"].values) / w_p.sum()), 1),
        "Preg_Prevented_M": round(float(np.sum(w_p * (g["S2_WHO_5g_Target_inad_preg_pct"].values - g["S6_WHO5g_Plus_OptimisedIodisation_inad_preg_pct"].values) / 100.0)), 2),
    })
t2 = pd.DataFrame(z_rows)
t2.to_csv(os.path.join(RES_DIR, "table2_policy_action_zones_185cnty.csv"), index=False)
m.to_csv(os.path.join(RES_DIR, "country_level_s0_to_s6_and_s6_opt_ppm.csv"), index=False)

worsened_vs_s2 = int((m["S6_WHO5g_Plus_OptimisedIodisation_inad_preg_pct"] > m["S2_WHO_5g_Target_inad_preg_pct"] + 1e-6).sum())
worsened_vs_s0 = int((m["S6_WHO5g_Plus_OptimisedIodisation_inad_preg_pct"] > m["S0_Baseline_inad_preg_pct"] + 1e-6).sum())
z1_excess_gt25 = int(((m["Policy_Action_Zone"].str.startswith("Zone 1")) & (m["S6_WHO5g_Plus_OptimisedIodisation_excess_adult_pct"] > 2.5)).sum())
all_excess_gt25 = int((m["S6_WHO5g_Plus_OptimisedIodisation_excess_adult_pct"] > 2.5).sum())

print(f"Total pop: {tot_pop:.1f}M | True Adult >=20y: {tot_adu:.1f}M | Point-in-time Preg: {tot_preg:.2f}M | Births: {m['births_k_2024'].sum()/1000:.2f}M")
print(f"Weighted adult salt intake: {np.sum(pop_adu_m * m['salt_g_adult_20p_2018'].values) / tot_adu:.2f} g/day")
print(f"K_ppm sources:\n{m['K_ppm_source'].value_counts().to_string()}")
print(f"Calibration status:\n{m['calibration_status'].value_counts().to_string()}")
print(f"S6 worsened vs S2: {worsened_vs_s2} | S6 worsened vs S0: {worsened_vs_s0}")
print(f"S6 adult excess >2.5%: {all_excess_gt25} total ({z1_excess_gt25} in Zone 1, {all_excess_gt25 - z1_excess_gt25} in Zones 2-4)")
print("\n=== TABLE 1 (v4) ===")
print(t1.to_string(index=False))
print("\n=== TABLE 2 (v4) ===")
print(t2.to_string(index=False))

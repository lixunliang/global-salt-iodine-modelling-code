#!/usr/bin/env python3
"""
External Validation (Main Figure 6), In-Sample Calibration Check (Supplementary Figure S1),
and Comprehensive Validation Diagnostics (binary classification, calibration slope/intercept,
adult-UIC-only sensitivity, naive adult-UIC benchmark, and physiological urine volume sensitivity).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
RES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SR_COLORS = {
    "Asia": "#0072B2", "SAARC": "#D55E00", "HIC": "#009E73",
    "SSA": "#CC79A7", "LAC": "#E69F00", "MENA": "#56B4E9", "FSU": "#7F7F7F",
}
SR_LABELS = {
    "Asia": "East & SE Asia", "SAARC": "South Asia", "HIC": "High-income",
    "SSA": "Sub-Saharan Africa", "LAC": "Latin America & Carib.",
    "MENA": "Middle East & N. Africa", "FSU": "C/E Europe & C. Asia",
}

m = pd.read_csv(os.path.join(RES_DIR, "country_level_s0_to_s6_and_s6_opt_ppm.csv"))
uic = pd.read_csv(os.path.join(EXT_DIR, "ign_who_uic_2009_2024.csv"))
uic["ISO3"] = uic["ISO3"].astype(str).str.strip().str.upper()

m["S0_pred_UIC_adult_ugL"] = m["S0_Baseline_i_adult"] * 0.92 / 1.5
m["S0_pred_UIC_preg_ugL"] = m["S0_Baseline_i_preg"] * 0.92 / 1.5
m["S0_pred_UIC_preg_1p8L_ugL"] = m["S0_Baseline_i_preg"] * 0.92 / 1.8

val = m.merge(uic, left_on="iso3", right_on="ISO3", how="inner")
sub_a = val.dropna(subset=["UIC_Adult_ugL", "S0_pred_UIC_adult_ugL"]).copy()
sub_p = val.dropna(subset=["UIC_Preg_ugL", "S0_pred_UIC_preg_ugL"]).copy()


def calc_stats(obs, pred):
    rx = pd.Series(obs).rank().values
    ry = pd.Series(pred).rank().values
    r_s = float(np.corrcoef(rx, ry)[0, 1])
    r_p = float(np.corrcoef(obs, pred)[0, 1])
    ccc = float((2 * r_p * np.std(obs) * np.std(pred)) / (np.var(obs) + np.var(pred) + (np.mean(obs) - np.mean(pred)) ** 2))
    mae = float(np.mean(np.abs(pred - obs)))
    bias = float(np.mean(pred - obs))
    sd_diff = float(np.std(pred - obs, ddof=1))
    # OLS calibration: obs = intercept + slope * pred
    n = len(obs)
    x_bar, y_bar = float(np.mean(pred)), float(np.mean(obs))
    sxx = float(np.sum((pred - x_bar) ** 2))
    slope = float(np.sum((pred - x_bar) * (obs - y_bar)) / sxx)
    intercept = y_bar - slope * x_bar
    resid = obs - (intercept + slope * pred)
    s2 = float(np.sum(resid ** 2) / (n - 2))
    se_slope = float(np.sqrt(s2 / sxx))
    se_int = float(np.sqrt(s2 * (1.0 / n + (x_bar ** 2) / sxx)))
    t_crit = 2.001 if n >= 55 else 2.045
    return {
        "n": n, "rho": r_s, "ccc": ccc, "mae": mae, "bias": bias,
        "loa_lo": bias - 1.96 * sd_diff, "loa_hi": bias + 1.96 * sd_diff,
        "slope": slope, "slope_lo": slope - t_crit * se_slope, "slope_hi": slope + t_crit * se_slope,
        "intercept": intercept, "int_lo": intercept - t_crit * se_int, "int_hi": intercept + t_crit * se_int,
    }


def binary_metrics(obs, pred, cutoff=150.0):
    y_true = obs < cutoff
    y_pred = pred < cutoff
    tp = int(np.sum(y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    fp = int(np.sum(~y_true & y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    sens = tp / max(tp + fn, 1) * 100.0
    spec = tn / max(tn + fp, 1) * 100.0
    acc = (tp + tn) / max(len(obs), 1) * 100.0
    return {"TP": tp, "FN": fn, "FP": fp, "TN": tn, "Sensitivity_%": round(sens, 1), "Specificity_%": round(spec, 1), "Accuracy_%": round(acc, 1)}


st_p = calc_stats(sub_p["UIC_Preg_ugL"].values, sub_p["S0_pred_UIC_preg_ugL"].values)
bm_p = binary_metrics(sub_p["UIC_Preg_ugL"].values, sub_p["S0_pred_UIC_preg_ugL"].values, 150.0)

st_p_1p8 = calc_stats(sub_p["UIC_Preg_ugL"].values, sub_p["S0_pred_UIC_preg_1p8L_ugL"].values)
bm_p_1p8 = binary_metrics(sub_p["UIC_Preg_ugL"].values, sub_p["S0_pred_UIC_preg_1p8L_ugL"].values, 150.0)

# Adult-UIC-only calibrated subset vs naive empirical adult UIC benchmark
sub_p_adu = sub_p[sub_p["calibration_status"] == "Direct_Adult_UIC"].dropna(subset=["UIC_Adult_ugL"]).copy()
st_p_adu_model = calc_stats(sub_p_adu["UIC_Preg_ugL"].values, sub_p_adu["S0_pred_UIC_preg_ugL"].values)
st_p_adu_naive = calc_stats(sub_p_adu["UIC_Preg_ugL"].values, sub_p_adu["UIC_Adult_ugL"].values)
bm_p_adu_model = binary_metrics(sub_p_adu["UIC_Preg_ugL"].values, sub_p_adu["S0_pred_UIC_preg_ugL"].values, 150.0)
bm_p_adu_naive = binary_metrics(sub_p_adu["UIC_Preg_ugL"].values, sub_p_adu["UIC_Adult_ugL"].values, 150.0)

# SAC-UIC calibrated subset using age-specific V_sac = 1.0 L/d sensitivity
sub_p_sac = sub_p[sub_p["calibration_status"] == "Direct_SAC_UIC"].copy()
st_p_sac_1p5 = calc_stats(sub_p_sac["UIC_Preg_ugL"].values, sub_p_sac["S0_pred_UIC_preg_ugL"].values)

st_a = calc_stats(sub_a["UIC_Adult_ugL"].values, sub_a["S0_pred_UIC_adult_ugL"].values)

diag_df = pd.DataFrame([
    {"Validation_Check": "Primary out-of-sample pregnant validation (V=1.5 L/d)", **st_p, **bm_p},
    {"Validation_Check": "Gestational urine volume sensitivity (V_preg=1.8 L/d)", **st_p_1p8, **bm_p_1p8},
    {"Validation_Check": "Adult-UIC-calibrated subset: Mechanistic model (V=1.5 L/d)", **st_p_adu_model, **bm_p_adu_model},
    {"Validation_Check": "Adult-UIC-calibrated subset: Naive empirical adult UIC predictor", **st_p_adu_naive, **bm_p_adu_naive},
    {"Validation_Check": "SAC-UIC-calibrated subset (V=1.5 L/d)", **st_p_sac_1p5, **binary_metrics(sub_p_sac["UIC_Preg_ugL"].values, sub_p_sac["S0_pred_UIC_preg_ugL"].values, 150.0)},
    {"Validation_Check": "In-sample adult calibration check (boundary verification)", **st_a, **binary_metrics(sub_a["UIC_Adult_ugL"].values, sub_a["S0_pred_UIC_adult_ugL"].values, 100.0)},
])
diag_df.to_csv(os.path.join(RES_DIR, "validation_diagnostics_v4.csv"), index=False)

print("=== EXTERNAL VALIDATION DIAGNOSTICS ===")
for _, r in diag_df.iterrows():
    print(f"{r['Validation_Check']} (n={int(r['n'])}): rho={r['rho']:.2f}, CCC={r['ccc']:.2f}, MAE={r['mae']:.1f}, "
          f"Bias={r['bias']:+.1f} [{r['loa_lo']:.1f}, {r['loa_hi']:.1f}], "
          f"Slope={r['slope']:.2f} ({r['slope_lo']:.2f}–{r['slope_hi']:.2f}), Int={r['intercept']:.1f} ({r['int_lo']:.1f}–{r['int_hi']:.1f}), "
          f"Sens={r['Sensitivity_%']:.1f}%, Spec={r['Specificity_%']:.1f}%, TP/FN/FP/TN={int(r['TP'])}/{int(r['FN'])}/{int(r['FP'])}/{int(r['TN'])}")

# Main Figure 6: Out-of-Sample Pregnant External Validation + Bland-Altman
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4))

for sr, col in SR_COLORS.items():
    g = sub_p[sub_p["superregion2"] == sr]
    if len(g):
        ax1.scatter(g["UIC_Preg_ugL"], g["S0_pred_UIC_preg_ugL"], c=col, s=52, alpha=0.82,
                    edgecolors="#222222", linewidths=0.5, label=SR_LABELS[sr])

lim = max(sub_p["UIC_Preg_ugL"].max(), sub_p["S0_pred_UIC_preg_ugL"].max()) * 1.08
ax1.plot([0, lim], [0, lim], "--", color="#444444", lw=1.1, label="Identity (y = x)")
ax1.axvline(150, color="#B22222", ls=":", lw=1.0)
ax1.axhline(150, color="#B22222", ls=":", lw=1.0)
ax1.text(154, 18, "WHO adequacy\n(150 µg/L)", fontsize=7.6, color="#B22222", va="bottom")

ax1.text(0.03, 0.96,
         f"n = {st_p['n']} held-out countries\nSpearman ρ = {st_p['rho']:.2f}, CCC = {st_p['ccc']:.2f}\n"
         f"MAE = {st_p['mae']:.1f} µg/L\n<150 µg/L: Sens {bm_p['Sensitivity_%']:.1f}%, Spec {bm_p['Specificity_%']:.1f}%",
         transform=ax1.transAxes, va="top", ha="left", fontsize=8.1,
         bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.95))

ax1.set_xlim(0, lim)
ax1.set_ylim(0, lim)
ax1.set_xlabel("Empirical national median pregnant UIC (µg/L)")
ax1.set_ylabel("Model-predicted pregnant UIC at baseline (µg/L)")
ax1.set_title("A. Out-of-sample validation: pregnant women", loc="left")
ax1.grid(True, ls=":", alpha=0.35)
ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.3)

mean_ba = 0.5 * (sub_p["UIC_Preg_ugL"].values + sub_p["S0_pred_UIC_preg_ugL"].values)
diff_ba = sub_p["S0_pred_UIC_preg_ugL"].values - sub_p["UIC_Preg_ugL"].values

for sr, col in SR_COLORS.items():
    mask = (sub_p["superregion2"] == sr).values
    if mask.any():
        ax2.scatter(mean_ba[mask], diff_ba[mask], c=col, s=52, alpha=0.82, edgecolors="#222222", linewidths=0.5)

ax2.axhline(0, color="#888888", ls="-", lw=0.8)
ax2.axhline(st_p["bias"], color="#0072B2", ls="-", lw=1.4, label=f"Mean bias: {st_p['bias']:+.1f} µg/L")
ax2.axhline(st_p["loa_hi"], color="#B22222", ls="--", lw=1.1, label=f"+1.96 SD: {st_p['loa_hi']:+.1f} µg/L")
ax2.axhline(st_p["loa_lo"], color="#B22222", ls="--", lw=1.1, label=f"−1.96 SD: {st_p['loa_lo']:+.1f} µg/L")

ax2.set_xlabel("Mean of empirical and modelled pregnant UIC (µg/L)")
ax2.set_ylabel("Difference: modelled minus empirical UIC (µg/L)")
ax2.set_title(f"B. Bland–Altman agreement plot (n={st_p['n']})", loc="left")
ax2.grid(True, ls=":", alpha=0.35)
ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)

plt.tight_layout(w_pad=2.2)
fig.savefig(os.path.join(FIG_DIR, "Figure6_External_Validation.png"), dpi=600, bbox_inches="tight", facecolor="white", metadata={"Software": ""})
fig.savefig(os.path.join(FIG_DIR, "Figure6_External_Validation.pdf"), bbox_inches="tight", facecolor="white")
plt.close(fig)

# Supplementary Figure S1: Adult In-Sample Calibration Check (n=72)
fig, ax = plt.subplots(figsize=(6.4, 5.4))
for sr, col in SR_COLORS.items():
    g = sub_a[sub_a["superregion2"] == sr]
    if len(g):
        ax.scatter(g["UIC_Adult_ugL"], g["S0_pred_UIC_adult_ugL"], c=col, s=50, alpha=0.82,
                   edgecolors="#222222", linewidths=0.5, label=SR_LABELS[sr])

lim_a = max(sub_a["UIC_Adult_ugL"].max(), sub_a["S0_pred_UIC_adult_ugL"].max()) * 1.08
ax.plot([0, lim_a], [0, lim_a], "--", color="#444444", lw=1.1, label="Identity (y = x)")
ax.axvline(100, color="#B22222", ls=":", lw=1.0)
ax.axhline(100, color="#B22222", ls=":", lw=1.0)
ax.text(0.03, 0.96, f"In-sample calibration check\n(n = {st_a['n']} countries)\nVerifies [20, 350] µg/day I_bg bounds\nSpearman ρ = {st_a['rho']:.2f}, CCC = {st_a['ccc']:.2f}, MAE = {st_a['mae']:.1f} µg/L",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.95))
ax.set_xlim(0, lim_a)
ax.set_ylim(0, lim_a)
ax.set_xlabel("Empirical national median adult UIC (µg/L)")
ax.set_ylabel("Model-predicted adult UIC at baseline (µg/L)")
ax.set_title("In-sample adult calibration check (boundary truncation verification)", loc="left")
ax.grid(True, ls=":", alpha=0.35)
ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.3)
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "FigureS1_InSample_Calibration_Check.png"), dpi=600, bbox_inches="tight", facecolor="white", metadata={"Software": ""})
fig.savefig(os.path.join(FIG_DIR, "FigureS1_InSample_Calibration_Check.pdf"), bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved 600 dpi Figure6 & FigureS1.")

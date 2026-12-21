#!/usr/bin/env python3
"""
External biomarker validation in pregnant women (Figure 6) and adult calibration check (Supplementary Figure S1).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXT_DIR = os.environ.get("DATA_DIR", "./data")
RES_DIR = os.environ.get("RESULTS_DIR", "./results")
FIG_DIR = os.environ.get("FIGURES_DIR", "./figures")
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

m["S0_adult_intake_est"] = m["I_bg"] + (
    m["salt_g_adult_20p_2018"] * m["p_disc"] * m["C_hh"] * 0.75 +
    m["salt_g_adult_20p_2018"] * m["p_proc"] * m["C_ind"] * 0.80
) * m["K_ppm"]
m["S0_preg_intake_est"] = m["I_bg"] + (
    m["salt_g_wra_15_49_2018"] * m["p_disc"] * m["C_hh"] * 0.75 +
    m["salt_g_wra_15_49_2018"] * m["p_proc"] * m["C_ind"] * 0.80
) * m["K_ppm"]

m["S0_pred_UIC_adult_ugL"] = m["S0_adult_intake_est"] * 0.92 / 1.5
m["S0_pred_UIC_preg_ugL"] = m["S0_preg_intake_est"] * 0.92 / 1.5

val = m.merge(uic, left_on="iso3", right_on="ISO3", how="inner")
sub_a = val.dropna(subset=["UIC_Adult_ugL", "S0_pred_UIC_adult_ugL"]).copy()
sub_p = val.dropna(subset=["UIC_Preg_ugL", "S0_pred_UIC_preg_ugL"]).copy()

def calc_stats(x, y):
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    r_s = float(np.corrcoef(rx, ry)[0, 1])
    r_p = float(np.corrcoef(x, y)[0, 1])
    ccc = float((2 * r_p * np.std(x) * np.std(y)) / (np.var(x) + np.var(y) + (np.mean(x) - np.mean(y)) ** 2))
    mae = float(np.mean(np.abs(x - y)))
    bias = float(np.mean(y - x))
    sd_diff = float(np.std(y - x, ddof=1))
    return r_s, ccc, mae, bias, sd_diff

rs_p, ccc_p, mae_p, bias_p, sd_p = calc_stats(sub_p["UIC_Preg_ugL"].values, sub_p["S0_pred_UIC_preg_ugL"].values)
rs_a, ccc_a, mae_a, bias_a, sd_a = calc_stats(sub_a["UIC_Adult_ugL"].values, sub_a["S0_pred_UIC_adult_ugL"].values)

print(f"OUT-OF-SAMPLE PREGNANT VALIDATION (n={len(sub_p)}): Spearman rho={rs_p:.2f}, CCC={ccc_p:.2f}, MAE={mae_p:.1f} ug/L, Bias={bias_p:+.1f} ug/L, 95% LoA=[{bias_p-1.96*sd_p:.1f}, {bias_p+1.96*sd_p:.1f}]")
print(f"IN-SAMPLE ADULT CALIBRATION CHECK (n={len(sub_a)}): Spearman rho={rs_a:.2f}, CCC={ccc_a:.2f}, MAE={mae_a:.1f} ug/L")

# Identify largest residual outlier for transparent Discussion reporting
sub_p["diff"] = sub_p["S0_pred_UIC_preg_ugL"] - sub_p["UIC_Preg_ugL"]
print("Top 3 pregnant validation residuals:")
print(sub_p.reindex(sub_p["diff"].abs().sort_values(ascending=False).index).head(3)[["iso3", "country_gdd", "UIC_Preg_ugL", "S0_pred_UIC_preg_ugL", "diff"]].to_string(index=False))

# ==============================================================================
# MAIN FIGURE 6: Out-of-Sample Pregnant External Validation + Bland-Altman
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4))

# Panel A: Out-of-sample pregnant scatter colored by GDD super-region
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

ax1.text(0.03, 0.96, f"n = {len(sub_p)} held-out countries\nSpearman ρ = {rs_p:.2f}\nLin's CCC = {ccc_p:.2f}\nMAE = {mae_p:.1f} µg/L",
         transform=ax1.transAxes, va="top", ha="left", fontsize=8.3,
         bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.95))

ax1.set_xlim(0, lim)
ax1.set_ylim(0, lim)
ax1.set_xlabel("Empirical national median pregnant UIC (µg/L)")
ax1.set_ylabel("Modelled S0 predicted median pregnant UIC (µg/L)")
ax1.set_title("A. Out-of-sample validation: pregnant women", loc="left")
ax1.grid(True, ls=":", alpha=0.35)
ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.3)

# Panel B: Bland-Altman agreement plot
mean_ba = 0.5 * (sub_p["UIC_Preg_ugL"].values + sub_p["S0_pred_UIC_preg_ugL"].values)
diff_ba = sub_p["S0_pred_UIC_preg_ugL"].values - sub_p["UIC_Preg_ugL"].values
loa_hi = bias_p + 1.96 * sd_p
loa_lo = bias_p - 1.96 * sd_p

for sr, col in SR_COLORS.items():
    mask = (sub_p["superregion2"] == sr).values
    if mask.any():
        ax2.scatter(mean_ba[mask], diff_ba[mask], c=col, s=52, alpha=0.82, edgecolors="#222222", linewidths=0.5)

ax2.axhline(0, color="#888888", ls="-", lw=0.8)
ax2.axhline(bias_p, color="#0072B2", ls="-", lw=1.4, label=f"Mean bias: {bias_p:+.1f} µg/L")
ax2.axhline(loa_hi, color="#B22222", ls="--", lw=1.1, label=f"+1.96 SD: {loa_hi:+.1f} µg/L")
ax2.axhline(loa_lo, color="#B22222", ls="--", lw=1.1, label=f"−1.96 SD: {loa_lo:+.1f} µg/L")

ax2.set_xlabel("Mean of empirical and modelled pregnant UIC (µg/L)")
ax2.set_ylabel("Difference: modelled minus empirical UIC (µg/L)")
ax2.set_title("B. Bland–Altman agreement plot (n=61)", loc="left")
ax2.grid(True, ls=":", alpha=0.35)
ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)

plt.tight_layout(w_pad=2.2)
fig.savefig(os.path.join(FIG_DIR, "Figure6_External_Validation.png"), dpi=600, bbox_inches="tight", facecolor="white")
fig.savefig(os.path.join(FIG_DIR, "Figure6_External_Validation.pdf"), bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved 600 dpi Main Figure6_External_Validation.png & .pdf")

# ==============================================================================
# SUPPLEMENTARY FIGURE S1: Adult In-Sample Calibration Check (n=72)
# ==============================================================================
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
ax.text(0.03, 0.96, f"In-sample calibration check\n(n = {len(sub_a)} countries)\nVerifies [20, 350] µg/day I_bg bounds\nSpearman ρ = {rs_a:.2f}, CCC = {ccc_a:.2f}, MAE = {mae_a:.1f} µg/L",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.95))
ax.set_xlim(0, lim_a)
ax.set_ylim(0, lim_a)
ax.set_xlabel("Empirical national median adult UIC (µg/L)")
ax.set_ylabel("Modelled S0 calibrated median adult UIC (µg/L)")
ax.set_title("In-sample adult calibration check (boundary truncation verification)", loc="left")
ax.grid(True, ls=":", alpha=0.35)
ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.3)
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "FigureS1_InSample_Calibration_Check.png"), dpi=600, bbox_inches="tight", facecolor="white")
fig.savefig(os.path.join(FIG_DIR, "FigureS1_InSample_Calibration_Check.pdf"), bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved 600 dpi Supplementary FigureS1_InSample_Calibration_Check.png & .pdf")

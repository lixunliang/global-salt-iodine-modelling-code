#!/usr/bin/env python3
"""
Figure generation script for Figures 1-5 (600 dpi PNG and vector PDF).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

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
    "legend.fontsize": 8.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

m = pd.read_csv(os.path.join(RES_DIR, "country_level_s0_to_s6_and_s6_opt_ppm.csv"))
t1 = pd.read_csv(os.path.join(RES_DIR, "table1_scenarios_s0_to_s6_global.csv"))
t1_ui = pd.read_csv(os.path.join(RES_DIR, "table1_scenarios_s0_to_s6_with_95UI.csv"))
t2 = pd.read_csv(os.path.join(RES_DIR, "table2_policy_action_zones_185cnty.csv"))

SR_COLORS = {
    "Asia": "#0072B2",
    "SAARC": "#D55E00",
    "HIC": "#009E73",
    "SSA": "#CC79A7",
    "LAC": "#E69F00",
    "MENA": "#56B4E9",
    "FSU": "#7F7F7F",
}
SR_LABELS = {
    "Asia": "East & Southeast Asia",
    "SAARC": "South Asia",
    "HIC": "High-income",
    "SSA": "Sub-Saharan Africa",
    "LAC": "Latin America & Caribbean",
    "MENA": "Middle East & North Africa",
    "FSU": "Central & Eastern Europe / Central Asia",
}
ZONE_COLORS = {
    "Zone 1: Maintain & Monitor": "#2CA02C",
    "Zone 2: Scale Up Household Coverage & Compliance": "#FF7F0E",
    "Zone 3: Increase Statutory Iodisation Concentration (ppm)": "#1F77B4",
    "Zone 4: Expand Legislation to Processed-Food Salt & LSSS": "#D62728",
}
ZONE_SHORT = {
    "Zone 1: Maintain & Monitor": "Zone 1: Maintain & monitor",
    "Zone 2: Scale Up Household Coverage & Compliance": "Zone 2: Scale up coverage",
    "Zone 3: Increase Statutory Iodisation Concentration (ppm)": "Zone 3: Increase statutory ppm",
    "Zone 4: Expand Legislation to Processed-Food Salt & LSSS": "Zone 4: Expand legislation (processed & LSSS)",
}

def save_fig(fig, stem):
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved 600 dpi PNG + PDF: {stem}")

# ==============================================================================
# FIGURE 1: Baseline Adult Salt Intake & Statutory Iodisation Landscape
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1.08, 1.0]})

top25 = m.sort_values("pop_total_k_2024", ascending=False).head(25).sort_values("salt_g_adult_20p_2018", ascending=True)
colors_25 = [SR_COLORS.get(r, "#888888") for r in top25["superregion2"]]
y_pos = np.arange(len(top25))
ax1.barh(y_pos, top25["salt_g_adult_20p_2018"], color=colors_25, height=0.72, alpha=0.90)
ax1.axvline(5.0, color="#B22222", ls="--", lw=1.2, label="WHO target (5.0 g/day)")
for y, v in zip(y_pos, top25["salt_g_adult_20p_2018"]):
    ax1.text(v + 0.14, y, f"{v:.1f}", va="center", ha="left", fontsize=7.6, color="#222222")
ax1.set_yticks(y_pos)
ax1.set_yticklabels(top25["country_gdd"], fontsize=8.2)
ax1.set_xlim(0, 12.2)
ax1.set_xlabel("Mean adult (≥20 years) salt intake (g/day)")
ax1.set_title("A. Adult salt intake in the 25 most populous countries", loc="left")
ax1.grid(axis="x", ls=":", alpha=0.4)
ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

# Panel B: Adult salt intake vs statutory iodisation concentration (185 countries)
sizes = np.clip(np.sqrt(m["pop_total_k_2024"].fillna(1000) / 1000.0) * 16.0, 14, 520)
for sr, col in SR_COLORS.items():
    sub = m[m["superregion2"] == sr]
    sz = np.clip(np.sqrt(sub["pop_total_k_2024"].fillna(1000) / 1000.0) * 16.0, 14, 520)
    ax2.scatter(sub["salt_g_adult_20p_2018"], sub["K_ppm"], s=sz, c=col, alpha=0.72,
                edgecolors="#222222", linewidths=0.5, label=SR_LABELS[sr])

ax2.axvline(5.0, color="#B22222", ls="--", lw=1.1)
ax2.axhspan(15, 40, color="#009E73", alpha=0.07, zorder=0)
ax2.text(16.6, 27.5, "WHO 2014\n15–40 ppm\n(5–10 g/d)", fontsize=7.5, color="#006644", ha="right", va="center")

# Label key countries cleanly without overlap
label_offsets = {
    "CHN": (0.4, -7.5), "IND": (0.4, -6.5), "USA": (0.4, 3.0), "GBR": (0.4, 4.0),
    "BRA": (-0.6, 7.0), "NGA": (0.4, 4.5), "PAK": (0.4, 5.0), "LAO": (-1.1, 6.5),
    "BGD": (0.3, 5.5), "DEU": (0.4, -5.0),
}
for iso, (dx, dy) in label_offsets.items():
    row = m[m["iso3"] == iso]
    if len(row):
        x0 = float(row["salt_g_adult_20p_2018"].iloc[0])
        y0 = float(row["K_ppm"].iloc[0])
        ax2.annotate(iso, xy=(x0, y0), xytext=(x0 + dx, y0 + dy),
                     fontsize=7.6, fontweight="bold", color="#222222",
                     arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6))

ax2.set_xlim(1.0, 18.2)
ax2.set_ylim(-5, 112)  # Prevents clipping of 100 ppm countries
ax2.set_xlabel("Mean adult (≥20 years) salt intake (g/day)")
ax2.set_ylabel("Statutory salt iodisation concentration (ppm)")
ax2.set_title("B. Adult salt intake vs statutory iodisation standard (n=185)", loc="left")
ax2.grid(True, ls=":", alpha=0.35)
ax2.legend(loc="upper right", ncol=1, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92,
           markerscale=0.65)

plt.tight_layout(w_pad=2.2)
save_fig(fig, "Figure1_Global_Baseline_Salt_Iodisation")

# ==============================================================================
# FIGURE 2: Global Counterfactual Scenarios (with 95% UI) & Top 15 Countries
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.12, 1.0]})

sc_plot = [
    ("S0_Baseline", "S0\nBaseline"),
    ("S1_Proportional_Minus30pct", "S1\n−30% prop."),
    ("S2_WHO_5g_Target", "S2\nWHO <5 g/d"),
    ("S3_Household_First_Minus30pct", "S3\nHH-first"),
    ("S4_Industrial_First_Minus30pct", "S4\nInd-first"),
    ("S5a_LSSS_HH_50pct", "S5a\nHH LSSS\n(50% iod.)"),
    ("S5b_LSSS_Full_50pct", "S5b\nFull LSSS\n(50% iod.)"),
    ("S6_WHO5g_Plus_OptimisedIodisation", "S6\nWHO <5 g/d\n+ Optimised"),
]

t1_m = t1.merge(t1_ui, on="Scenario").set_index("Scenario")
x = np.arange(len(sc_plot))
w = 0.36

adu_pt = [t1_m.loc[k, "Adult_Inad_Pct"] for k, _ in sc_plot]
adu_lo = [max(0.0, t1_m.loc[k, "Adult_Inad_Pct"] - t1_m.loc[k, "Adult_Inad_Pct_lo"]) for k, _ in sc_plot]
adu_hi = [max(0.0, t1_m.loc[k, "Adult_Inad_Pct_hi"] - t1_m.loc[k, "Adult_Inad_Pct"]) for k, _ in sc_plot]

prg_pt = [t1_m.loc[k, "Pregnant_Inad_Pct"] for k, _ in sc_plot]
prg_lo = [max(0.0, t1_m.loc[k, "Pregnant_Inad_Pct"] - t1_m.loc[k, "Pregnant_Inad_Pct_lo"]) for k, _ in sc_plot]
prg_hi = [max(0.0, t1_m.loc[k, "Pregnant_Inad_Pct_hi"] - t1_m.loc[k, "Pregnant_Inad_Pct"]) for k, _ in sc_plot]

b1 = ax1.bar(x - w/2, adu_pt, width=w, color="#0072B2", alpha=0.90, label="Adults (<95 µg/day)")
b2 = ax1.bar(x + w/2, prg_pt, width=w, color="#D55E00", alpha=0.90, label="Pregnant women (<160 µg/day)")
ax1.errorbar(x - w/2, adu_pt, yerr=[adu_lo, adu_hi], fmt="none", ecolor="#111111", elinewidth=1.0, capsize=2.5)
ax1.errorbar(x + w/2, prg_pt, yerr=[prg_lo, prg_hi], fmt="none", ecolor="#111111", elinewidth=1.0, capsize=2.5)

for i in range(len(sc_plot)):
    ax1.text(x[i] - w/2, adu_pt[i] + adu_hi[i] + 0.9, f"{adu_pt[i]:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#004C77", fontweight="bold")
    ax1.text(x[i] + w/2, prg_pt[i] + prg_hi[i] + 0.9, f"{prg_pt[i]:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#8F3C00", fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels([lbl for _, lbl in sc_plot], fontsize=7.8)
ax1.set_ylim(0, 49.5)
ax1.set_ylabel("Global prevalence of inadequate iodine intake (%)")
ax1.set_title("A. Global inadequacy across policy scenarios (with 95% UI)", loc="left")
ax1.grid(axis="y", ls=":", alpha=0.4)
ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

# Panel B: Top 15 countries by added inadequate pregnant women (S2 - S0)
m["delta_preg_m"] = (m["S2_WHO_5g_Target_inad_preg_pct"] - m["S0_Baseline_inad_preg_pct"]) / 100.0 * m["pregnant_k_2024"] / 1000.0
top15 = m.sort_values("delta_preg_m", ascending=False).head(15).sort_values("delta_preg_m", ascending=True)
y15 = np.arange(len(top15))
zcols15 = [ZONE_COLORS[z] for z in top15["Policy_Action_Zone"]]
ax2.barh(y15, top15["delta_preg_m"], color=zcols15, height=0.72, alpha=0.90)
for y, v in zip(y15, top15["delta_preg_m"]):
    ax2.text(v + 0.03, y, f"+{v:.2f}M", va="center", ha="left", fontsize=7.8, color="#222222")
ax2.set_yticks(y15)
ax2.set_yticklabels(top15["country_gdd"].replace({"Democratic Republic of the Congo": "DR Congo"}), fontsize=8.4)
ax2.set_xlim(0, 1.98)
ax2.set_xlabel("Additional inadequate pregnant women under WHO <5 g/day (millions)")
ax2.set_title("B. Top 15 countries by additional maternal inadequacy (S2 vs S0)", loc="left")
ax2.grid(axis="x", ls=":", alpha=0.4)
z_handles = [Patch(facecolor=ZONE_COLORS[k], label=ZONE_SHORT[k]) for k in ZONE_COLORS]
ax2.legend(handles=z_handles, loc="lower right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92)

plt.tight_layout(w_pad=2.2)
save_fig(fig, "Figure2_Global_Counterfactual_Scenarios")

# ==============================================================================

# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Panel A: Dual-axis side-by-side diverging horizontal bars (NO TRUNCATION!)
sc_div = [
    ("S6_WHO5g_Plus_OptimisedIodisation", "S6: WHO <5 g/d + Optimised"),
    ("S5b_LSSS_Full_50pct", "S5b: Full LSSS (50% iodised)"),
    ("S5a_LSSS_HH_50pct", "S5a: HH-only LSSS (50% iodised)"),
    ("S4_Industrial_First_Minus30pct", "S4: Industrial-first −30%"),
    ("S3_Household_First_Minus30pct", "S3: Household-first −30%"),
    ("S2_WHO_5g_Target", "S2: WHO <5 g/d (unadjusted)"),
    ("S1_Proportional_Minus30pct", "S1: Proportional −30%"),
    ("S0_Baseline", "S0: Baseline"),
]
y_d = np.arange(len(sc_div))
prg_vals = [float(t1_m.loc[k, "Pregnant_Inad_Pct"]) for k, _ in sc_div]
exc_vals = [float(t1_m.loc[k, "Adult_Excess_600_Pct"]) for k, _ in sc_div]

# Map left axis [-46, 0] for Pregnant Inadequacy (%) and right axis [0, 4.6] scaled x10 -> [0, 46]
SCALE_EX = 10.0  # 1% excess = 10 units on x-axis -> 4.0% = +40, strictly proportional!
ax1.barh(y_d, [-v for v in prg_vals], height=0.62, color="#D55E00", alpha=0.88, label="Pregnant inadequacy (<160 µg/day)")
ax1.barh(y_d, [v * SCALE_EX for v in exc_vals], height=0.62, color="#009E73", alpha=0.88, label="Adult excess (>600 µg/day)")
ax1.axvline(0, color="#222222", lw=1.0)

for y, pv, ev in zip(y_d, prg_vals, exc_vals):
    ax1.text(-pv - 0.9, y, f"{pv:.1f}%", va="center", ha="right", fontsize=8.0, fontweight="bold", color="#8F3C00")
    ax1.text(ev * SCALE_EX + 0.9, y, f"{ev:.2f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#006644")

ax1.set_yticks(y_d)
ax1.set_yticklabels([lbl for _, lbl in sc_div], fontsize=8.4)
ax1.set_xlim(-46, 42)
ax1.set_xticks([-40, -30, -20, -10, 0, 10, 20, 30, 40])
ax1.set_xticklabels(["40%", "30%", "20%", "10%", "0%", "1.0%", "2.0%", "3.0%", "4.0%"])
ax1.set_xlabel("← Pregnant inadequacy (%)        |        Adult excess >600 µg/day (%) →")
ax1.set_title("A. Deficiency–excess trade-off across all scenarios (S0–S6)", loc="left")
ax1.grid(axis="x", ls=":", alpha=0.35)
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)

# Panel B: LSSS iodisation coverage sensitivity curve (0% to 100% strictly!)
import math
def _ginc(a, x):
    if x <= 0.0: return 0.0
    if x < a + 1.0:
        ap, term, tot = a, 1.0/a, 1.0/a
        for _ in range(300):
            ap += 1.0; term *= x/ap; tot += term
            if abs(term) < abs(tot)*1e-13: break
        return min(1.0, max(0.0, tot * math.exp(-x + a*math.log(x) - math.lgamma(a))))
    b, c, d = x + 1.0 - a, 1e30, 1.0/(x + 1.0 - a)
    h = d
    for i in range(1, 300):
        an = -i*(i-a); b += 2.0
        d = an*d + b
        if abs(d) < 1e-30: d = 1e-30
        c = b + an/c
        if abs(c) < 1e-30: c = 1e-30
        d = 1.0/d; dl = d*c; h *= dl
        if abs(dl - 1.0) < 1e-13: break
    return min(1.0, max(0.0, 1.0 - math.exp(-x + a*math.log(x) - math.lgamma(a))*h))

def calc_glob_preg(lsss_hh, lsss_ind):
    iw = m["I_bg"].values + (
        m["salt_g_wra_15_49_2018"].values * m["p_disc"].values * m["C_hh"].values * 0.75 * lsss_hh +
        m["salt_g_wra_15_49_2018"].values * m["p_proc"].values * m["C_ind"].values * 0.80 * lsss_ind
    ) * m["K_ppm"].values
    k = 1.0 / 0.16
    p = np.array([_ginc(k, 160.0 * k / max(float(mu), 1e-6)) for mu in iw])
    w_p = m["pregnant_k_2024"].fillna(0).values
    return float(np.sum(w_p * p) / np.sum(w_p) * 100.0)

cov_grid = np.linspace(0, 100, 21)
curve_hh = [calc_glob_preg(c/100.0, 1.0) for c in cov_grid]
curve_full = [calc_glob_preg(c/100.0, c/100.0) for c in cov_grid]

ax2.plot(cov_grid, curve_hh, color="#0072B2", lw=2.3, marker="o", ms=4.5, label="Household-only LSSS (WHO 2025 primary scope)")
ax2.plot(cov_grid, curve_full, color="#D55E00", lw=2.3, ls="--", marker="s", ms=4.2, label="Full household + processed LSSS (upper bound)")
ax2.axhline(float(t1_m.loc["S0_Baseline", "Pregnant_Inad_Pct"]), color="#555555", ls=":", lw=1.1, label="S0 baseline (21.2%)")

# Annotate 50% points cleanly
p50_hh = calc_glob_preg(0.5, 1.0)
p50_full = calc_glob_preg(0.5, 0.5)
ax2.scatter([50, 50], [p50_hh, p50_full], color=["#0072B2", "#D55E00"], s=65, zorder=5, edgecolors="white", lw=1.2)
ax2.annotate(f"S5a: {p50_hh:.1f}%", xy=(50, p50_hh), xytext=(33, p50_hh - 4.2), fontsize=8.0, fontweight="bold", color="#004C77",
             arrowprops=dict(arrowstyle="->", color="#0072B2", lw=0.9))
ax2.annotate(f"S5b: {p50_full:.1f}%", xy=(50, p50_full), xytext=(58, p50_full + 3.2), fontsize=8.0, fontweight="bold", color="#8F3C00",
             arrowprops=dict(arrowstyle="->", color="#D55E00", lw=0.9))

ax2.set_xlim(0, 100)  # Strictly 0-100%, no 110% overhang!
ax2.set_xticks([0, 20, 40, 60, 80, 100])
ax2.set_ylim(18, 64)
ax2.set_xlabel("Proportion of lower-sodium salt substitutes (LSSS) that are iodised (%)")
ax2.set_ylabel("Global pregnant iodine inadequacy (%)")
ax2.set_title("B. Sensitivity of maternal inadequacy to LSSS iodisation coverage", loc="left")
ax2.grid(True, ls=":", alpha=0.4)
ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

plt.tight_layout(w_pad=2.2)
save_fig(fig, "Figure3_Tradeoff_and_LSSS_Sensitivity")

# ==============================================================================
# FIGURE 4: Delivery-Channel Asymmetry (S3 vs S4) & Major-Country Trajectories
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.05, 1.0]})

for sr, col in SR_COLORS.items():
    sub = m[m["superregion2"] == sr]
    sz = np.clip(np.sqrt(sub["pregnant_k_2024"].fillna(10) / 10.0) * 14.0, 18, 380)
    ax1.scatter(sub["p_disc"] * 100.0, sub["S3_minus_S4_preg_pp"], s=sz, c=col, alpha=0.76,
                edgecolors="#222222", linewidths=0.5, label=SR_LABELS[sr])

ax1.axhline(0, color="#333333", ls="--", lw=1.0)
for iso, (dx, dy) in [("CAN", (6.5, 1.5)), ("LBN", (-13, 2.0)), ("MMR", (-14, -2.5)),
                      ("PAK", (-12, 2.8)), ("USA", (4, 2.5)), ("CHN", (-11, 4.8)),
                      ("BGD", (5.5, 4.2)), ("BRA", (-8, -3.2)), ("IND", (-10, -3.2))]:
    row = m[m["iso3"] == iso]
    if len(row):
        x0 = float(row["p_disc"].iloc[0] * 100.0)
        y0 = float(row["S3_minus_S4_preg_pp"].iloc[0])
        ax1.annotate(iso, xy=(x0, y0), xytext=(x0 + dx, y0 + dy), fontsize=7.8, fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6))

ax1.set_xlim(4, 92)
ax1.set_ylim(-6.5, 37.5)
ax1.set_xlabel("Discretionary (household) share of total dietary salt (%)")
ax1.set_ylabel("Excess maternal inadequacy: S3 (HH-first) minus S4 (Ind-first) (pp)")
ax1.set_title("A. Delivery-channel asymmetry across 185 countries", loc="left")
ax1.grid(True, ls=":", alpha=0.35)
ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.2, markerscale=0.62)

maj = ["CHN", "IND", "PAK", "BGD", "ETH", "USA", "GBR", "DEU", "BRA", "NGA"]
sub_maj = m[m["iso3"].isin(maj)].set_index("iso3").loc[maj]
xm = np.arange(len(maj))
wm = 0.26
ax2.bar(xm - wm, sub_maj["S0_Baseline_inad_preg_pct"], width=wm, color="#4E79A7", label="S0: Baseline")
ax2.bar(xm, sub_maj["S2_WHO_5g_Target_inad_preg_pct"], width=wm, color="#E15759", label="S2: WHO <5 g/day (unadjusted)")
ax2.bar(xm + wm, sub_maj["S6_WHO5g_Plus_OptimisedIodisation_inad_preg_pct"], width=wm, color="#59A14F", label="S6: WHO <5 g/day + Optimised")

ax2.set_xticks(xm)
ax2.set_xticklabels(maj, fontsize=8.5, fontweight="bold")
ax2.set_ylim(0, 108)
ax2.set_ylabel("Modelled pregnant iodine inadequacy (%)")
ax2.set_title("B. Maternal inadequacy across 10 major countries (S0 vs S2 vs S6)", loc="left")
ax2.grid(axis="y", ls=":", alpha=0.4)
ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)

plt.tight_layout(w_pad=2.2)
save_fig(fig, "Figure4_Delivery_Channel_Asymmetry")

# ==============================================================================
# FIGURE 5: 4 Policy Action Zones (Ordered 1->2->3->4) & Current vs Optimised ppm
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.0, 1.05]})

z_order = [
    "Zone 1: Maintain & Monitor",
    "Zone 2: Scale Up Household Coverage & Compliance",
    "Zone 3: Increase Statutory Iodisation Concentration (ppm)",
    "Zone 4: Expand Legislation to Processed-Food Salt & LSSS",
]
t2_ord = t2.set_index("Policy_Action_Zone").loc[z_order].reset_index()
# Plot top-to-bottom as Zone 1 -> Zone 2 -> Zone 3 -> Zone 4
yz = np.arange(len(z_order))[::-1]
pop_b = t2_ord["Total_Pop_M"].values / 1000.0
z_cols = [ZONE_COLORS[z] for z in t2_ord["Policy_Action_Zone"]]
ax1.barh(yz, pop_b, color=z_cols, height=0.58, alpha=0.90)

for y, (_, row) in zip(yz, t2_ord.iterrows()):
    pb = row["Total_Pop_M"] / 1000.0
    nc = int(row["N_Countries"])
    ax1.text(pb + 0.08, y, f"{pb:.2f}B ({nc} countries)", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#222222")

ax1.set_yticks(yz)
ax1.set_yticklabels([
    "Zone 1:\nMaintain & monitor",
    "Zone 2:\nScale up coverage",
    "Zone 3:\nIncrease statutory ppm",
    "Zone 4:\nExpand legislation\n(processed & LSSS)",
], fontsize=8.6)
ax1.set_xlim(0, 4.65)
ax1.set_xlabel("Total 2024 population (billions)")
ax1.set_title("A. Global population by Policy Action Zone (n=185)", loc="left")
ax1.grid(axis="x", ls=":", alpha=0.4)

# Panel B: Current vs S6 Optimised statutory ppm with explicit 4-Zone color legend
for z in z_order:
    sub = m[m["Policy_Action_Zone"] == z]
    sz = np.clip(np.sqrt(sub["pregnant_k_2024"].fillna(10) / 10.0) * 14.0, 18, 360)
    ax2.scatter(sub["K_ppm"], sub["S6_Optimal_ppm"], s=sz, c=ZONE_COLORS[z], alpha=0.78,
                edgecolors="#222222", linewidths=0.5, label=ZONE_SHORT[z])

ax2.plot([0, 105], [0, 105], "--", color="#555555", lw=1.0, label="No change (y = x)")
for iso, (dx, dy) in [("DEU", (-9, 13)), ("CHN", (0, 15)), ("PAK", (11, 10)),
                      ("IND", (5, -8)), ("USA", (-12, -10)), ("GBR", (6, 7)), ("BRA", (4, -8))]:
    row = m[m["iso3"] == iso]
    if len(row):
        x0, y0 = float(row["K_ppm"].iloc[0]), float(row["S6_Optimal_ppm"].iloc[0])
        ax2.annotate(iso, xy=(x0, y0), xytext=(x0 + dx, y0 + dy), fontsize=7.8, fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6))

ax2.set_xlim(-4, 108)
ax2.set_ylim(-4, 108)
ax2.set_xlabel("Current statutory salt iodisation standard (ppm)")
ax2.set_ylabel("Modelled optimised S6 iodisation standard (ppm)")
ax2.set_title("B. Current vs optimised iodisation standards under WHO <5 g/day", loc="left")
ax2.grid(True, ls=":", alpha=0.35)
ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.4, markerscale=0.68)

plt.tight_layout(w_pad=2.2)
save_fig(fig, "Figure5_Policy_Action_Zones_and_Optimal_ppm")
print("All Figures 1–5 generated successfully at 600 dpi!")

# Global Salt Reduction and Salt Iodisation Policy Modelling (185 Countries)

Fully reproducible Python analysis pipeline and harmonised public-database input files accompanying:

> Li X, Zhao W, Wang L, Jiang C, Wang D, Yuan L. **Impact of achieving WHO salt reduction targets on iodine adequacy and implications for salt iodisation policies in 185 countries and territories: global modelling study.**

## Repository Structure

- `data/` — All 6 harmonised country-level public-database input files required to reproduce every estimate from scratch:
  - `master_185cnty_merged_dataset.csv` (GDD 2018 sodium/iodine, UNICEF household coverage, GFDx summary, UN WPP 2024 births)
  - `un_wpp2024_adult20p_2024.csv` (UN WPP 2024 country-specific adult ≥20y population shares)
  - `un_wpp2024_countries_2018_2025.csv` (UN WPP 2024 ISO3/location reference table)
  - `gfdx_salt_iodine_compound_20240722.csv` (GFDx 2024 statutory standards & processed-food legislation scope)
  - `global_salt_source_shares.csv` (Bhat et al. 2020 discretionary salt source shares)
  - `ign_who_uic_2009_2024.csv` (Andersson et al. 2026 national UIC surveys for adults, SAC, and pregnant women)
- `scripts/01_counterfactual_scenarios.py` — Counterfactual scenarios S0–S6, Policy Action Zones 1–4.
- `scripts/02_uncertainty_and_sensitivity.py` — 1,000-draw Monte Carlo 95% UIs, SA1–SA12 (including industrial coverage sensitivity SA12), and calibration-source stratification.
- `scripts/03_external_validation.py` — Out-of-sample pregnant UIC validation (n=61), calibration slope/intercept, <150 µg/L confusion matrix, 1.8 L/day urine volume sensitivity, and naive adult UIC benchmark.
- `scripts/04_generate_figures.py` — 600 dpi publication figures (Main Figs 1–5 and Supplementary Figs S2–S3).

## Quick Reproduction

```bash
python3 scripts/01_counterfactual_scenarios.py
python3 scripts/02_uncertainty_and_sensitivity.py
python3 scripts/03_external_validation.py
python3 scripts/04_generate_figures.py
```

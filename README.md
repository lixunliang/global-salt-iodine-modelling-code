# Global Salt Reduction, Lower-Sodium Salt Substitutes, and Iodine Adequacy Modelling

Analysis and figure generation code for:

**Impact of achieving WHO salt reduction targets on iodine adequacy and implications for salt iodisation policies in 185 countries and territories: global modelling study**

## Repository Structure

```
.
├── scripts/
│   ├── 01_counterfactual_scenarios.py      # Counterfactual policy modelling (S0–S6) across 185 countries
│   ├── 02_uncertainty_and_sensitivity.py   # 1,000-draw Monte Carlo 95% UIs and sensitivity analyses (SA1–SA9)
│   ├── 03_generate_figures.py              # Main figures (Figures 1–5)
│   └── 04_external_validation.py           # Out-of-sample pregnant validation (Figure 6) and calibration check (Fig S1)
├── requirements.txt
├── LICENSE
└── README.md
```

## Requirements

- Python 3.9+
- Dependencies listed in `requirements.txt` (`numpy`, `pandas`, `scipy`, `matplotlib`)

```bash
pip install -r requirements.txt
```

## Usage

Place the publicly available harmonised input datasets (Global Dietary Database 2018, Global Fortification Data Exchange 2024, UNICEF Global Databases 2024, WHO/IGN Global Scorecard 2026, UN World Population Prospects 2024, and Bhat et al. 2020 salt-source shares) in `./data` (or configure paths via `DATA_DIR`, `INPUT_DIR`, `RESULTS_DIR`, and `FIGURES_DIR` environment variables), then run:

```bash
python3 scripts/01_counterfactual_scenarios.py
python3 scripts/02_uncertainty_and_sensitivity.py
python3 scripts/03_generate_figures.py
python3 scripts/04_external_validation.py
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

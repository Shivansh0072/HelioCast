# HelioCast

**Solar Flare & Geomagnetic Storm Forecasting with Rigorous Time-Series Evaluation**

HelioCast predicts whether a strong geomagnetic storm (high Kp index) will occur within the **next 24 hours** using real space-weather and solar-wind data from NASA and NOAA.

> **Why this project matters:** Strong solar storms can disrupt GPS, radio communications, satellites, and power grids—yet they are rare. Naive ML pipelines often inflate results by using **plain accuracy** and **random train/test splits** (which leak future information). HelioCast directly compares **random vs. strict time-based splits** and evaluates with rare-event metrics (**TSS**, **Precision-Recall**).

---

## Project Goals
- Forecast geomagnetic storm intensity (next 24 hours) from hourly solar-wind & geomagnetic features.
- Evaluate models honestly using **True Skill Statistic (TSS)**, **PR-AUC**, **Precision**, and **Recall** instead of plain accuracy.
- **Core contribution:** Quantify how much performance changes between a leaky **random split** and a realistic **chronological (time-based) split**.
- Compare simple baselines, Gradient Boosting (XGBoost), and sequence models (GRU/LSTM) as the project evolves.

---

## Data Sources
- **NASA OMNIWeb** (`omniweb.gsfc.nasa.gov`): Hourly solar wind parameters (plasma speed, proton density, IMF `Bz`, etc.) and geomagnetic indices (`Kp`, `Dst`).
- **NOAA SWPC** (`swpc.noaa.gov`): X-ray flux, flare lists, and Kp index.
- *(Optional v2)* **NASA SDO** (`sdo.gsfc.nasa.gov`): Solar magnetogram images for a CNN image branch.

---

## Repository Structure
```text
HelioCast/
├── app/                # Simple interactive demo (Streamlit)
├── data/
│   ├── raw/            # Downloaded NASA/NOAA datasets (gitignored)
│   └── processed/      # Cleaned & feature-engineered data (gitignored)
├── notebooks/          # Exploration and experiment notebooks
├── results/
│   ├── figures/        # Comparison plots & evaluation charts
│   └── metrics/        # Saved JSON/CSV experiment metrics
├── src/                # Reusable data, feature, training & eval scripts
├── ROADMAP.md          # Beginner-friendly step-by-step build plan
└── requirements.txt    # Python dependencies
```

---

## Roadmap
- [x] Project setup & GitHub scaffold
- [x] Download & explore NASA OMNIWeb dataset (2014–2025, 105,192 hourly rows)
- [x] Define storm target label (`Kp >= 5` within next 24h — 8.66% positive rate)
- [x] Build honest evaluation framework (`TSS`, `HSS`, `PR-AUC`, strict time split with 25h purge gap)
- [x] Feature engineering (94 strictly causal solar-wind & physics-coupling features)
- [x] Baseline models + Gradient Boosting (XGBoost)
- [x] **Key experiment:** Random split vs. strict time-based split (TSS & PR-AUC)
- [ ] *(Stretch)* Sequence model (GRU / LSTM)
- [ ] *(Optional v2)* CNN branch on solar magnetogram images
- [ ] Build interactive Streamlit demo app

---

## Core Results: Data Leakage vs. Honest Forecasting
Same features, same XGBoost model—**only changing the train/test split** changes the apparent skill dramatically:

| Model & Split | TSS | HSS | PR-AUC | Recall | Precision | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy "No Storm" *(Time)* | 0.000 | 0.000 | 0.141 | 0.000 | 0.000 | **0.859** |
| Persistence `Kp_now >= 5` *(Time)* | 0.279 | 0.393 | 0.362 | 0.284 | 0.920 | **0.896** |
| LogReg *(Time — **Honest**)* | **0.536** | 0.310 | **0.618** | 0.846 | 0.309 | 0.711 |
| XGBoost *(Time — **Honest**)* | 0.517 | **0.406** | 0.600 | 0.677 | **0.410** | 0.817 |
| LogReg *(Random — Leaky)* | 0.525 | 0.308 | 0.510 | 0.701 | 0.275 | 0.814 |
| **XGBoost *(Random — Leaky)*** | **0.831** | **0.548** | **0.790** | 0.944 | 0.441 | 0.891 |

### Key Takeaways
1. **Severe leakage inflation in high-capacity models:** Shuffling hourly data inflates XGBoost by **+0.314 TSS**, **+0.142 HSS**, and **+0.190 PR-AUC** because neighboring hours share near-identical solar-wind states and 23/24 of the same target window.
2. **PR-AUC lift tells the same story:** Against each split's no-skill baseline (`0.141` Time Test vs. `0.087` Random Test), XGBoost drops from **9.1× lift** (leaky) to **4.3× lift** (honest).
3. **Model capacity matters under distribution shift:** LogReg barely inflates under shuffling (`0.525` vs `0.536` TSS) and even edges out XGBoost on TSS/PR-AUC during the Solar Cycle 25 peak (`2024–2025`, where storm rate doubles from `6.84%` to `14.07%`).
4. **Why plain accuracy lies:** Always predicting *"No Storm"* scores **85.9% accuracy** with **0.000 TSS**.

![Random Split vs Time-Based Split Leakage Comparison](results/figures/03_random_vs_time_leakage.png)
![Precision-Recall Curves Comparison](results/figures/04_pr_curves_comparison.png)
![Feature Importance and May 2024 G5 Case Study](results/figures/05_feature_importance_and_may2024.png)

---

## Evaluation Setup (Phase 3)
Because strong storms are rare and evolve across the solar cycle, **HelioCast** uses a strict chronological split with **25-hour purge gaps** between splits (preventing any overlap across the 24h forecast window):

| Split | Date Range | Rows | Storm Rate (`next 24h`) |
| --- | --- | ---: | ---: |
| **Train** | 2014-01-01 → 2021-12-31 | 70,128 | 6.84% |
| **Validation** | 2022-01-02 → 2023-12-31 | 17,496 | 10.61% |
| **Test** *(untouched)* | 2024-01-02 → 2025-12-30 | 17,496 | 14.07% |

Trivial baselines on the Test set prove why **plain accuracy is misleading**:

| Baseline | TSS | HSS | PR-AUC | Recall | Precision | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Always predict "No Storm" | 0.000 | 0.000 | 0.141 | 0.000 | 0.000 | **0.859** |
| Persistence (`Kp_now >= 5`) | 0.279 | 0.393 | 0.362 | 0.284 | 0.920 | **0.896** |

---

## Initial Data Exploration (2014–2025)
- **105,192 hourly observations** spanning Solar Cycle 24, solar minimum (2020), and Solar Cycle 25 peak (2024–2025, including the May 2024 G5 storm: `Kp = 9.0`, `Dst = -406 nT`).
- **Missing data:** ≤ 1.2% across all core features.
- **Class imbalance:** Current-hour storms (`Kp >= 5`) occur **2.19%** of the time; our 24-hour forecast target is positive **8.66%** of the time.

![Geomagnetic Activity Timeline](results/figures/01_storm_timeline.png)
![Solar Cycle Storm Rate and Missingness](results/figures/02_solar_cycle_and_missingness.png)

---

## Quick Start (coming as code is added)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## License
This project is licensed under the [MIT License](LICENSE).

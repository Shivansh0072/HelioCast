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
- [ ] Download & explore NASA OMNIWeb / NOAA SWPC dataset
- [ ] Define storm target label (e.g., `Kp >= 5` within next 24h) & time-based splits
- [ ] Feature engineering (lags, rolling stats, solar-wind `Bz` & speed features)
- [ ] Baseline models + Gradient Boosting (XGBoost)
- [ ] **Key experiment:** Random split vs. strict time-based split (TSS & PR-AUC)
- [ ] *(Stretch)* Sequence model (GRU / LSTM)
- [ ] *(Optional v2)* CNN branch on solar magnetogram images
- [ ] Polish README with charts + build interactive Streamlit demo

---

## Quick Start (coming as code is added)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## License
MIT (feel free to add a `LICENSE` file if you want to publish it openly)

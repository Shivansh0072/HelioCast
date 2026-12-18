# HelioCast Build Roadmap

A simple, step-by-step plan so you learn ML concepts as we build.

## Phase 1: Understand the Data ✅
- Download hourly solar-wind & geomagnetic data (`Kp` index, solar wind speed, magnetic field `Bz`, density).
- Inspect missing values, outliers, and how often strong storms happen (class imbalance!).
- Plot storm events over time to see patterns.

## Phase 2: Define the Question Clearly ✅
- Create a clear binary target: **"Will a geomagnetic storm (`Kp >= 5`) happen in the next 24 hours?"**
- Understand *why* predicting future storms from past data must be strictly time-ordered.

## Phase 3: Build the Honest Evaluation Framework ✅
- Implement rare-event metrics:
  - **TSS (True Skill Statistic)** = Recall + Specificity − 1 (the gold standard in space weather!)
  - **Precision-Recall curve & PR-AUC** (why plain accuracy lies when storms are rare)
- Set up **both** a random split (to demonstrate data leakage) and a **strict time-based split** (the real test).

## Phase 4: Features & First Models ✅
- Add simple time-series features (lag values, rolling mean/max/min, trends over 6h/12h/24h).
- Train a simple baseline (e.g., Logistic Regression / Persistence baseline).
- Train a strong tabular model (**XGBoost** / Gradient Boosting).

## Phase 5: The Standout Experiment ✅
- Compare **Random Split vs. Time-Based Split** side by side.
- Save clean charts to `results/figures/` showing how much fake performance comes from data leakage.

## Phase 6: Level Up ✅
- Train a **GRU or LSTM** sequence model and compare it honestly against XGBoost.
- Build and deploy a live **Streamlit** demo app: [helio-cast.streamlit.app](https://helio-cast.streamlit.app/).
- Add final results, 9 charts, calibration analysis, and documentation to `README.md`.

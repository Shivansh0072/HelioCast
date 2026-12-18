# ☀️ HelioCast

**Rare-Event Geomagnetic Storm Forecasting with Leakage-Free Time-Series Evaluation**

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Data: NASA OMNI2](https://img.shields.io/badge/Data-NASA%20OMNI2%20(2014%E2%80%932025)-0B3D91?logo=nasa&logoColor=white)
![Model: XGBoost](https://img.shields.io/badge/Model-XGBoost%20%2B%20LogReg-2563EB)
![License: MIT](https://img.shields.io/badge/License-MIT-10B981)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://helio-cast.streamlit.app/)

> **🚀 Live Interactive Demo:** **[helio-cast.streamlit.app](https://helio-cast.streamlit.app/)** — Explore the May 2024 G5 Superstorm, drag the alert threshold slider live, and compare XGBoost, Calibrated XGBoost, Logistic Regression, and PyTorch GRU on the untouched 2024–2025 test set.

> **TL;DR:** HelioCast forecasts whether a **G1+ geomagnetic storm (`Kp >= 5`)** will occur within the **next 24 hours** using 12 years of hourly NASA solar-wind and geomagnetic data (**105,192 hours**, Solar Cycle 24 → Solar Cycle 25 peak). Its core contribution is **evaluation rigor**: on the exact same dataset, features, and XGBoost model, a naive **random train/test split** reports a fake **0.831 TSS** (`0.973` ROC-AUC), whereas a strict, **25-hour purge-gapped chronological split** reveals the honest score of **0.517 TSS** (`0.821` ROC-AUC) — exposing **+0.314 TSS of temporal data-leakage inflation**.

---

## Executive Summary

| Highlight | Result |
| --- | --- |
| **Dataset** | **105,192 hourly rows** from NASA SPDF OMNI2 (**2014-01-01 → 2025-12-31**), ≤ 1.2% missing across core features |
| **Forecasting Task** | Binary rare-event classification: *Will `max(Kp)` in the next 24h reach `>= 5.0` (NOAA G1+)?* |
| **Class Imbalance** | Current-hour storms: **2.19%** (`2,301` hrs) · Next-24h target: **8.66%** (`9,114` hrs) |
| **Leakage Discovery** | Shuffling hourly data inflates XGBoost by **+0.314 TSS**, **+0.142 HSS**, **+0.190 PR-AUC**, and **+0.151 ROC-AUC** |
| **PR-AUC Lift over Baseline** | Drops from **9.1× lift** (leaky random test, base `0.087`) to **4.3× lift** (honest time test, base `0.141`) |
| **Honest Model Trade-off** | **LogReg** (`0.536` TSS, `0.618` PR-AUC, `0.846` Recall), **GRU 24h seq** (`0.525` TSS, `0.592` PR-AUC, `0.732` Recall), and **XGBoost** (`0.517` TSS, `0.600` PR-AUC, `0.410` Precision, `0.406` HSS) all cluster tightly on the honest test set |
| **Extreme Event Test** | Untouched 2024–2025 test set includes the historic **May 2024 G5 Superstorm** (`Kp = 9.0`, `Dst = -406 nT`) |

---

## Table of Contents

1. [Why This Problem Matters](#1-why-this-problem-matters)
2. [Dataset & Space-Weather Exploration](#2-dataset--space-weather-exploration)
3. [Problem Formulation & Evaluation Rigor](#3-problem-formulation--evaluation-rigor)
4. [Strictly Causal Feature Engineering (94 Features)](#4-strictly-causal-feature-engineering-94-features)
5. [Models & Training Protocol](#5-models--training-protocol)
6. [Experiment Results & Data Leakage Analysis](#6-experiment-results--data-leakage-analysis)
7. [Repository Structure](#7-repository-structure)
8. [How to Reproduce](#8-how-to-reproduce)
9. [Limitations & Honest Caveats](#9-limitations--honest-caveats)
10. [Roadmap](#10-roadmap)
11. [Data Attribution & License](#11-data-attribution--license)

---

## 1. Why This Problem Matters

Strong geomagnetic storms are triggered when magnetized solar wind — especially solar wind with a strong **southward interplanetary magnetic field (`Bz < 0` in GSM coordinates)** — reconnects with Earth's magnetosphere. These rare events can:

- Degrade **GPS/GNSS navigation** and satellite positioning accuracy
- Disrupt **HF radio communications** and polar aviation links
- Increase **satellite drag** and induce spacecraft charging anomalies
- Induce **geomagnetically induced currents (GICs)** that stress electrical power grids

From a machine-learning perspective, geomagnetic storm forecasting is doubly hard:
1. **Severe class imbalance:** Major storms are rare, so plain accuracy rewards doing nothing.
2. **Strong temporal autocorrelation & non-stationarity:** Consecutive hours look nearly identical, and storm frequency more than **doubles** from solar minimum to solar maximum. Naive random train/test splits severely leak future information and dramatically overstate real-world skill.

---

## 2. Dataset & Space-Weather Exploration

HelioCast uses **12 consecutive years (2014–2025)** of hourly low-resolution **NASA SPDF OMNI2** ASCII data (`omni2_YYYY.dat`), parsed directly using column indices and fill values verified against NASA's official [`omni2.text`](https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text) specification.

### Verified NASA OMNI2 Fields Used

| Feature Group | Column(s) | Units / Notes | Missing % |
| --- | --- | --- | ---: |
| **Interplanetary Magnetic Field** | `b_mag_avg`, `bx_gse`, `by_gse`, `bz_gse`, `by_gsm`, `bz_gsm` | nT (`bz_gsm` is the key storm driver) | 0.3–0.4% |
| **Solar Wind Plasma** | `sw_speed`, `proton_temp`, `proton_density`, `flow_pressure` | km/s, K, N/cm³, nPa | 0.7–1.1% |
| **Coupling / Plasma Diagnostics** | `electric_field`, `plasma_beta`, `alfven_mach` | mV/m, dimensionless | 0.8–1.2% |
| **Geomagnetic Indices** | `kp` (`kp_raw / 10`), `dst_index`, `ae_index`, `ap_index` | `Kp` 0–9, `Dst`/`AE`/`ap` nT | 0.0% |
| **Solar Activity** | `sunspot_num`, `f107_index` | count, sfu | 0.0% |

### Observed Physical Value Ranges (2014–2025)

| Variable | Min | Mean | Max | Physical Context |
| --- | ---: | ---: | ---: | --- |
| `kp` | `0.0` | `1.78` | **`9.0`** | Reaches G5 extreme storm (May 2024) |
| `dst_index` | **`-406.0`** | `-11.21` | `71.0` | Deep negative excursion during superstorms |
| `ae_index` | `4.0` | `176.92` | `2,338.0` | Auroral electrojet intensity |
| `bz_gsm` | **`-42.2`** | `-0.08` | `31.3` | Intense southward IMF drives reconnection |
| `sw_speed` | `256.0` | `424.04` | **`1,092.0`** | Fast coronal mass ejections exceed 1,000 km/s |
| `sunspot_num` | `0.0` | `65.03` | `290.0` | Spans solar minimum → Solar Cycle 25 peak |

### Geomagnetic Activity Across a Full Solar Cycle

The dataset spans the decline of **Solar Cycle 24**, the quiet **2020 solar minimum** (`0.87%` storm target hours, max `Kp = 5.7`), and the sharp rise to **Solar Cycle 25 peak** (`16.60%` storm target hours in 2025, max `Kp = 9.0` in 2024).

![Geomagnetic Activity Timeline (2014–2025)](results/figures/01_storm_timeline.png)

### Yearly Storm Activity & Data Completeness

| Year | Hours | Current Storm (`Kp >= 5`) | 24h Target Positive | Max `Kp` | Solar Cycle Phase |
| :---: | ---: | ---: | ---: | ---: | --- |
| 2014 | 8,760 | 0.79% | 3.98% | 6.3 | Cycle 24 peak |
| 2015 | 8,760 | 4.42% | 16.59% | 8.3 | Cycle 24 declining (active) |
| 2016 | 8,784 | 2.66% | 11.03% | 6.3 | Declining phase |
| 2017 | 8,760 | 2.50% | 9.84% | 8.3 | High-speed streams |
| 2018 | 8,760 | 0.89% | 3.66% | 7.3 | Approaching minimum |
| 2019 | 8,760 | 0.72% | 3.62% | 6.3 | Late minimum |
| **2020** | 8,784 | **0.10%** | **0.87%** | **5.7** | **Solar minimum (quietest)** |
| 2021 | 8,760 | 0.89% | 5.13% | 7.7 | Cycle 25 rising |
| 2022 | 8,760 | 1.85% | 10.00% | 6.7 | Rising phase |
| 2023 | 8,760 | 2.77% | 11.19% | 8.3 | Approaching peak |
| **2024** | 8,784 | 3.31% | 11.48% | **9.0** | **Cycle 25 peak (May G5 storm)** |
| **2025** | 8,760 | **5.34%** | **16.60%** | 8.7 | **Cycle 25 peak (most active)** |

![24h Storm Rate by Year and Feature Missingness](results/figures/02_solar_cycle_and_missingness.png)

### Physical Signatures Before Storms

Before evaluating any ML model, inspecting class-conditional distributions confirms clear physical separation: hours preceding a storm show a pronounced **southward `bz_gsm` tail**, elevated **solar-wind speed** (600–800 km/s), depressed **`Dst` index** (`-40` to `-120 nT`), and higher **dynamic flow pressure**.

![Quiet vs Pre-Storm Solar-Wind Distributions](results/figures/07_storm_vs_quiet_distributions.png)

---

## 3. Problem Formulation & Evaluation Rigor

### End-to-End Pipeline

```mermaid
flowchart LR
    A["NASA SPDF OMNI2<br/>(2014–2025, 105,192 hrs)"] --> B["download_data.py<br/>Parse & Decode Kp"]
    B --> C["features.py<br/>94 Causal Features<br/>+ 24h Storm Target"]
    C --> D["Strict Time Split<br/>(25h Purge Gaps)"]
    C --> E["Naive Random Split<br/>(Leakage Control)"]
    D --> F["Impute/Scale on Train<br/>Tune TSS Thr on Val"]
    E --> F
    F --> G["Untouched Test Eval<br/>TSS, HSS, PR-AUC, F1"]
    G --> H["Leakage Comparison<br/>& Case Studies"]
```

### Target Definition

At each hour $t$, HelioCast predicts whether a NOAA G1+ geomagnetic storm (`Kp >= 5.0`) will occur during the **next 24 hours**:

$$
y_t = \begin{cases}
1 & \text{if } \max(Kp_{t+1},\, Kp_{t+2},\, \dots,\, Kp_{t+24}) \ge 5.0 \\
0 & \text{otherwise}
\end{cases}
$$

The first 24 hours (incomplete rolling history) and final 24 hours (incomplete future horizon) are dropped, leaving **105,144 modeling rows** (`8.67%` overall positive rate).

### Why Plain Accuracy Fails — Metrics Used

A trivial model that **never predicts a storm** achieves **85.9% accuracy** on the 2024–2025 test set while catching **0 out of 2,462 storm hours**. HelioCast therefore centers on rare-event skill metrics standard in space-weather forecasting:

- **True Skill Statistic (TSS)** — prevalence-independent (ranges from `-1` to `+1`; `0` = no skill, `1` = perfect):
  $$\text{TSS} = \text{Recall (TPR)} + \text{Specificity (TNR)} - 1 = \frac{TP}{TP + FN} - \frac{FP}{FP + TN}$$
- **Heidke Skill Score (HSS)** — measures improvement over random chance while penalizing false alarms:
  $$\text{HSS} = \frac{2(TP \cdot TN - FN \cdot FP)}{(TP + FN)(FN + TN) + (TP + FP)(FP + TN)}$$
- **PR-AUC (Average Precision)** — evaluates ranking quality across all thresholds for the rare positive class, compared against each split's **no-skill baseline** (positive class prevalence).
- **ROC-AUC, Precision, Recall, Specificity, F1, and Accuracy** — reported alongside confusion counts (`TP`, `FP`, `FN`, `TN`) for complete transparency.

### Split Strategy: Preventing Temporal Leakage

| Split | Date Range | Rows | Storm Rate (`next 24h`) | Purpose |
| --- | --- | ---: | ---: | --- |
| **Train** | `2014-01-01` → `2021-12-31` | 70,104 | 6.84% | Fit imputers, scalers, and model weights |
| **Purge Gap** | `2022-01-01` *(24 hours dropped)* | — | — | Guarantees zero target-window overlap (**25h gap > 24h**) |
| **Validation** | `2022-01-02` → `2023-12-31` | 17,496 | 10.61% | Early stopping & **TSS-optimal threshold tuning** |
| **Purge Gap** | `2024-01-01` *(24 hours dropped)* | — | — | Guarantees zero target-window overlap (**25h gap > 24h**) |
| **Test** *(untouched)* | `2024-01-02` → `2025-12-30` | 17,496 | **14.07%** | Single final unbiased evaluation (Solar Cycle 25 peak) |

> **Why random splits cheat:** In a shuffled split, hour $t$ can land in **Train** while hour $t+1$ lands in **Test**. Those two rows share nearly identical solar-wind measurements **and 23 out of 24 hours of the exact same future target window**. The leakage control uses the **same model family, features, and split proportions** (`66.8% / 16.6% / 16.6%`, stratified) — changing *only* whether rows are shuffled in time.

---

## 4. Strictly Causal Feature Engineering (94 Features)

All features in [`src/features.py`](src/features.py) at hour $t$ depend **exclusively on observations at or before $t$** — zero backward-fill, zero centered rolling windows, and zero global statistics.

| Category | Features Built | Rationale |
| --- | --- | --- |
| **Missing-Data Handling** | Causal `ffill(limit=6)` + train-only `SimpleImputer(strategy="median")` | Bridges short sensor dropouts without peeking into the future |
| **Base Measurements (19)** | `b_mag_avg`, `bx/by/bz_gse`, `by/bz_gsm`, `proton_temp`, `proton_density`, `sw_speed`, `flow_pressure`, `electric_field`, `plasma_beta`, `alfven_mach`, `kp`, `sunspot_num`, `dst_index`, `ae_index`, `ap_index`, `f107_index` | Core magnetic, plasma, geomagnetic, and solar-activity state |
| **Physics Couplings (5)** | `bz_south = max(0, -bz_gsm)` · `vb_south = sw_speed * bz_south` · `pressure_bz_south = flow_pressure * bz_south` · `clock_sin`, `clock_cos` of `atan2(by_gsm, bz_gsm)` | Captures southward IMF magnetic reconnection and solar-wind energy input into the magnetosphere |
| **Seasonal Geometry (2)** | `doy_sin`, `doy_cos` (day-of-year harmonics) | Encodes the **Russell–McPherron effect** (equinox peaks in geomagnetic activity) |
| **Causal Rolling Stats (42)** | Past-only `3h`, `6h`, `12h`, `24h` means, mins, maxes, and sums across `bz_gsm`, `bz_south`, `vb_south`, `sw_speed`, `b_mag_avg`, `dst_index`, `ae_index`, `kp`, `flow_pressure`, `electric_field` | Captures sustained southward `Bz` accumulation and storm pre-conditioning |
| **Lags & Momentum (26)** | `3h` and `6h` lags & differences for `kp`, `dst_index`, `bz_gsm`, `sw_speed`, `ae_index`, `b_mag_avg`; plus `24h` changes for `sw_speed` and `dst_index` | Detects rapid storm onset (shock arrivals, sudden `Dst` drops) |

---

## 5. Models & Training Protocol

All preprocessing (`SimpleImputer`, `StandardScaler`) is fit **strictly on Train**. Probability decision thresholds are selected on **Validation** (grid search over `0.01–0.99`, 199 steps maximizing TSS) and then frozen for a single **Test** evaluation.

| Model | Configuration |
| --- | --- |
| **Dummy ("No Storm")** | Always predicts probability `0.0` (exposes misleading baseline accuracy) |
| **Persistence Baseline** | Predicts `1` iff current-hour `Kp >= 5.0` (standard operational reference) |
| **Logistic Regression** | `StandardScaler` → `LogisticRegression(class_weight="balanced", C=0.5, max_iter=1000)` |
| **XGBoost** | `n_estimators=500`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=5`, `reg_lambda=2.0`, `scale_pos_weight = neg/pos`, `eval_metric="aucpr"`, `early_stopping_rounds=40`, `tree_method="hist"` |

---

## 6. Experiment Results & Data Leakage Analysis

### Complete Quantitative Results

| Model & Split | Thr | Best Iter | TSS | HSS | PR-AUC | ROC-AUC | Recall | Precision | Spec. | F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy "No Storm" *(Time)* | 0.50 | — | 0.000 | 0.000 | 0.141 | 0.500 | 0.000 | 0.000 | 1.000 | 0.000 | **0.859** |
| Persistence `Kp >= 5` *(Time)* | 0.50 | — | 0.279 | 0.393 | 0.362 | 0.640 | 0.284 | 0.920 | 0.996 | 0.433 | **0.896** |
| **LogReg *(Time — Honest)*** | 0.54 | — | **0.536** | 0.310 | **0.618** | **0.860** | **0.846** | 0.309 | 0.689 | 0.452 | 0.711 |
| **GRU 24h seq *(Time — Honest)*** | 0.52 | ep **2** | 0.525 | 0.372 | 0.592 | 0.834 | 0.732 | 0.368 | 0.794 | 0.489 | 0.785 |
| **XGBoost *(Time — Honest)*** | 0.56 | **126** | 0.517 | **0.406** | 0.600 | 0.821 | 0.677 | **0.410** | **0.840** | **0.510** | 0.817 |
| LogReg *(Random — Leaky)* | 0.48 | — | 0.525 | 0.308 | 0.510 | 0.844 | 0.701 | 0.275 | 0.824 | 0.395 | 0.814 |
| XGBoost *(Random — Leaky)* | 0.41 | **499** | *0.831* | *0.548* | *0.790* | *0.973* | *0.944* | *0.441* | *0.886* | *0.601* | *0.891* |

### Full Benchmark: Tabular vs. Sequence (GRU) vs. Leaky Random Split

A compact 2-layer **PyTorch GRU** (`hidden_size=64`, `dropout=0.25`, `BCEWithLogitsLoss` with positive class weight) reads **raw 24-hour multivariate windows** (`26` base/physics features × `24` hours — *no hand-crafted rolling summaries*) inside each purge-gapped split (`17,473` test windows; first `23` hours inside the test split form the initial window). Early stopping halted at **epoch 2** (`val PR-AUC = 0.432`) as deeper training quickly memorized past storms — yet on the untouched 2024–2025 test set, the GRU **beat XGBoost on TSS (`0.525` vs `0.517`) and Recall (`0.732` vs `0.677`)**, landing right alongside LogReg (`0.536` TSS).

![All Models Comparison: Tabular vs GRU vs Leaky Random](results/figures/09_all_models_comparison.png)

### Random Split vs. Strict Time-Based Split (The Core Finding)

![Random Split vs Time-Based Split Leakage Comparison](results/figures/03_random_vs_time_leakage.png)

### Four Research-Grade Takeaways

1. **Massive leakage inflation in high-capacity models:** Shuffling hourly time-series data inflates XGBoost by **+0.314 TSS**, **+0.142 HSS**, **+0.190 PR-AUC**, and **+0.151 ROC-AUC** (`0.973` vs `0.821`). Measured against each split's no-skill prevalence baseline (`0.087` random vs `0.141` time test), apparent PR-AUC lift collapses from **9.1×** to **4.3×**.
2. **Early stopping reveals memorization:** Under the honest time split, XGBoost stops generalizing after **126 trees**. Under the leaky random split, validation loss never stops improving — running all the way to tree **499 / 500** because deeper trees simply memorize neighboring hours from the same storms across the split!
3. **Model complexity matters under distribution shift:** Regularized **Logistic Regression** barely inflates under shuffling (`0.525` vs `0.536` TSS) because a linear boundary cannot memorize individual storm trajectories. On the Solar Cycle 25 peak (`2024–2025`, where storm rate doubles from `6.84%` to `14.07%`), LogReg even edges out XGBoost on **TSS (`0.536` vs `0.517`)** and **PR-AUC (`0.618` vs `0.600`)**, while XGBoost achieves higher **Precision (`0.410` vs `0.309`)**, **F1 (`0.510` vs `0.452`)**, and **HSS (`0.406` vs `0.310`)**.
4. **Plain accuracy hides catastrophic misses:** The Dummy baseline scores **85.9% accuracy** while missing **100%** of storm hours (`2,462 FN`). Persistence scores **89.6% accuracy** while missing **71.6%** (`1,764 FN`) — it only triggers once a storm is already underway. Honest XGBoost cuts missed storm hours to **796** (`67.7%` Recall), and honest LogReg cuts them to **378** (`84.6%` Recall).

### Precision-Recall Curves

![Precision-Recall Curves Comparison](results/figures/04_pr_curves_comparison.png)

### Confusion Matrices (Raw Hour Counts & Row-Normalized %)

![Confusion Matrices](results/figures/06_confusion_matrices.png)

### Feature Importance & May 2024 G5 Superstorm Case Study

The honest XGBoost model relies on physically meaningful space-weather drivers — including our engineered coupling features (`pressure_bz_south`, `bz_south_sum_12h`, `flow_pressure_max_12h`, `dst_index_mean_6h`, and seasonal `doy_sin`). On the **untouched Test set**, predicted 24-hour storm probabilities surge sharply at the onset of the historic **May 2024 G5 Superstorm (`Kp = 9.0`)** and stay elevated through the secondary May 13 peak.

![Feature Importance and May 2024 G5 Case Study](results/figures/05_feature_importance_and_may2024.png)

### Probability Calibration & Threshold Selection

Because class-weighted training (`scale_pos_weight` / `class_weight="balanced"`) optimizes **ranking**, raw output probabilities are severely overconfident. Fitting a **Platt (sigmoid) calibrator strictly on the Validation set** cuts XGBoost's Brier score nearly in half on the untouched 2024–2025 Test set:

| Predictor (Time Test, 2024–2025) | Brier Score *(lower = better)* | Note |
| --- | ---: | --- |
| Constant prevalence baseline (`0.141`) | `0.1209` | Zero skill |
| Logistic Regression (`class_weight="balanced"`) | `0.2287` | Overconfident without calibration |
| XGBoost *(raw, `scale_pos_weight`)* | `0.1669` | Worse than constant baseline! |
| **XGBoost *(Platt-calibrated on Val)*** | **`0.0841`** | **–49.6% vs raw · –30.4% vs baseline** |

![Reliability Diagram and Threshold Selection Curve](results/figures/08_calibration_and_threshold_curve.png)

---

## 7. Repository Structure

```text
HelioCast/
├── app/                                      # Interactive Streamlit demo (planned)
├── data/
│   ├── raw/                                  # Cached NASA OMNI2 ASCII files (gitignored)
│   └── processed/                            # Cleaned hourly CSV (gitignored)
├── notebooks/                                # Exploratory notebooks (optional)
├── results/
│   ├── figures/
│   │   ├── 01_storm_timeline.png             # 12-year daily max Kp & 368 storm days
│   │   ├── 02_solar_cycle_and_missingness.png
│   │   ├── 03_random_vs_time_leakage.png     # Core leakage bar chart (Δ drops)
│   │   ├── 04_pr_curves_comparison.png       # PR curves + Persistence star marker
│   │   ├── 05_feature_importance_and_may2024.png
│   │   ├── 06_confusion_matrices.png         # 2x2 TP/FP/FN/TN comparison
│   │   └── 07_storm_vs_quiet_distributions.png
│   └── metrics/
│       ├── experiment_results.json           # Exact machine-readable metrics
│       └── experiment_results.csv            # Tabular summary
├── src/
│   ├── download_data.py                      # Fetches & parses NASA OMNI2 (2014–2025)
│   ├── explore_data.py                       # EDA summary stats & starter charts
│   ├── evaluation.py                         # TSS, HSS, PR-AUC, purge-gap splits, plots
│   ├── features.py                           # 94 strictly causal space-weather features
│   ├── train_and_compare.py                  # Full training & leakage benchmark
│   └── generate_readme_figures.py            # Confusion matrices & KDE physics plots
├── .gitignore
├── LICENSE                                   # MIT License
├── README.md
├── ROADMAP.md
└── requirements.txt
```

---

## 8. How to Reproduce

Clone the repository and run the full end-to-end pipeline on Windows PowerShell:

```powershell
# 1. Clone and enter project
git clone https://github.com/Shivansh0072/HelioCast.git
cd HelioCast

# 2. Create virtual environment and install dependencies
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 3. Download and parse 2014–2025 NASA OMNI2 data (~20 MB)
python src/download_data.py

# 4. Run Phase 1 exploration and Phase 3 evaluation checks
python src/explore_data.py
python src/evaluation.py

# 5. Train models and run the Random vs. Time-Based leakage experiment
python src/train_and_compare.py

# 6. Generate supplementary confusion matrix and physics distribution plots
python src/generate_readme_figures.py

# 7. Run probability calibration and export demo predictions
python src/calibration_analysis.py

# 8. (Optional) Train PyTorch GRU sequence model on raw 24h windows
pip install torch --index-url https://download.pytorch.org/whl/cpu
python src/train_gru.py

# 9. Launch the interactive Streamlit demo app
streamlit run app/streamlit_app.py
```

*(Note: `results/test_predictions.csv` is already committed — with XGBoost, calibrated XGBoost, LogReg, and GRU predictions — so you can try the live app directly at [helio-cast.streamlit.app](https://helio-cast.streamlit.app/) or run `streamlit run app/streamlit_app.py` locally without PyTorch or the raw NASA archive!)*

*(On macOS/Linux, replace `py -3.11` with `python3` and `.\.venv\Scripts\activate` with `source .venv/bin/activate`.)*

---

## 9. Limitations & Honest Caveats

- **In-situ solar wind vs. solar imagery:** This version forecasts from near-Earth (`L1`/OMNI2) solar-wind and geomagnetic measurements only — it does not yet ingest **solar disk magnetograms or EUV imagery** (NASA SDO), which are essential for longer (>24–48h) coronal mass ejection (CME) lead times.
- **Definitive vs. real-time feeds:** NASA OMNI2 provides curated, time-shifted hourly averages and finalized indices. An operational deployment would need to switch to real-time **NOAA SWPC** solar-wind streams (with higher missingness and occasional instrument dropouts).
- **Single solar cycle:** Although 2014–2025 captures a full solar cycle shift (`6.84%` → `14.07%` storm rate), evaluating with **rolling multi-year cross-validation** across additional cycles (e.g., 1996–2025) would further tighten uncertainty estimates.
- **Calibration & cost sensitivity:** Thresholds here optimize **TSS** equally across missed storms and false alarms; real grid/satellite operators may prefer asymmetric costs or calibrated probabilities (e.g., Platt scaling / isotonic regression).

---

## 10. Roadmap

- [x] Project setup, MIT license & GitHub repository
- [x] Download & parse 12 years of NASA OMNI2 data (`2014–2025`, `105,192` hourly rows)
- [x] Exploratory analysis of solar-cycle variability, storm rarity & physics signatures
- [x] Honest evaluation framework (`TSS`, `HSS`, `PR-AUC`, strict chronological split with 25h purge gaps)
- [x] 94 strictly causal, physics-informed time-series features
- [x] Baselines (Dummy, Persistence, Logistic Regression) + XGBoost
- [x] **Core experiment:** Random split vs. strict time-based split leakage analysis
- [x] Publication-grade figures, May 2024 G5 case study & confusion matrices
- [x] Probability calibration (reliability diagrams + Brier score) & Val-to-Test threshold analysis
- [x] Interactive **Streamlit** demo app ([helio-cast.streamlit.app](https://helio-cast.streamlit.app/)) deployed live for exploring events and testing 24h risk forecasts
- [x] Deep learning sequence model (**PyTorch GRU**) benchmarked on the exact same purge-gapped split
- [ ] Rolling-origin / walk-forward cross-validation across multiple solar cycles (2000–2025)
- [ ] *(v2 stretch)* Multimodal **CNN branch** on NASA SDO magnetogram images

---

## 11. Data Attribution & License

- **Data Source:** NASA Space Physics Data Facility (SPDF) — [OMNI2 Low-Resolution Hourly Dataset](https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/) (`omni2_2014.dat`–`omni2_2025.dat`, documented in `omni2.text`).
- **Storm Threshold Reference:** NOAA Space Weather Prediction Center (SWPC) — G1 (Minor) Geomagnetic Storm begins at `Kp = 5`.
- **License:** This repository is released under the [MIT License](LICENSE).

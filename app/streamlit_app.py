"""
HelioCast Interactive Demo App (Streamlit)

Run locally:
    streamlit run app/streamlit_app.py
"""

import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDS_PATH = PROJECT_ROOT / "results" / "test_predictions.csv"
METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "experiment_results.json"
CAL_PATH = PROJECT_ROOT / "results" / "metrics" / "calibration_results.json"
FIG_DIR = PROJECT_ROOT / "results" / "figures"

st.set_page_config(
    page_title="HelioCast — Solar Storm Forecasting",
    page_icon="☀️",
    layout="wide",
)

st.title("☀️ HelioCast — Solar Storm Forecasting")
st.caption(
    "Predicting NOAA G1+ geomagnetic storms (`Kp >= 5`) 24 hours ahead using NASA OMNI2 data "
    "with strict, purge-gapped time-based evaluation."
)


@st.cache_data
def load_predictions() -> pd.DataFrame:
    df = pd.read_csv(PREDS_PATH, parse_dates=["timestamp"])
    return df


@st.cache_data
def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_quick_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    acc = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
    hss_num = 2.0 * (tp * tn - fn * fp)
    hss_den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = hss_num / hss_den if hss_den > 0 else 0.0
    return {
        "tss": tpr + tnr - 1.0,
        "hss": hss,
        "recall": tpr,
        "precision": prec,
        "accuracy": acc,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


if not PREDS_PATH.exists():
    st.error("Missing `results/test_predictions.csv`. Run `python src/calibration_analysis.py` first.")
    st.stop()

df = load_predictions()
exp_results = load_json(METRICS_PATH) if METRICS_PATH.exists() else {}
cal_results = load_json(CAL_PATH) if CAL_PATH.exists() else {}

# Sidebar controls
st.sidebar.header("Forecast Controls")
model_choice = st.sidebar.selectbox(
    "Model (Honest Time Split)",
    options=[
        ("XGBoost (raw)", "xgb_prob"),
        ("XGBoost (Platt calibrated)", "xgb_prob_cal"),
        ("Logistic Regression (balanced)", "logreg_prob"),
        ("GRU 24h sequence (PyTorch)", "gru_prob"),
    ],
    format_func=lambda x: x[0],
)
prob_col = model_choice[1]

recommended_thresholds = {
    "xgb_prob": float(round(cal_results.get("xgb_val_optimal_threshold", 0.56), 2)),
    "xgb_prob_cal": 0.18,
    "logreg_prob": 0.54,
    "gru_prob": 0.52,
}
default_thr = recommended_thresholds[prob_col]
threshold = st.sidebar.slider(
    "Alert Threshold",
    min_value=0.05,
    max_value=0.95,
    value=default_thr,
    step=0.01,
    key=f"thr_{prob_col}",
    help="Raise for fewer false alarms (higher precision); lower to catch more storms (higher recall).",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Quick note:** Every prediction shown here comes from the **untouched 2024–2025 Test set** "
    "(after a strict 25-hour purge gap). Zero data leakage."
)

tab1, tab2, tab3 = st.tabs(
    ["📡 Event Explorer & Live Threshold", "⚠️ Leakage Experiment", "🎯 Calibration & Physics"]
)

if prob_col not in df.columns:
    st.error(f"Column `{prob_col}` not found in `results/test_predictions.csv`.")
    st.stop()

eval_df = df.dropna(subset=[prob_col]).copy()

# --- TAB 1: Interactive Event Explorer & Threshold Simulator ---
with tab1:
    st.subheader("Live Threshold Impact on Untouched Test Set (2024–2025)")
    m = compute_quick_metrics(eval_df["storm_next_24h"].values, eval_df[prob_col].values, threshold)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("TSS (Skill)", f"{m['tss']:+.3f}")
    c2.metric("HSS", f"{m['hss']:+.3f}")
    c3.metric("Recall (Caught)", f"{100 * m['recall']:.1f}%", f"{m['tp']:,} / {m['tp'] + m['fn']:,} hrs")
    c4.metric("Precision", f"{100 * m['precision']:.1f}%", f"{m['fp']:,} false alarm hrs")
    c5.metric("Accuracy", f"{100 * m['accuracy']:.1f}%")

    st.markdown("---")
    st.subheader("Inspect a Real Space-Weather Event")
    presets = {
        "May 2024 G5 Superstorm (Kp = 9.0)": ("2024-05-07", "2024-05-15"),
        "October 2024 G4 Storm (Kp = 8.7)": ("2024-10-08", "2024-10-14"),
        "Full 2025 Peak Quarter": ("2025-03-01", "2025-06-01"),
        "Custom Date Range": None,
    }
    preset_name = st.radio("Choose event window:", list(presets.keys()), horizontal=True)

    min_d = df["timestamp"].min().date()
    max_d = df["timestamp"].max().date()
    if presets[preset_name] is not None:
        start_d = pd.to_datetime(presets[preset_name][0]).date()
        end_d = pd.to_datetime(presets[preset_name][1]).date()
    else:
        col_a, col_b = st.columns(2)
        start_d = col_a.date_input("Start date", value=pd.to_datetime("2024-05-07").date(), min_value=min_d, max_value=max_d)
        end_d = col_b.date_input("End date", value=pd.to_datetime("2024-05-15").date(), min_value=min_d, max_value=max_d)

    mask = (df["timestamp"].dt.date >= start_d) & (df["timestamp"].dt.date <= end_d)
    win = df.loc[mask].copy()

    if len(win) == 0:
        st.warning("No data in selected range.")
    else:
        fig, (ax1, ax3) = plt.subplots(2, 1, figsize=(11.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
        ax2 = ax1.twinx()

        l1 = ax1.plot(win["timestamp"], win["kp"], color="#1f2937", linewidth=1.8, label="Actual Kp Index")
        h1 = ax1.axhline(5.0, color="#ef4444", linestyle="--", linewidth=1.1, label="G1 Storm (Kp = 5)")
        l2 = ax2.fill_between(
            win["timestamp"],
            win[prob_col],
            color="#f97316",
            alpha=0.28,
            label=f"P(Storm in 24h) — {model_choice[0]}",
        )
        ax2.plot(win["timestamp"], win[prob_col], color="#ea580c", linewidth=1.4)
        h2 = ax2.axhline(threshold, color="#ea580c", linestyle=":", linewidth=1.3, label=f"Alert thr ({threshold:.2f})")

        ax1.set_ylabel("Actual Kp Index")
        ax2.set_ylabel("Predicted Probability", color="#c2410c")
        ax1.set_ylim(0, 9.8)
        ax2.set_ylim(0, 1.05)
        ax1.grid(True, alpha=0.35)
        ax2.grid(False)
        ax1.set_title(f"{preset_name}: {start_d} to {end_d}", fontweight="bold")
        handles = l1 + [h1, l2, h2]
        ax1.legend(handles, [h.get_label() for h in handles], loc="upper left", fontsize=8.5, frameon=True)

        # Bottom panel: Solar wind speed & IMF Bz
        ax4 = ax3.twinx()
        s1 = ax3.plot(win["timestamp"], win["sw_speed"], color="#2563eb", linewidth=1.3, label="Solar Wind Speed (km/s)")
        s2 = ax4.plot(win["timestamp"], win["bz_gsm"], color="#7c3aed", linewidth=1.2, alpha=0.85, label="IMF Bz GSM (nT)")
        ax4.axhline(0, color="#7c3aed", linestyle="--", linewidth=0.8, alpha=0.5)
        ax3.set_ylabel("Speed (km/s)", color="#2563eb")
        ax4.set_ylabel("Bz GSM (nT)", color="#7c3aed")
        ax3.grid(True, alpha=0.35)
        ax4.grid(False)
        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        handles2 = s1 + s2
        ax3.legend(handles2, [h.get_label() for h in handles2], loc="upper left", fontsize=8.5, frameon=True)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# --- TAB 2: Leakage Experiment ---
with tab2:
    st.subheader("Why Random Train/Test Splits Lie on Space-Weather Data")
    st.markdown(
        "Same features, same XGBoost model—**only changing the split** inflates apparent skill by "
        "**+0.314 TSS**, **+0.142 HSS**, and **+0.190 PR-AUC**, because consecutive hours share "
        "near-identical solar-wind states and 23/24 of the same future 24h target window."
    )
    if exp_results:
        summary = pd.DataFrame(exp_results).T[
            ["tss", "hss", "pr_auc", "roc_auc", "recall", "precision", "f1", "accuracy"]
        ].round(3)
        st.dataframe(summary, use_container_width=True)

    for img_name, caption in [
        ("09_all_models_comparison.png", "All Models Benchmark: Tabular vs. Sequence (GRU) vs. Leaky Random"),
        ("03_random_vs_time_leakage.png", "Random Split (Leaky) vs. Strict Time-Based Split (Honest)"),
        ("04_pr_curves_comparison.png", "Precision-Recall Curves with Binary Persistence Marker"),
        ("06_confusion_matrices.png", "Confusion Matrices: Raw Counts & Row-Normalized Percentages"),
    ]:
        p = FIG_DIR / img_name
        if p.exists():
            st.image(str(p), caption=caption, use_container_width=True)

# --- TAB 3: Calibration & Physics ---
with tab3:
    st.subheader("Probability Calibration & Solar-Wind Physics")
    if cal_results:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Baseline Brier", f"{cal_results['baseline_brier']:.4f}")
        col2.metric("XGBoost Raw Brier", f"{cal_results['xgb_uncalibrated_brier']:.4f}")
        col3.metric("XGBoost Platt-Cal Brier", f"{cal_results['xgb_platt_calibrated_brier']:.4f}")
        col4.metric("LogReg Balanced Brier", f"{cal_results['logreg_balanced_brier']:.4f}")

    for img_name, caption in [
        ("08_calibration_and_threshold_curve.png", "Reliability Diagram & Validation-to-Test Threshold Curve"),
        ("07_storm_vs_quiet_distributions.png", "Physical Signatures Before Geomagnetic Storms"),
        ("05_feature_importance_and_may2024.png", "Top 15 Features & May 2024 G5 Superstorm Case Study"),
    ]:
        p = FIG_DIR / img_name
        if p.exists():
            st.image(str(p), caption=caption, use_container_width=True)

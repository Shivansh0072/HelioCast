"""
Phase 6a: Probability Calibration, Brier Score, and Threshold-vs-Skill Analysis.

Also exports a compact `results/test_predictions.csv` (untouched 2024-2025 test set
with honest XGBoost & LogReg probabilities + key solar-wind indicators) so the
interactive Streamlit demo app runs instantly and can even deploy cleanly without
requiring the raw NASA ASCII archive.
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evaluation import (
    HORIZON_HOURS,
    compute_metrics,
    find_best_tss_threshold,
    make_time_split,
)
from features import engineer_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "omni2_hourly.csv"
MODEL_PATH = PROJECT_ROOT / "results" / "model_xgb_time.joblib"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
TARGET_COL = f"storm_next_{HORIZON_HOURS}h"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    df, feature_cols = engineer_features(raw_df)
    tr_df, va_df, te_df = make_time_split(df)

    # Load honest XGBoost model saved in Phase 4/5
    bundle = joblib.load(MODEL_PATH)
    xgb_model = bundle["model"]
    imputer = bundle["imputer"]
    xgb_thr = float(bundle["threshold"])

    X_tr = imputer.transform(tr_df[feature_cols])
    X_va = imputer.transform(va_df[feature_cols])
    X_te = imputer.transform(te_df[feature_cols])
    y_tr = tr_df[TARGET_COL].values.astype(int)
    y_va = va_df[TARGET_COL].values.astype(int)
    y_te = te_df[TARGET_COL].values.astype(int)

    xgb_va_prob = xgb_model.predict_proba(X_va)[:, 1]
    xgb_te_prob = xgb_model.predict_proba(X_te)[:, 1]

    # Fit honest Logistic Regression (matching Phase 4/5 exactly)
    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=42)),
        ]
    )
    lr_pipe.fit(X_tr, y_tr)
    lr_va_prob = lr_pipe.predict_proba(X_va)[:, 1]
    lr_te_prob = lr_pipe.predict_proba(X_te)[:, 1]

    # Platt (sigmoid) calibration fit ONLY on Validation set logits/probs
    def _to_logit(p: np.ndarray) -> np.ndarray:
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)

    calibrator = LogisticRegression(C=1.0, max_iter=500)
    calibrator.fit(_to_logit(xgb_va_prob), y_va)
    xgb_te_cal = calibrator.predict_proba(_to_logit(xgb_te_prob))[:, 1]

    # Brier scores (lower is better; constant prevalence baseline for reference)
    base_brier = float(brier_score_loss(y_te, np.full_like(y_te, y_te.mean(), dtype=float)))
    brier_xgb_raw = float(brier_score_loss(y_te, xgb_te_prob))
    brier_xgb_cal = float(brier_score_loss(y_te, xgb_te_cal))
    brier_lr_raw = float(brier_score_loss(y_te, lr_te_prob))

    print("=== Probability Calibration (Untouched Test Set, 2024–2025) ===")
    print(f"  Baseline (prevalence {y_te.mean():.3f}) Brier : {base_brier:.4f}")
    print(f"  XGBoost (uncalibrated)       Brier : {brier_xgb_raw:.4f}")
    print(f"  XGBoost (Platt calibrated)   Brier : {brier_xgb_cal:.4f}")
    print(f"  LogReg  (class-balanced)     Brier : {brier_lr_raw:.4f}")

    # Save calibration metrics
    cal_summary = {
        "baseline_brier": base_brier,
        "xgb_uncalibrated_brier": brier_xgb_raw,
        "xgb_platt_calibrated_brier": brier_xgb_cal,
        "logreg_balanced_brier": brier_lr_raw,
        "xgb_val_optimal_threshold": xgb_thr,
        "test_positive_rate": float(y_te.mean()),
    }
    with open(METRICS_DIR / "calibration_results.json", "w", encoding="utf-8") as f:
        json.dump(cal_summary, f, indent=2)

    # Export compact test predictions for the Streamlit demo app
    export_cols = ["timestamp", "kp", "dst_index", "bz_gsm", "sw_speed", "flow_pressure", "ae_index", TARGET_COL]
    demo_df = te_df[export_cols].copy()
    demo_df["xgb_prob"] = np.round(xgb_te_prob, 5)
    demo_df["xgb_prob_cal"] = np.round(xgb_te_cal, 5)
    demo_df["logreg_prob"] = np.round(lr_te_prob, 5)
    demo_out = PROJECT_ROOT / "results" / "test_predictions.csv"
    demo_df.to_csv(demo_out, index=False)
    print(f"\nExported demo predictions: {demo_out} ({len(demo_df):,} rows)")

    # Plot 08: Reliability Diagram + Threshold-vs-TSS Curve (Val vs Test)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    # Panel A: Reliability Diagram
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfectly calibrated")
    for label, probs, color in [
        (f"XGBoost raw (Brier={brier_xgb_raw:.3f})", xgb_te_prob, "#2563eb"),
        (f"XGBoost Platt-cal (Brier={brier_xgb_cal:.3f})", xgb_te_cal, "#16a34a"),
        (f"LogReg balanced (Brier={brier_lr_raw:.3f})", lr_te_prob, "#f97316"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_te, probs, n_bins=10, strategy="uniform")
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=2.0, markersize=5.5, color=color, label=label)

    ax.set_title("Reliability Diagram (Test Set, 2024–2025)", fontweight="bold")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Storm Fraction")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel B: Alert Threshold vs. TSS / Precision / Recall (XGBoost)
    ax2 = axes[1]
    thresholds = np.linspace(0.05, 0.95, 91)
    tss_val, tss_test, prec_test, rec_test = [], [], [], []
    for t in thresholds:
        mv = compute_metrics(y_va, xgb_va_prob, threshold=float(t))
        mt = compute_metrics(y_te, xgb_te_prob, threshold=float(t))
        tss_val.append(mv["tss"])
        tss_test.append(mt["tss"])
        prec_test.append(mt["precision"])
        rec_test.append(mt["recall"])

    ax2.plot(thresholds, tss_val, color="#7c3aed", linestyle="--", linewidth=1.8, label="TSS (Validation)")
    ax2.plot(thresholds, tss_test, color="#2563eb", linewidth=2.2, label="TSS (Test — untouched)")
    ax2.plot(thresholds, rec_test, color="#16a34a", linewidth=1.5, alpha=0.85, label="Recall (Test)")
    ax2.plot(thresholds, prec_test, color="#ea580c", linewidth=1.5, alpha=0.85, label="Precision (Test)")
    ax2.axvline(xgb_thr, color="#111827", linestyle=":", linewidth=1.4, label=f"Val-chosen thr ({xgb_thr:.2f})")

    ax2.set_title("Threshold Selection Trade-Off (XGBoost, Time Split)", fontweight="bold")
    ax2.set_xlabel("Probability Alert Threshold")
    ax2.set_ylabel("Score")
    ax2.set_xlim(0.05, 0.95)
    ax2.set_ylim(0, 1.02)
    ax2.legend(loc="best", fontsize=8.0, frameon=True)

    plt.tight_layout()
    fig_path = FIG_DIR / "08_calibration_and_threshold_curve.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {fig_path}")


if __name__ == "__main__":
    main()

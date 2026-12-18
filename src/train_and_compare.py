"""
Phases 4 & 5: Train Baselines + XGBoost and Run the Leakage Experiment.

Core Research Question:
    How much does naive random train/test splitting inflate geomagnetic storm
    forecasting performance compared to a strict, purge-gapped time-based split?

Outputs:
    results/metrics/experiment_results.json
    results/metrics/experiment_results.csv
    results/figures/03_random_vs_time_leakage.png
    results/figures/04_pr_curves_comparison.png
    results/figures/05_feature_importance_and_may2024.png
    results/model_xgb_time.joblib  (local only, gitignored — used by demo app)
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from evaluation import (
    HORIZON_HOURS,
    STORM_THRESHOLD_KP,
    compute_metrics,
    find_best_tss_threshold,
    format_metrics_row,
    make_random_split,
    make_time_split,
    plot_pr_curves,
)
from features import engineer_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "omni2_hourly.csv"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
TARGET_COL = f"storm_next_{HORIZON_HOURS}h"


def _prepare_arrays(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, SimpleImputer]:
    """Fit median imputer ONLY on Train, then transform Train / Val / Test."""
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(train_df[feature_cols])
    X_val = imputer.transform(val_df[feature_cols])
    X_test = imputer.transform(test_df[feature_cols])

    y_train = train_df[TARGET_COL].values.astype(int)
    y_val = val_df[TARGET_COL].values.astype(int)
    y_test = test_df[TARGET_COL].values.astype(int)
    return X_train, X_val, X_test, y_train, y_val, y_test, imputer


def run_logistic_regression(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Train class-balanced Logistic Regression; tune TSS threshold on Val; evaluate on Test."""
    X_train, X_val, X_test, y_train, y_val, y_test, _ = _prepare_arrays(
        train_df, val_df, test_df, feature_cols
    )
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=42)),
        ]
    )
    pipe.fit(X_train, y_train)

    val_prob = pipe.predict_proba(X_val)[:, 1]
    test_prob = pipe.predict_proba(X_test)[:, 1]
    best_thr, _ = find_best_tss_threshold(y_val, val_prob)
    metrics = compute_metrics(y_test, test_prob, threshold=best_thr)
    return metrics, y_test, test_prob


def run_xgboost(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, XGBClassifier, SimpleImputer]:
    """Train class-weighted XGBoost with early stopping on Val; tune TSS threshold on Val; evaluate on Test."""
    X_train, X_val, X_test, y_train, y_val, y_test, imputer = _prepare_arrays(
        train_df, val_df, test_df, feature_cols
    )
    pos = max(1, int(y_train.sum()))
    neg = int(len(y_train) - pos)
    scale_pos_weight = neg / pos

    model = XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=2.0,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=40,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    val_prob = model.predict_proba(X_val)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]
    best_thr, _ = find_best_tss_threshold(y_val, val_prob)
    metrics = compute_metrics(y_test, test_prob, threshold=best_thr)
    metrics["best_iteration"] = int(model.best_iteration)
    return metrics, y_test, test_prob, model, imputer


def plot_leakage_comparison(results: Dict[str, Dict[str, float]], out_path: Path) -> None:
    """Create a clear bar chart showing how Random Split inflates metrics vs. Time-Based Split."""
    sns.set_theme(style="whitegrid", context="notebook")
    metric_keys = ["tss", "hss", "pr_auc", "f1", "accuracy"]
    metric_labels = ["TSS", "HSS", "PR-AUC", "F1", "Accuracy"]

    xgb_random = [results["xgb_random_leaky"][k] for k in metric_keys]
    xgb_time = [results["xgb_time_honest"][k] for k in metric_keys]
    lr_time = [results["logreg_time_honest"][k] for k in metric_keys]

    x = np.arange(len(metric_labels))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    b1 = ax.bar(x - width, xgb_random, width, label="XGBoost — Random Split (LEAKY)", color="#ef4444", alpha=0.9)
    b2 = ax.bar(x, xgb_time, width, label="XGBoost — Time-Based Split (HONEST)", color="#2563eb", alpha=0.92)
    b3 = ax.bar(x + width, lr_time, width, label="LogReg — Time-Based Split (HONEST)", color="#10b981", alpha=0.88)

    # Annotate bar values and leakage gap (Random - Time for XGBoost)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#1f2937",
            )

    for i in range(len(metric_labels)):
        delta = xgb_random[i] - xgb_time[i]
        top = max(xgb_random[i], xgb_time[i]) + 0.07
        ax.text(
            x[i] - width / 2,
            min(top, 1.07),
            f"Δ {delta:+.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#b91c1c",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("Score")
    ax.set_title("Evaluation Rigor: Random Split (Data Leakage) vs. Strict Time-Based Split", fontweight="bold", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fontsize=8.5)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_importance_and_may2024(
    xgb_model: XGBClassifier,
    feature_cols: List[str],
    test_df: pd.DataFrame,
    test_prob: np.ndarray,
    threshold: float,
    out_path: Path,
) -> None:
    """Plot top 15 XGBoost features + real May 2024 G5 superstorm case study."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: Top 15 Feature Importances (gain)
    imp = pd.Series(xgb_model.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(15)
    axes[0].barh(imp.index, imp.values, color="#2563eb", alpha=0.88)
    axes[0].set_title("Top 15 Features (XGBoost, Time-Based)", fontweight="bold")
    axes[0].set_xlabel("Relative Importance (Gain)")
    axes[0].tick_params(axis="y", labelsize=8.5)

    # Panel B: May 2024 G5 Superstorm Case Study (2024-05-07 to 2024-05-15)
    cs = test_df[["timestamp", "kp"]].copy()
    cs["prob_24h"] = test_prob
    window = cs[(cs["timestamp"] >= "2024-05-07") & (cs["timestamp"] <= "2024-05-15")].copy()

    ax1 = axes[1]
    ax2 = ax1.twinx()

    l1 = ax1.plot(window["timestamp"], window["kp"], color="#1f2937", linewidth=1.8, label="Actual Kp Index")
    h1 = ax1.axhline(STORM_THRESHOLD_KP, color="#ef4444", linestyle="--", linewidth=1.1, label="G1 Storm (Kp = 5)")
    l2 = ax2.fill_between(
        window["timestamp"],
        window["prob_24h"],
        color="#f97316",
        alpha=0.28,
        label="Predicted P(Storm in next 24h)",
    )
    ax2.plot(window["timestamp"], window["prob_24h"], color="#ea580c", linewidth=1.4, alpha=0.9)
    h2 = ax2.axhline(threshold, color="#ea580c", linestyle=":", linewidth=1.2, label=f"Alert thr ({threshold:.2f})")

    ax1.set_title("Case Study: May 2024 G5 Superstorm (Untouched Test Set)", fontweight="bold")
    ax1.set_ylabel("Actual Kp Index", color="#1f2937")
    ax2.set_ylabel("Predicted Storm Probability (next 24h)", color="#c2410c")
    ax1.set_ylim(0, 9.8)
    ax2.set_ylim(0, 1.05)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax1.tick_params(axis="x", rotation=25)
    ax2.grid(False)

    # Combined legend
    handles = l1 + [h1, l2, h2]
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper left", fontsize=8, frameon=True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading NASA OMNI2 data and engineering strictly causal features...")
    raw_df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    df, feature_cols = engineer_features(raw_df)
    print(f"Dataset ready: {len(df):,} rows x {len(feature_cols)} features | Positive rate: {100 * df[TARGET_COL].mean():.2f}%")

    # --- Split 1: STRICT TIME-BASED SPLIT (Honest) ---
    tr_time, va_time, te_time = make_time_split(df)

    # --- Split 2: NAIVE RANDOM SPLIT (Leaky — matching approximate 66.7 / 16.6 / 16.6 sizes) ---
    tr_rand, va_rand, te_rand = make_random_split(df, target_col=TARGET_COL, test_size=0.166, val_size=0.166, random_state=42)

    results: Dict[str, Dict[str, float]] = {}

    # 1. Trivial baselines on honest Time-Based Test set
    y_test_time = te_time[TARGET_COL].values.astype(int)
    results["dummy_no_storm_time"] = compute_metrics(y_test_time, np.zeros_like(y_test_time, dtype=float), threshold=0.5)
    pers_prob = (te_time["kp"].values >= STORM_THRESHOLD_KP).astype(float)
    results["persistence_time"] = compute_metrics(y_test_time, pers_prob, threshold=0.5)

    # 2. Logistic Regression (Time-Based vs Random)
    print("\nTraining Logistic Regression (Time-Based vs. Random)...")
    results["logreg_time_honest"], y_lr_t, p_lr_t = run_logistic_regression(tr_time, va_time, te_time, feature_cols)
    results["logreg_random_leaky"], y_lr_r, p_lr_r = run_logistic_regression(tr_rand, va_rand, te_rand, feature_cols)

    # 3. XGBoost (Time-Based vs Random)
    print("Training XGBoost (Time-Based vs. Random)...")
    results["xgb_time_honest"], y_xgb_t, p_xgb_t, xgb_time_model, xgb_time_imputer = run_xgboost(
        tr_time, va_time, te_time, feature_cols
    )
    results["xgb_random_leaky"], y_xgb_r, p_xgb_r, _, _ = run_xgboost(
        tr_rand, va_rand, te_rand, feature_cols
    )

    # Save honest model locally for the future demo app (ignored by .gitignore)
    joblib.dump(
        {
            "model": xgb_time_model,
            "imputer": xgb_time_imputer,
            "feature_cols": feature_cols,
            "threshold": results["xgb_time_honest"]["threshold"],
        },
        PROJECT_ROOT / "results" / "model_xgb_time.joblib",
    )

    # Print crystal-clear comparison table
    print("\n=== Experiment Results ===")
    print(format_metrics_row("Dummy 'No Storm' (Time)", results["dummy_no_storm_time"]))
    print(format_metrics_row("Persistence (Time)", results["persistence_time"]))
    print(format_metrics_row("LogReg (Time - HONEST)", results["logreg_time_honest"]))
    print(format_metrics_row("XGBoost (Time - HONEST)", results["xgb_time_honest"]))
    print("-" * 106)
    print(format_metrics_row("LogReg (Random - LEAKY)", results["logreg_random_leaky"]))
    print(format_metrics_row("XGBoost (Random - LEAKY)", results["xgb_random_leaky"]))

    # Leakage inflation summary
    d_tss = results["xgb_random_leaky"]["tss"] - results["xgb_time_honest"]["tss"]
    d_pr = results["xgb_random_leaky"]["pr_auc"] - results["xgb_time_honest"]["pr_auc"]
    d_hss = results["xgb_random_leaky"]["hss"] - results["xgb_time_honest"]["hss"]
    print(
        f"\n>>> LEAKAGE INFLATION (XGBoost Random - Time): "
        f"TSS {d_tss:+.3f} | HSS {d_hss:+.3f} | PR-AUC {d_pr:+.3f}"
    )

    # Save metrics JSON & CSV
    with open(METRICS_DIR / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    pd.DataFrame(results).T.to_csv(METRICS_DIR / "experiment_results.csv")

    # Generate publication-quality figures
    plot_leakage_comparison(results, FIG_DIR / "03_random_vs_time_leakage.png")
    plot_pr_curves(
        {
            "XGBoost — Random (LEAKY)": (y_xgb_r, p_xgb_r),
            "XGBoost — Time (HONEST)": (y_xgb_t, p_xgb_t),
            "LogReg — Time (HONEST)": (y_lr_t, p_lr_t),
        },
        FIG_DIR / "04_pr_curves_comparison.png",
        title="Precision-Recall Curves: Honest Time Split vs. Leaky Random Split",
        binary_markers={"Persistence (Kp >= 5, Time)": (y_test_time, pers_prob)},
        baseline_prevalences={
            "No-skill (Time test)": float(np.mean(y_xgb_t)),
            "No-skill (Random test)": float(np.mean(y_xgb_r)),
        },
    )
    plot_importance_and_may2024(
        xgb_time_model,
        feature_cols,
        te_time,
        p_xgb_t,
        results["xgb_time_honest"]["threshold"],
        FIG_DIR / "05_feature_importance_and_may2024.png",
    )

    print("\nSaved metrics and figures:")
    print(f"  - {METRICS_DIR / 'experiment_results.json'}")
    print(f"  - {METRICS_DIR / 'experiment_results.csv'}")
    print(f"  - {FIG_DIR / '03_random_vs_time_leakage.png'}")
    print(f"  - {FIG_DIR / '04_pr_curves_comparison.png'}")
    print(f"  - {FIG_DIR / '05_feature_importance_and_may2024.png'}")


if __name__ == "__main__":
    main()

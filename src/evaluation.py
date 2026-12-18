"""
Phase 3: Honest Evaluation Framework for Rare-Event Space Weather Forecasting.

Provides:
  1. Rare-event metrics: TSS (True Skill Statistic), HSS (Heidke Skill Score),
     PR-AUC, ROC-AUC, Precision, Recall, Specificity, F1, and plain Accuracy
     (included specifically to show how misleading Accuracy is on imbalanced data).
  2. Threshold tuning on a validation set (never on the test set!) to maximize TSS.
  3. Two split strategies for the core HelioCast experiment:
       - make_time_split():   Strict chronological Train / Val / Test split with
                              a 24h purge gap so target windows never overlap.
       - make_random_split(): Naive shuffled split used ONLY to quantify how
                              severely temporal data leakage inflates scores.
  4. Plotting helpers for Precision-Recall curves and Random vs. Time comparisons.
"""

from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

STORM_THRESHOLD_KP = 5.0
HORIZON_HOURS = 24

# Chronological split boundaries (full solar cycle: 2014-2025)
TRAIN_END = pd.Timestamp("2021-12-31 23:00:00", tz="UTC")
VAL_START = pd.Timestamp("2022-01-02 00:00:00", tz="UTC")   # 24h purge gap after TRAIN_END
VAL_END = pd.Timestamp("2023-12-31 23:00:00", tz="UTC")
TEST_START = pd.Timestamp("2024-01-02 00:00:00", tz="UTC")  # 24h purge gap after VAL_END


def build_target_24h(df: pd.DataFrame, kp_col: str = "kp", threshold: float = STORM_THRESHOLD_KP, horizon: int = HORIZON_HOURS) -> pd.Series:
    """
    Create the binary 24-hour forecast target:
        y[t] = 1 if max(kp[t+1 ... t+horizon]) >= threshold else 0

    Rows at the very end without a full future horizon are returned as NaN so
    they can be cleanly dropped before modeling.
    """
    future_max_kp = (
        df[kp_col]
        .iloc[::-1]
        .rolling(window=horizon, min_periods=horizon)
        .max()
        .iloc[::-1]
        .shift(-1)
    )
    target = (future_max_kp >= threshold).astype(float)
    target[future_max_kp.isna()] = np.nan
    target.name = f"storm_next_{horizon}h"
    return target


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """
    Compute space-weather forecasting metrics from true binary labels and predicted probabilities.

    Key formulas:
      - Recall (TPR)      = TP / (TP + FN)   ("Of all real storms, how many did we catch?")
      - Specificity (TNR) = TN / (TN + FP)   ("Of all quiet hours, how many did we clear?")
      - TSS               = TPR + TNR - 1    (range -1 to +1; 0 = random/useless, 1 = perfect)
                            Independent of class imbalance!
      - HSS               = Heidke Skill Score (skill over random chance)
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    tss = tpr + tnr - 1.0

    # Heidke Skill Score (HSS)
    hss_num = 2.0 * (tp * tn - fn * fp)
    hss_den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = hss_num / hss_den if hss_den > 0 else 0.0

    has_both_classes = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both_classes else float("nan")
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else float("nan")

    return {
        "threshold": float(threshold),
        "tss": float(tss),
        "hss": float(hss),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tnr),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def find_best_tss_threshold(y_true: np.ndarray, y_prob: np.ndarray, num_steps: int = 199) -> Tuple[float, float]:
    """
    Search probability thresholds on a VALIDATION set to maximize TSS.
    Never call this on the test set!
    """
    best_thr, best_tss = 0.5, -1.0
    for thr in np.linspace(0.01, 0.99, num_steps):
        m = compute_metrics(y_true, y_prob, threshold=float(thr))
        if m["tss"] > best_tss:
            best_tss = m["tss"]
            best_thr = float(thr)
    return best_thr, best_tss


def make_time_split(df: pd.DataFrame, ts_col: str = "timestamp") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Strict chronological Train / Validation / Test split with 24-hour purge gaps.

    Why the purge gap matters:
      Because y[t] looks 24 hours into the future, dropping the 24 hours between
      splits guarantees zero target-window overlap between Train, Val, and Test.
    """
    ts = pd.to_datetime(df[ts_col], utc=True)
    train_df = df.loc[ts <= TRAIN_END].copy()
    val_df = df.loc[(ts >= VAL_START) & (ts <= VAL_END)].copy()
    test_df = df.loc[ts >= TEST_START].copy()

    # Safety assertions: guarantee strict ordering and >= 24h gap
    assert train_df[ts_col].max() + pd.Timedelta(hours=HORIZON_HOURS) < val_df[ts_col].min(), (
        "Leakage detected: Train and Val are closer than 24 hours!"
    )
    assert val_df[ts_col].max() + pd.Timedelta(hours=HORIZON_HOURS) < test_df[ts_col].min(), (
        "Leakage detected: Val and Test are closer than 24 hours!"
    )
    return train_df, val_df, test_df


def make_random_split(
    df: pd.DataFrame,
    target_col: str = f"storm_next_{HORIZON_HOURS}h",
    test_size: float = 0.20,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Naive stratified random split (Train / Val / Test).

    WARNING: This intentionally violates time ordering! It exists ONLY for
    Phase 5's leakage experiment comparing Random Split vs. Time-Based Split.
    """
    train_val, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target_col],
        random_state=random_state,
    )
    relative_val = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val,
        test_size=relative_val,
        stratify=train_val[target_col],
        random_state=random_state,
    )
    return train_df.copy(), val_df.copy(), test_df.copy()


def plot_pr_curves(
    curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    title: str = "Precision-Recall Curves",
    binary_markers: Dict[str, Tuple[np.ndarray, np.ndarray]] = None,
    baseline_prevalences: Dict[str, float] = None,
) -> None:
    """Plot multiple Precision-Recall curves with PR-AUC in the legend."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(7.8, 5.5))

    for label, (y_true, y_prob) in curves.items():
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        ax.plot(recall, precision, linewidth=2.0, label=f"{label} (PR-AUC = {ap:.3f})")

    if binary_markers:
        for label, (y_true, y_pred_bin) in binary_markers.items():
            m = compute_metrics(y_true, y_pred_bin, threshold=0.5)
            ax.scatter(
                [m["recall"]],
                [m["precision"]],
                marker="*",
                s=190,
                color="#dc2626",
                zorder=5,
                label=f"{label} (R={m['recall']:.2f}, P={m['precision']:.2f})",
            )

    if baseline_prevalences:
        colors = ["#374151", "#9ca3af"]
        for i, (bl_label, prev) in enumerate(baseline_prevalences.items()):
            ax.axhline(
                prev,
                color=colors[i % len(colors)],
                linestyle="--",
                linewidth=1.2,
                label=f"{bl_label} ({prev:.3f})",
            )
    else:
        first_y = next(iter(curves.values()))[0]
        prevalence = float(np.mean(first_y))
        ax.axhline(prevalence, color="#6b7280", linestyle="--", linewidth=1.2, label=f"No-skill baseline ({prevalence:.3f})")

    ax.set_xlabel("Recall (Fraction of Real Storms Caught)")
    ax.set_ylabel("Precision (Fraction of Alerts That Were Real)")
    ax.set_title(title, fontweight="bold")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.04)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def format_metrics_row(name: str, m: Dict[str, float]) -> str:
    """Pretty-print one line of key evaluation metrics."""
    return (
        f"  {name:26s} | TSS: {m['tss']:+.3f} | HSS: {m['hss']:+.3f} "
        f"| PR-AUC: {m['pr_auc']:.3f} | Recall: {m['recall']:.3f} "
        f"| Prec: {m['precision']:.3f} | Acc: {m['accuracy']:.3f}"
    )


def _self_check() -> None:
    """Run Phase 3 verification on the real 2014-2025 OMNI2 dataset."""
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "processed" / "omni2_hourly.csv"
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df["storm_next_24h"] = build_target_24h(df)
    df = df.dropna(subset=["storm_next_24h"]).reset_index(drop=True)
    df["storm_next_24h"] = df["storm_next_24h"].astype(int)

    # 1. Verify strict time-based split & purge gaps
    train_df, val_df, test_df = make_time_split(df)
    print("=== Strict Time-Based Split (24h Purge Gap Verified) ===")
    for label, part in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        pos_pct = 100.0 * part["storm_next_24h"].mean()
        print(
            f"  {label:5s}: {part['timestamp'].min().date()} -> {part['timestamp'].max().date()} "
            f"| {len(part):>6,} rows | {pos_pct:5.2f}% storm"
        )

    gap_tv = (val_df["timestamp"].min() - train_df["timestamp"].max()).total_seconds() / 3600
    gap_vt = (test_df["timestamp"].min() - val_df["timestamp"].max()).total_seconds() / 3600
    print(f"  Purge gaps: Train->Val = {gap_tv:.0f}h, Val->Test = {gap_vt:.0f}h (both > 24h OK)")

    # 2. Show WHY plain accuracy lies using two trivial baselines on the Test set
    y_test = test_df["storm_next_24h"].values
    always_zero_prob = np.zeros_like(y_test, dtype=float)
    # Persistence baseline: "If a storm is happening RIGHT NOW (Kp >= 5), predict storm in next 24h"
    persistence_prob = (test_df["kp"].values >= STORM_THRESHOLD_KP).astype(float)

    print("\n=== Baseline Sanity Check on Untouched Test Set (2024–2025) ===")
    m_dummy = compute_metrics(y_test, always_zero_prob, threshold=0.5)
    m_pers = compute_metrics(y_test, persistence_prob, threshold=0.5)
    print(format_metrics_row("Always Predict 'No Storm'", m_dummy))
    print(format_metrics_row("Persistence (Kp_now >= 5)", m_pers))

    # Quick synthetic check: perfect predictor should score TSS = +1.0, HSS = +1.0
    m_perf = compute_metrics(y_test, y_test.astype(float), threshold=0.5)
    assert np.isclose(m_perf["tss"], 1.0) and np.isclose(m_perf["hss"], 1.0)
    assert np.isclose(m_dummy["tss"], 0.0)
    print(format_metrics_row("Perfect Oracle (check)", m_perf))
    print("\nAll Phase 3 evaluation checks PASSED!")


if __name__ == "__main__":
    _self_check()

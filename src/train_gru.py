"""
Phase 6b: PyTorch GRU Sequence Model (Strict Time-Based Split vs. Tabular Models).

Unlike Logistic Regression and XGBoost (which read hand-crafted rolling summaries
at hour `t`), the GRU ingests the raw **last 24 hours of multivariate solar-wind
and geomagnetic measurements** `[t-23, ..., t]` directly and learns temporal
dynamics end-to-end.

Fairness guarantees:
  - Uses the EXACT same chronological Train / Val / Test split with 25h purge gaps.
  - Sequences NEVER cross a split boundary (built separately per split).
  - Median imputation & StandardScaler are fit strictly on Train ONLY.
  - Early stopping monitors Validation PR-AUC; alert threshold is tuned strictly
    on Validation to maximize TSS, then frozen for a single untouched Test eval.

Outputs:
  - results/metrics/gru_results.json
  - results/figures/09_all_models_comparison.png
  - Updates results/test_predictions.csv with a `gru_prob` column for Streamlit.
"""

import json
import random
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from evaluation import (
    HORIZON_HOURS,
    build_target_24h,
    compute_metrics,
    find_best_tss_threshold,
    format_metrics_row,
    make_time_split,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "omni2_hourly.csv"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
DEMO_PREDS_PATH = PROJECT_ROOT / "results" / "test_predictions.csv"

SEQ_LEN = 24  # Look back 24 hours [t-23 ... t] to forecast next 24 hours [t+1 ... t+24]
TARGET_COL = f"storm_next_{HORIZON_HOURS}h"

RAW_SEQ_FEATURES = [
    "b_mag_avg",
    "bx_gse",
    "by_gse",
    "bz_gse",
    "by_gsm",
    "bz_gsm",
    "bz_south",
    "vb_south",
    "pressure_bz_south",
    "clock_sin",
    "clock_cos",
    "proton_temp",
    "proton_density",
    "sw_speed",
    "flow_pressure",
    "electric_field",
    "plasma_beta",
    "alfven_mach",
    "kp",
    "sunspot_num",
    "dst_index",
    "ae_index",
    "ap_index",
    "f107_index",
    "doy_sin",
    "doy_cos",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_sequence_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Create minimal causal base features (no hand-crafted rolling summaries!) + 24h target."""
    df = raw_df.sort_values("timestamp").reset_index(drop=True).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    base_cols = [
        "b_mag_avg", "bx_gse", "by_gse", "bz_gse", "by_gsm", "bz_gsm",
        "proton_temp", "proton_density", "sw_speed", "flow_pressure",
        "electric_field", "plasma_beta", "alfven_mach", "kp",
        "sunspot_num", "dst_index", "ae_index", "ap_index", "f107_index",
    ]
    for col in base_cols:
        df[col] = df[col].ffill(limit=6)

    df["bz_south"] = np.maximum(0.0, -df["bz_gsm"])
    df["vb_south"] = df["sw_speed"] * df["bz_south"]
    df["pressure_bz_south"] = df["flow_pressure"] * df["bz_south"]
    clock_angle = np.arctan2(df["by_gsm"], df["bz_gsm"])
    df["clock_sin"] = np.sin(clock_angle)
    df["clock_cos"] = np.cos(clock_angle)

    doy = df["timestamp"].dt.dayofyear
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    df[TARGET_COL] = build_target_24h(df)
    # Match exact starting row of features.py (drop first 24 rows & rows with NaN target)
    df = df.iloc[24:].dropna(subset=[TARGET_COL]).reset_index(drop=True)
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df


def build_sequences(
    X: np.ndarray,
    y: np.ndarray,
    timestamps: pd.Series,
    seq_len: int = SEQ_LEN,
) -> Tuple[np.ndarray, np.ndarray, pd.Series]:
    """Build sliding 24-hour causal windows [t-seq_len+1 ... t] inside ONE split."""
    n = len(X)
    # Use numpy sliding_window_view for zero-copy speed, then copy to contiguous float32
    windows = np.lib.stride_tricks.sliding_window_view(X, window_shape=seq_len, axis=0)
    # sliding_window_view puts window axis last -> transpose to (N, seq_len, features)
    X_seq = np.ascontiguousarray(windows.transpose(0, 2, 1), dtype=np.float32)
    y_seq = y[seq_len - 1:].astype(np.float32)
    ts_seq = timestamps.iloc[seq_len - 1:].reset_index(drop=True)
    assert len(X_seq) == len(y_seq) == len(ts_seq)
    return X_seq, y_seq, ts_seq


class StormGRU(nn.Module):
    """Compact 2-layer GRU classifier for rare-event storm forecasting."""

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden).squeeze(-1)


def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            probs = torch.sigmoid(model(xb)).cpu().numpy()
            preds.append(probs)
    return np.concatenate(preds)


def plot_all_models_comparison(exp_results: dict, gru_metrics: dict, out_path: Path) -> None:
    """Compare ALL honest time-based models side-by-side (plus leaky XGBoost for reference)."""
    sns.set_theme(style="whitegrid", context="notebook")
    models = [
        ("Persistence\n(Time)", exp_results["persistence_time"], "#94a3b8"),
        ("LogReg\n(Time — Honest)", exp_results["logreg_time_honest"], "#10b981"),
        ("XGBoost\n(Time — Honest)", exp_results["xgb_time_honest"], "#2563eb"),
        ("GRU (24h seq)\n(Time — Honest)", gru_metrics, "#7c3aed"),
        ("XGBoost\n(Random — LEAKY)", exp_results["xgb_random_leaky"], "#ef4444"),
    ]

    metrics = [("tss", "TSS"), ("hss", "HSS"), ("pr_auc", "PR-AUC"), ("f1", "F1")]
    x = np.arange(len(metrics))
    width = 0.16

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    for i, (label, m, color) in enumerate(models):
        vals = [m[k] for k, _ in metrics]
        offset = (i - (len(models) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=label.replace("\n", " "), color=color, alpha=0.9)
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([ml for _, ml in metrics], fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("Honest Time-Based Benchmark: Tabular vs. Sequence (GRU) vs. Leaky Random", fontweight="bold", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, fontsize=8.5)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    set_seed(42)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training PyTorch GRU on device: {device}")

    raw_df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    df = prepare_sequence_frame(raw_df)
    tr_df, va_df, te_df = make_time_split(df)

    # Fit imputer & scaler STRICTLY on Train
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_tr = scaler.fit_transform(imputer.fit_transform(tr_df[RAW_SEQ_FEATURES]))
    X_va = scaler.transform(imputer.transform(va_df[RAW_SEQ_FEATURES]))
    X_te = scaler.transform(imputer.transform(te_df[RAW_SEQ_FEATURES]))

    # Build causal 24h windows strictly inside each split (zero boundary crossing)
    X_tr_seq, y_tr_seq, _ = build_sequences(X_tr, tr_df[TARGET_COL].values, tr_df["timestamp"])
    X_va_seq, y_va_seq, _ = build_sequences(X_va, va_df[TARGET_COL].values, va_df["timestamp"])
    X_te_seq, y_te_seq, ts_te_seq = build_sequences(X_te, te_df[TARGET_COL].values, te_df["timestamp"])

    print(f"Sequence shapes -> Train: {X_tr_seq.shape} | Val: {X_va_seq.shape} | Test: {X_te_seq.shape}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_seq)),
        batch_size=256,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va_seq), torch.from_numpy(y_va_seq)),
        batch_size=512,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_te_seq), torch.from_numpy(y_te_seq)),
        batch_size=512,
        shuffle=False,
    )

    pos = max(1.0, float(y_tr_seq.sum()))
    neg = float(len(y_tr_seq) - pos)
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=device)

    model = StormGRU(input_size=len(RAW_SEQ_FEATURES), hidden_size=64, num_layers=2, dropout=0.25).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_pr_auc = -1.0
    best_epoch = 0
    best_state = None
    patience = 4
    no_improve = 0
    max_epochs = 18

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)

        avg_loss = total_loss / len(X_tr_seq)
        val_prob = predict_probs(model, val_loader, device)
        val_pr = float(average_precision_score(y_va_seq, val_prob))
        scheduler.step(val_pr)
        print(f"  Epoch {epoch:02d}/{max_epochs} | train_loss: {avg_loss:.4f} | val_PR-AUC: {val_pr:.4f}")

        if val_pr > best_pr_auc:
            best_pr_auc = val_pr
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (best epoch: {best_epoch}, val PR-AUC: {best_pr_auc:.4f})")
                break

    model.load_state_dict(best_state)
    val_prob = predict_probs(model, val_loader, device)
    test_prob = predict_probs(model, test_loader, device)

    best_thr, _ = find_best_tss_threshold(y_va_seq, val_prob)
    gru_metrics = compute_metrics(y_te_seq, test_prob, threshold=best_thr)
    gru_metrics["best_epoch"] = int(best_epoch)
    gru_metrics["val_pr_auc"] = float(best_pr_auc)
    gru_metrics["seq_len"] = SEQ_LEN

    print("\n=== GRU Test Set Results (Untouched 2024–2025, 24h sequence) ===")
    print(format_metrics_row("GRU 24h seq (Time-HONEST)", gru_metrics))

    with open(METRICS_DIR / "gru_results.json", "w", encoding="utf-8") as f:
        json.dump(gru_metrics, f, indent=2)

    # Save model weights locally (gitignored *.pt)
    torch.save(best_state, PROJECT_ROOT / "results" / "model_gru_time.pt")

    # Merge GRU predictions into results/test_predictions.csv for the Streamlit demo
    if DEMO_PREDS_PATH.exists():
        demo_df = pd.read_csv(DEMO_PREDS_PATH, parse_dates=["timestamp"])
        demo_df["timestamp"] = pd.to_datetime(demo_df["timestamp"], utc=True)
        gru_map = pd.DataFrame({"timestamp": ts_te_seq, "gru_prob": np.round(test_prob, 5)})
        demo_df = demo_df.drop(columns=["gru_prob"], errors="ignore").merge(gru_map, on="timestamp", how="left")
        demo_df.to_csv(DEMO_PREDS_PATH, index=False)
        print(f"Updated demo predictions with gru_prob: {DEMO_PREDS_PATH}")

    # Load existing experiment results & generate comparison chart
    with open(METRICS_DIR / "experiment_results.json", "r", encoding="utf-8") as f:
        exp_results = json.load(f)
    fig_path = FIG_DIR / "09_all_models_comparison.png"
    plot_all_models_comparison(exp_results, gru_metrics, fig_path)
    print(f"Saved chart: {fig_path}")


if __name__ == "__main__":
    main()

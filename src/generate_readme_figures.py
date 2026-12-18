"""
Generate supplementary publication-grade figures for the HelioCast README:
  - 06_confusion_matrices.png: Dummy vs Persistence vs Honest XGBoost vs Leaky XGBoost
  - 07_storm_vs_quiet_distributions.png: Physical solar-wind shifts before storms
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from evaluation import build_target_24h

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "omni2_hourly.csv"
METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "experiment_results.json"
FIG_DIR = PROJECT_ROOT / "results" / "figures"


def plot_confusion_matrices(results: dict, out_path: Path) -> None:
    sns.set_theme(style="white", context="notebook")
    panels = [
        ("dummy_no_storm_time", "Dummy 'No Storm' (Time Test)\nAcc: 0.859 | TSS: 0.000", "#64748b"),
        ("persistence_time", "Persistence Kp >= 5 (Time Test)\nAcc: 0.896 | TSS: 0.279", "#f59e0b"),
        ("xgb_time_honest", "XGBoost — Time Split (HONEST)\nRecall: 0.677 | TSS: 0.517", "#2563eb"),
        ("xgb_random_leaky", "XGBoost — Random Split (LEAKY)\nRecall: 0.944 | TSS: 0.831", "#dc2626"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    cmaps = ["Greys", "YlOrBr", "Blues", "Reds"]

    for ax, (key, title, _), cmap in zip(axes.ravel(), panels, cmaps):
        m = results[key]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

        labels = np.array(
            [[f"{cm[r, c]:,}\n({cm_pct[r, c]:.1f}%)" for c in range(2)] for r in range(2)]
        )
        sns.heatmap(
            cm_pct,
            annot=labels,
            fmt="",
            cmap=cmap,
            vmin=0,
            vmax=100,
            cbar=False,
            linewidths=1.2,
            linecolor="white",
            annot_kws={"fontsize": 10.5, "fontweight": "bold"},
            ax=ax,
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xticklabels(["Quiet (0)", "Storm (1)"], fontsize=9.5)
        ax.set_yticklabels(["Quiet (0)", "Storm (1)"], fontsize=9.5, rotation=0)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual (next 24h)")

    fig.suptitle(
        "Confusion Matrices (Row-Normalized % and Raw Hour Counts)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_solar_wind_distributions(out_path: Path) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    df["storm_next_24h"] = build_target_24h(df)
    df = df.dropna(subset=["storm_next_24h"]).copy()
    df["label"] = np.where(df["storm_next_24h"] == 1, "Pre-Storm (next 24h)", "Quiet (next 24h)")

    specs = [
        ("sw_speed", "Solar Wind Speed (km/s)", (250, 850)),
        ("bz_gsm", "IMF Bz GSM (nT) — negative = southward", (-20, 15)),
        ("dst_index", "Dst Index (nT) — more negative = stronger ring current", (-120, 40)),
        ("flow_pressure", "Dynamic Flow Pressure (nPa)", (0, 12)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    palette = {"Quiet (next 24h)": "#3b82f6", "Pre-Storm (next 24h)": "#ef4444"}

    for ax, (col, xlabel, xlim) in zip(axes.ravel(), specs):
        sub = df[[col, "label"]].dropna()
        sub = sub[(sub[col] >= xlim[0]) & (sub[col] <= xlim[1])]
        sns.kdeplot(
            data=sub,
            x=col,
            hue="label",
            common_norm=False,
            fill=True,
            alpha=0.32,
            linewidth=1.8,
            palette=palette,
            ax=ax,
        )
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel("Density")
        ax.set_xlim(xlim)
        ax.set_title(f"{col} — Quiet vs. Pre-Storm", fontsize=10.5, fontweight="bold")
        if ax.get_legend() is not None:
            ax.get_legend().set_title(None)

    fig.suptitle(
        "Physical Signatures of Upcoming Geomagnetic Storms (NASA OMNI2, 2014–2025)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        results = json.load(f)

    cm_path = FIG_DIR / "06_confusion_matrices.png"
    dist_path = FIG_DIR / "07_storm_vs_quiet_distributions.png"

    plot_confusion_matrices(results, cm_path)
    plot_solar_wind_distributions(dist_path)
    print(f"Saved:\n  - {cm_path}\n  - {dist_path}")


if __name__ == "__main__":
    main()

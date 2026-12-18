"""
Phase 1: Explore NASA OMNI2 hourly space-weather data and visualize storm rarity.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "omni2_hourly.csv"
FIG_DIR = PROJECT_ROOT / "results" / "figures"

STORM_THRESHOLD_KP = 5.0  # NOAA G1 (minor) geomagnetic storm threshold: Kp >= 5


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    df["year"] = df["timestamp"].dt.year
    df["is_storm_now"] = (df["kp"] >= STORM_THRESHOLD_KP).astype(float)
    df.loc[df["kp"].isna(), "is_storm_now"] = float("nan")

    print("=== HelioCast Dataset Overview ===")
    print(f"Rows:       {len(df):,} hours")
    print(f"Date range: {df['timestamp'].min().date()} to {df['timestamp'].max().date()}")

    print("\n=== Missing Values (%) ===")
    missing = (df.drop(columns=["timestamp", "year", "is_storm_now"]).isna().mean() * 100).sort_values(ascending=False)
    for col, pct in missing.items():
        print(f"  {col:16s}: {pct:5.1f}%")

    # Current-hour storm rarity
    valid_kp = df.dropna(subset=["kp"])
    storm_hours = int((valid_kp["kp"] >= STORM_THRESHOLD_KP).sum())
    total_valid = len(valid_kp)
    print(f"\n=== Storm Rarity (Current Hour Kp >= {STORM_THRESHOLD_KP}) ===")
    print(f"  Storm hours: {storm_hours:,} / {total_valid:,} ({100 * storm_hours / total_valid:.2f}%)")

    # 24-hour ahead target preview (will any storm happen in the NEXT 24 hours?)
    # Shift backwards by 1..24 hours using a reversed rolling max
    future_max_kp_24h = (
        df["kp"].iloc[::-1].rolling(window=24, min_periods=1).max().iloc[::-1].shift(-1)
    )
    valid_target = future_max_kp_24h.dropna()
    pos_24h = int((valid_target >= STORM_THRESHOLD_KP).sum())
    print(f"\n=== Forecast Target Preview (Storm in NEXT 24h: max Kp >= {STORM_THRESHOLD_KP}) ===")
    print(f"  Positive hours: {pos_24h:,} / {len(valid_target):,} ({100 * pos_24h / len(valid_target):.2f}%)")

    # Yearly breakdown
    df["storm_next_24h"] = (future_max_kp_24h >= STORM_THRESHOLD_KP).astype(float)
    df.loc[future_max_kp_24h.isna(), "storm_next_24h"] = float("nan")
    yearly = df.groupby("year").agg(
        hours=("kp", "count"),
        storm_now_pct=("is_storm_now", lambda s: 100 * s.mean()),
        storm_24h_pct=("storm_next_24h", lambda s: 100 * s.mean()),
        max_kp=("kp", "max"),
    )
    print("\n=== Yearly Storm Activity ===")
    print(yearly.to_string(float_format=lambda x: f"{x:5.2f}"))

    # Figure 1: Daily max Kp timeline highlighting G1+ storms
    daily_max_kp = df.set_index("timestamp")["kp"].resample("D").max()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(daily_max_kp.index, daily_max_kp.values, linewidth=0.7, color="#3b82f6", alpha=0.85, label="Daily max Kp")
    ax.axhline(STORM_THRESHOLD_KP, color="#ef4444", linestyle="--", linewidth=1.2, label="G1 Storm threshold (Kp = 5)")
    storm_days = daily_max_kp[daily_max_kp >= STORM_THRESHOLD_KP]
    ax.scatter(storm_days.index, storm_days.values, color="#ef4444", s=12, zorder=4, label=f"Storm days ({len(storm_days):,})")
    ax.set_title("HelioCast: Geomagnetic Activity Over Time (NASA OMNI2, 2014–2025)", fontweight="bold")
    ax.set_ylabel("Daily Max Kp Index")
    ax.set_xlabel("Date")
    ax.set_ylim(0, 10.6)
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=9)
    plt.tight_layout()
    fig1_path = FIG_DIR / "01_storm_timeline.png"
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)

    # Figure 2: Side-by-side yearly storm % (showing solar cycle!) + missing values
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))

    axes[0].bar(yearly.index, yearly["storm_24h_pct"], color="#f97316", alpha=0.9)
    axes[0].set_title("24h Storm Target Rate by Year (%)", fontweight="bold")
    axes[0].set_ylabel("% of Hours with Storm in Next 24h")
    axes[0].set_xlabel("Year")
    axes[0].set_xticks(yearly.index)
    axes[0].tick_params(axis="x", rotation=45)

    # Key model candidate features missingness
    key_cols = [
        "bz_gsm", "by_gsm", "b_mag_avg", "sw_speed", "proton_density",
        "proton_temp", "flow_pressure", "electric_field", "dst_index",
        "ae_index", "kp", "sunspot_num", "f107_index",
    ]
    miss_plot = (df[key_cols].isna().mean() * 100).sort_values()
    colors = ["#ef4444" if v > 20 else "#3b82f6" for v in miss_plot.values]
    axes[1].barh(miss_plot.index, miss_plot.values, color=colors, alpha=0.85)
    axes[1].set_title("Missing Data (%) in Key Features", fontweight="bold")
    axes[1].set_xlabel("Missing %")

    plt.tight_layout()
    fig2_path = FIG_DIR / "02_solar_cycle_and_missingness.png"
    fig.savefig(fig2_path, dpi=150)
    plt.close(fig)

    print(f"\nSaved plots:\n  - {fig1_path}\n  - {fig2_path}")


if __name__ == "__main__":
    main()

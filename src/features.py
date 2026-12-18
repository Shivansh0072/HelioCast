"""
Phase 4: Strictly Causal Feature Engineering for HelioCast.

All features at hour `t` use ONLY data available at or before hour `t`
(no backward fill, no centered rolling windows, no future peeking!).
"""

from typing import List, Tuple
import numpy as np
import pandas as pd

from evaluation import build_target_24h, HORIZON_HOURS, STORM_THRESHOLD_KP

BASE_FEATURES = [
    "b_mag_avg",
    "bx_gse",
    "by_gse",
    "bz_gse",
    "by_gsm",
    "bz_gsm",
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
]


def engineer_features(
    raw_df: pd.DataFrame,
    horizon: int = HORIZON_HOURS,
    threshold: float = STORM_THRESHOLD_KP,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build physics-informed, strictly past-only features and the 24h target.

    Returns:
        (featured_df, feature_columns)
    """
    df = raw_df.sort_values("timestamp").reset_index(drop=True).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    # Short causal forward-fill ONLY (never bfill, which leaks the future!).
    # Remaining rare gaps (>6h) are imputed later using the TRAIN median only.
    for col in BASE_FEATURES:
        if col in df.columns:
            df[col] = df[col].ffill(limit=6)

    # --- Physics-informed space-weather couplings ---
    # Southward IMF Bz (negative GSM Bz) reconnects with Earth's magnetosphere
    df["bz_south"] = np.maximum(0.0, -df["bz_gsm"])
    # Solar wind electric-field coupling proxy: V * B_south
    df["vb_south"] = df["sw_speed"] * df["bz_south"]
    # Dynamic pressure * B_south (energy input proxy)
    df["pressure_bz_south"] = df["flow_pressure"] * df["bz_south"]
    # IMF clock angle (sin/cos avoids wrap-around discontinuity at +/-pi)
    clock_angle = np.arctan2(df["by_gsm"], df["bz_gsm"])
    df["clock_sin"] = np.sin(clock_angle)
    df["clock_cos"] = np.cos(clock_angle)

    # --- Seasonal geometry (Russell-McPherron equinox storm peak effect) ---
    doy = df["timestamp"].dt.dayofyear
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    # --- Rolling statistics (strictly past-only windows ending at t) ---
    rolling_specs = {
        "bz_gsm": [("mean", [3, 6, 12, 24]), ("min", [6, 24])],
        "bz_south": [("sum", [6, 12, 24]), ("max", [6, 24])],
        "vb_south": [("mean", [6, 24]), ("sum", [12, 24])],
        "sw_speed": [("mean", [6, 24]), ("max", [12, 24])],
        "b_mag_avg": [("mean", [6, 24]), ("max", [12, 24])],
        "dst_index": [("mean", [6, 24]), ("min", [6, 24])],
        "ae_index": [("mean", [6, 24]), ("max", [6, 24])],
        "kp": [("mean", [6, 12, 24]), ("max", [6, 24])],
        "flow_pressure": [("mean", [6, 24]), ("max", [12])],
        "electric_field": [("mean", [6, 24]), ("max", [12])],
    }

    new_cols = {}
    for col, ops in rolling_specs.items():
        series = df[col]
        for op, windows in ops:
            for w in windows:
                r = series.rolling(window=w, min_periods=1)
                new_cols[f"{col}_{op}_{w}h"] = getattr(r, op)()

    # --- Short-term lags & trends (changes up to t) ---
    for col in ["kp", "dst_index", "bz_gsm", "sw_speed", "ae_index", "b_mag_avg"]:
        for lag in (3, 6):
            lagged = df[col].shift(lag)
            new_cols[f"{col}_lag{lag}h"] = lagged
            new_cols[f"{col}_diff{lag}h"] = df[col] - lagged

    new_cols["sw_speed_diff24h"] = df["sw_speed"] - df["sw_speed"].shift(24)
    new_cols["dst_index_diff24h"] = df["dst_index"] - df["dst_index"].shift(24)

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    # --- Build 24h ahead binary target ---
    target_col = f"storm_next_{horizon}h"
    df[target_col] = build_target_24h(df, kp_col="kp", threshold=threshold, horizon=horizon)

    # Identify all feature columns (exclude timestamp, raw kp_raw, and target)
    exclude = {"timestamp", "kp_raw", target_col}
    feature_cols = [c for c in df.columns if c not in exclude]

    # Drop first 24h (incomplete lag/rolling history) and last 24h (incomplete target)
    df = df.iloc[24:].dropna(subset=[target_col]).reset_index(drop=True)
    df[target_col] = df[target_col].astype(int)

    return df, feature_cols

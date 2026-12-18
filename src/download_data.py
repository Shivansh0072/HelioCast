"""
Download and parse NASA OMNI2 hourly solar-wind & geomagnetic data.

Data source:
    https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_YYYY.dat
Format specification:
    https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text
"""

from pathlib import Path
import requests
import numpy as np
import pandas as pd

BASE_URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni"
START_YEAR = 2014
END_YEAR = 2025

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Verified 0-based column indices from NASA's official omni2.text format spec:
# (word_number - 1): (column_name, fill_value)
OMNI_COLUMNS = {
    0: ("year", None),
    1: ("doy", None),
    2: ("hour", None),
    8: ("b_mag_avg", 999.9),        # |B| average magnitude (nT)
    12: ("bx_gse", 999.9),          # Bx GSE/GSM (nT)
    13: ("by_gse", 999.9),          # By GSE (nT)
    14: ("bz_gse", 999.9),          # Bz GSE (nT)
    15: ("by_gsm", 999.9),          # By GSM (nT)
    16: ("bz_gsm", 999.9),          # Bz GSM (nT) — key storm driver
    22: ("proton_temp", 9999999.0), # Proton temperature (K)
    23: ("proton_density", 999.9),  # Proton density (N/cm^3)
    24: ("sw_speed", 9999.0),       # Solar wind plasma speed (km/s)
    28: ("flow_pressure", 99.99),   # Dynamic flow pressure (nPa)
    35: ("electric_field", 999.99), # Electric field (mV/m)
    36: ("plasma_beta", 999.99),    # Plasma beta
    37: ("alfven_mach", 999.9),     # Alfven Mach number
    38: ("kp_raw", 99),             # 10 * Kp (e.g., 50 = Kp 5.0, 47 = 5-)
    39: ("sunspot_num", 999),       # Sunspot number (version 2)
    40: ("dst_index", 99999),       # Dst index (nT)
    41: ("ae_index", 9999),         # AE index (nT)
    49: ("ap_index", 999),          # ap index (nT)
    50: ("f107_index", 999.9),      # F10.7 solar radio flux (sfu)
}


def download_year(year: int) -> Path:
    """Download one yearly OMNI2 ASCII file if not already cached locally."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"omni2_{year}.dat"
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"  [cached] {out_path.name}")
        return out_path

    url = f"{BASE_URL}/omni2_{year}.dat"
    print(f"  [downloading] {url}")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    out_path.write_bytes(resp.content)
    return out_path


def parse_omni_file(path: Path) -> pd.DataFrame:
    """Parse a single OMNI2 yearly whitespace-delimited file into a DataFrame."""
    col_indices = list(OMNI_COLUMNS.keys())
    col_names = [OMNI_COLUMNS[i][0] for i in col_indices]

    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        usecols=col_indices,
        names=col_names,
    )

    # Replace NASA fill values with NaN
    for idx, (name, fill_val) in OMNI_COLUMNS.items():
        if fill_val is not None:
            # Handle float representation quirks safely
            mask = np.isclose(df[name].astype(float), float(fill_val), rtol=0, atol=1e-6)
            df.loc[mask, name] = np.nan

    # Build proper UTC timestamp from year, day-of-year (1-indexed), and hour
    base = pd.to_datetime(df["year"].astype(int).astype(str) + "-01-01", utc=True)
    df["timestamp"] = (
        base
        + pd.to_timedelta(df["doy"].astype(int) - 1, unit="D")
        + pd.to_timedelta(df["hour"].astype(int), unit="h")
    )

    # Decode Kp index (OMNI stores Kp * 10, e.g., 50 -> 5.0, 47 -> 4.7 ~ 5-)
    df["kp"] = df["kp_raw"] / 10.0

    ordered_cols = ["timestamp"] + [c for c in col_names if c not in ("year", "doy", "hour")] + ["kp"]
    return df[ordered_cols]


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading NASA OMNI2 hourly data ({START_YEAR}-{END_YEAR})...")

    frames = []
    for year in range(START_YEAR, END_YEAR + 1):
        dat_path = download_year(year)
        frames.append(parse_omni_file(dat_path))

    full_df = pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)

    # Save cleaned hourly table
    out_csv = PROCESSED_DIR / "omni2_hourly.csv"
    full_df.to_csv(out_csv, index=False)

    print(f"\nSaved: {out_csv}")
    print(f"Shape: {full_df.shape[0]:,} hourly rows x {full_df.shape[1]} columns")
    print(f"Range: {full_df['timestamp'].min()} -> {full_df['timestamp'].max()}")


if __name__ == "__main__":
    main()

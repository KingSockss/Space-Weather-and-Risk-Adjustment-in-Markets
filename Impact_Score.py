#!/usr/bin/env python3
"""
Build a combined solar-wind impact dataset, a score-only time series, and
stacked synchronized plots from the DSCOVR + DST outputs already downloaded.

Inputs (preferred):
- dscovr_1m_build/output/essentials.parquet
- dscovr_1m_build/output/essentials.csv
- dst_output/dst_provisional_hourly.parquet
- dst_output/dst_provisional_hourly.csv

Fallback inputs:
- essentials.csv
- dst_provisional_hourly.csv

Outputs:
- impact_output/combined_impact_dataset.csv
- impact_output/impact_score_only.csv
- impact_output/impact_variables_plot.html

What gets computed:
Raw/context:
- time, Bz, By, Bt, Speed, Density, DST

Derived physics terms:
- Bs = max(0, -Bz)
- clock_angle_rad = atan2(By, Bz)
- clock_angle_deg
- B_transverse = sqrt(By^2 + Bz^2)
- Pdyn_raw = Density * Speed^2
- Ey_raw = Speed * Bs
- Newell_raw = Speed^(4/3) * B_transverse^(2/3) * sin(theta/2)^(8/3)
- Akasofu_raw = Speed * B_transverse^2 * sin(theta/2)^4
- dBz_dt, dBy_dt, abs_dBz_dt, abs_dBy_dt

Normalized terms:
- Ey_norm
- Pdyn_norm
- Newell_norm
- abs_dBz_dt_norm
- abs_dBy_dt_norm

Impact model:
- I_raw = w1*Ey_norm + w2*Pdyn_norm + w3*Newell_norm
          + w4*abs_dBz_dt_norm + w5*abs_dBy_dt_norm
- ImpactScore = 100 / (1 + exp(-I_raw))

Notes:
- DST is merged in as contextual raw data only.
- DST is hourly, aligned onto the minute series using backward asof merge.
- Normalization uses z-score with safeguards and optional clipping.
- Missing core solar-wind inputs leave ImpactScore blank.
- Plot is downsampled if necessary for HTML performance.
"""

from __future__ import annotations

from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ============================================================
# PATHS / SETTINGS
# ============================================================

REPO_ROOT = Path(__file__).resolve().parent

# Preferred repo-style paths
ESSENTIALS_PARQUET = REPO_ROOT / "dscovr_1m_build" / "output" / "essentials.parquet"
ESSENTIALS_CSV = REPO_ROOT / "dscovr_1m_build" / "output" / "essentials.csv"

DST_PARQUET = REPO_ROOT / "dst_output" / "dst_provisional_hourly.parquet"
DST_CSV = REPO_ROOT / "dst_output" / "dst_provisional_hourly.csv"

# Fallback local files
LOCAL_ESSENTIALS_CSV = REPO_ROOT / "essentials.csv"
LOCAL_DST_CSV = REPO_ROOT / "dst_provisional_hourly.csv"

# Output folder
OUTPUT_DIR = REPO_ROOT / "impact_output"
FULL_OUT = OUTPUT_DIR / "combined_impact_dataset.csv"
SCORE_OUT = OUTPUT_DIR / "impact_score_only.csv"
PLOT_OUT = OUTPUT_DIR / "impact_variables_plot.html"

# Weights for impact model
W1 = 1.0  # Ey
W2 = 1.0  # Pdyn
W3 = 1.0  # Newell
W4 = 1.0  # |dBz/dt|
W5 = 1.0  # |dBy/dt|

# Clip z-scores to reduce extreme outlier domination
CLIP_ZSCORE = 6.0

# If True, fill missing DST forward after merge_asof
FILL_DST_FORWARD = True

# Plot settings
PLOT_MAX_POINTS = 60000
PLOT_LINE_WIDTH = 1.0
PLOT_TEMPLATE = "plotly_dark"
PLOT_TITLE = "Solar Wind Impact Variables and Impact Score"


# ============================================================
# HELPERS
# ============================================================

def load_table(*paths: Path) -> pd.DataFrame:
    """
    Load the first existing parquet/csv from the provided paths.
    """
    for path in paths:
        if path.exists():
            suffix = path.suffix.lower()
            if suffix == ".parquet":
                return pd.read_parquet(path)
            if suffix == ".csv":
                return pd.read_csv(path)
    checked = "\n".join(str(p) for p in paths)
    raise FileNotFoundError(f"No input file found. Checked:\n{checked}")


def normalize_time_utc_ns(series: pd.Series) -> pd.Series:
    out = pd.to_datetime(series, utc=True, errors="coerce")
    return out.astype("datetime64[ns, UTC]")


def safe_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def zscore(series: pd.Series, clip: float | None = CLIP_ZSCORE) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    mu = s.mean(skipna=True)
    sigma = s.std(skipna=True, ddof=0)

    if pd.isna(sigma) or sigma == 0:
        out = pd.Series(np.nan, index=s.index, dtype=float)
    else:
        out = (s - mu) / sigma

    if clip is not None:
        out = out.clip(lower=-clip, upper=clip)

    return out


def sigmoid(x: pd.Series | np.ndarray) -> pd.Series:
    if isinstance(x, pd.Series):
        values = x.to_numpy(dtype=float)
        values = np.clip(values, -60.0, 60.0)
        return pd.Series(1.0 / (1.0 + np.exp(-values)), index=x.index)

    values = np.asarray(x, dtype=float)
    values = np.clip(values, -60.0, 60.0)
    return pd.Series(1.0 / (1.0 + np.exp(-values)))


# ============================================================
# LOADERS
# ============================================================

def load_essentials() -> pd.DataFrame:
    df = load_table(ESSENTIALS_PARQUET, ESSENTIALS_CSV, LOCAL_ESSENTIALS_CSV)

    required = ["time", "Bz", "By", "Bt", "Speed", "Density"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"Essentials file is missing required columns: {missing}")

    df["time"] = normalize_time_utc_ns(df["time"])
    df = safe_numeric(df, ["Bz", "By", "Bt", "Speed", "Density"])
    df = (
        df.dropna(subset=["time"])
        .sort_values("time")
        .drop_duplicates(subset=["time"])
        .reset_index(drop=True)
    )
    return df


def load_dst() -> pd.DataFrame:
    df = load_table(DST_PARQUET, DST_CSV, LOCAL_DST_CSV)

    # Restore datetime if it was saved as index
    if "datetime_utc" not in df.columns:
        if df.index.name == "datetime_utc":
            df = df.reset_index()
        elif isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index().rename(columns={"index": "datetime_utc"})

    if "datetime_utc" not in df.columns and "index" in df.columns:
        df = df.rename(columns={"index": "datetime_utc"})

    time_col_candidates = ["datetime_utc", "time", "datetime", "timestamp"]
    dst_col_candidates = ["dst_nT", "DST", "Dst", "dst"]

    time_col = next((col for col in time_col_candidates if col in df.columns), None)
    dst_col = next((col for col in dst_col_candidates if col in df.columns), None)

    if time_col is None or dst_col is None:
        raise KeyError(
            "Could not identify DST time/value columns. "
            f"Found columns: {list(df.columns)}"
        )

    out = df[[time_col, dst_col]].copy()
    out.columns = ["time", "DST"]
    out["time"] = normalize_time_utc_ns(out["time"])
    out["DST"] = pd.to_numeric(out["DST"], errors="coerce")
    out = (
        out.dropna(subset=["time", "DST"])
        .sort_values("time")
        .drop_duplicates(subset=["time"])
        .reset_index(drop=True)
    )
    return out


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def merge_dst_context(essentials: pd.DataFrame, dst: pd.DataFrame) -> pd.DataFrame:
    """
    Backward asof merge:
    each minute record gets the latest available DST observation at or before that time.
    """
    left = essentials.sort_values("time").reset_index(drop=True).copy()
    right = dst.sort_values("time").reset_index(drop=True).copy()

    left["time"] = normalize_time_utc_ns(left["time"])
    right["time"] = normalize_time_utc_ns(right["time"])

    merged = pd.merge_asof(left, right, on="time", direction="backward")

    if FILL_DST_FORWARD and "DST" in merged.columns:
        merged["DST"] = merged["DST"].ffill()

    return merged


def add_time_fields(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["year"] = out["time"].dt.year
    out["month"] = out["time"].dt.month
    out["day"] = out["time"].dt.day
    out["hour_utc"] = out["time"].dt.hour
    out["source_month"] = out["time"].dt.strftime("%Y-%m")
    return out


def add_derivatives(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute derivatives using actual elapsed minutes.
    Units become input-units per minute.
    """
    out = df.copy()

    dt_min = out["time"].diff().dt.total_seconds() / 60.0
    dt_min = dt_min.replace(0, np.nan)

    out["dBz_dt"] = out["Bz"].diff() / dt_min
    out["dBy_dt"] = out["By"].diff() / dt_min
    out["abs_dBz_dt"] = out["dBz_dt"].abs()
    out["abs_dBy_dt"] = out["dBy_dt"].abs()

    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Southward IMF term
    out["Bs"] = np.maximum(0.0, -out["Bz"])

    # IMF clock angle
    out["clock_angle_rad"] = np.arctan2(out["By"], out["Bz"])
    out["clock_angle_deg"] = np.degrees(out["clock_angle_rad"])

    # Transverse IMF in Y-Z plane
    out["B_transverse"] = np.sqrt(out["By"] ** 2 + out["Bz"] ** 2)

    # Nonnegative sin(theta/2) magnitude
    out["sin_half_clock_abs"] = np.abs(np.sin(out["clock_angle_rad"] / 2.0))

    # Raw coupling / proxy terms
    speed_nonneg = out["Speed"].clip(lower=0.0)
    b_transverse_nonneg = out["B_transverse"].clip(lower=0.0)

    out["Pdyn_raw"] = out["Density"] * (out["Speed"] ** 2)
    out["Ey_raw"] = out["Speed"] * out["Bs"]

    out["Newell_raw"] = (
        (speed_nonneg ** (4.0 / 3.0))
        * (b_transverse_nonneg ** (2.0 / 3.0))
        * (out["sin_half_clock_abs"] ** (8.0 / 3.0))
    )

    out["Akasofu_raw"] = (
        speed_nonneg
        * (b_transverse_nonneg ** 2)
        * (out["sin_half_clock_abs"] ** 4.0)
    )

    out = add_derivatives(out)

    # Normalized terms
    out["Ey_norm"] = zscore(out["Ey_raw"])
    out["Pdyn_norm"] = zscore(out["Pdyn_raw"])
    out["Newell_norm"] = zscore(out["Newell_raw"])
    out["abs_dBz_dt_norm"] = zscore(out["abs_dBz_dt"])
    out["abs_dBy_dt_norm"] = zscore(out["abs_dBy_dt"])

    return out


def compute_score(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    score_inputs = ["Bz", "By", "Speed", "Density"]
    out["score_valid"] = out[score_inputs].notna().all(axis=1)

    out["I_raw"] = (
        W1 * out["Ey_norm"].fillna(0.0)
        + W2 * out["Pdyn_norm"].fillna(0.0)
        + W3 * out["Newell_norm"].fillna(0.0)
        + W4 * out["abs_dBz_dt_norm"].fillna(0.0)
        + W5 * out["abs_dBy_dt_norm"].fillna(0.0)
    )

    out["ImpactScore"] = 100.0 * sigmoid(out["I_raw"])
    out.loc[~out["score_valid"], ["I_raw", "ImpactScore"]] = np.nan

    return out


# ============================================================
# OUTPUT / PLOTTING
# ============================================================

def reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    preferred_order = [
        "time",
        "Bz",
        "By",
        "Bt",
        "Speed",
        "Density",
        "DST",
        "year",
        "month",
        "day",
        "hour_utc",
        "source_month",
        "Bs",
        "clock_angle_rad",
        "clock_angle_deg",
        "B_transverse",
        "sin_half_clock_abs",
        "Pdyn_raw",
        "Ey_raw",
        "Newell_raw",
        "Akasofu_raw",
        "dBz_dt",
        "dBy_dt",
        "abs_dBz_dt",
        "abs_dBy_dt",
        "Ey_norm",
        "Pdyn_norm",
        "Newell_norm",
        "abs_dBz_dt_norm",
        "abs_dBy_dt_norm",
        "score_valid",
        "I_raw",
        "ImpactScore",
    ]

    existing_cols = [col for col in preferred_order if col in df.columns]
    remaining_cols = [col for col in df.columns if col not in existing_cols]
    return df[existing_cols + remaining_cols]


def downsample_for_plot(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) <= PLOT_MAX_POINTS:
        return df
    step = ceil(len(df) / PLOT_MAX_POINTS)
    return df.iloc[::step].copy()


def build_plot_columns(df: pd.DataFrame) -> list[str]:
    preferred_plot_order = [
        "DST",
        "Bz",
        "By",
        "Bt",
        "Speed",
        "Density",
        "Bs",
        "clock_angle_deg",
        "clock_angle_rad",
        "B_transverse",
        "sin_half_clock_abs",
        "Pdyn_raw",
        "Ey_raw",
        "Newell_raw",
        "Akasofu_raw",
        "dBz_dt",
        "dBy_dt",
        "abs_dBz_dt",
        "abs_dBy_dt",
        "Ey_norm",
        "Pdyn_norm",
        "Newell_norm",
        "abs_dBz_dt_norm",
        "abs_dBy_dt_norm",
        "I_raw",
        "ImpactScore",
    ]

    exclude = {"year", "month", "day", "hour_utc", "source_month", "score_valid"}
    numeric_cols = [
        col
        for col in df.columns
        if col != "time"
        and col not in exclude
        and pd.api.types.is_numeric_dtype(df[col])
    ]

    ordered = [col for col in preferred_plot_order if col in numeric_cols]
    remaining = [col for col in numeric_cols if col not in ordered]
    return ordered + remaining


def save_plot(df: pd.DataFrame) -> None:
    plot_df = downsample_for_plot(df)
    plot_columns = build_plot_columns(plot_df)

    if not plot_columns:
        print("No numeric columns available to plot.")
        return

    fig = make_subplots(
        rows=len(plot_columns),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.01,
        subplot_titles=plot_columns,
    )

    for row_idx, col in enumerate(plot_columns, start=1):
        series = pd.to_numeric(plot_df[col], errors="coerce")
        valid = series.notna()

        if valid.sum() == 0:
            continue

        fig.add_trace(
            go.Scattergl(
                x=plot_df.loc[valid, "time"],
                y=series.loc[valid],
                mode="lines",
                name=col,
                line=dict(width=PLOT_LINE_WIDTH),
                showlegend=False,
            ),
            row=row_idx,
            col=1,
        )
        fig.update_yaxes(title_text=col, row=row_idx, col=1, showgrid=True)

    fig.update_xaxes(showgrid=True)
    fig.update_layout(
        template=PLOT_TEMPLATE,
        title=PLOT_TITLE,
        hovermode="x unified",
        height=max(500, 220 * len(plot_columns)),
        margin=dict(l=80, r=30, t=80, b=50),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_html(PLOT_OUT, include_plotlyjs="cdn")

    if len(plot_df) != len(df):
        print(
            f"Plot saved with downsampling: {len(plot_df):,} plotted points "
            f"from {len(df):,} total rows."
        )
    else:
        print(f"Plot saved with full resolution: {len(df):,} rows.")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading essentials...")
    essentials = load_essentials()

    print("Loading DST...")
    dst = load_dst()

    print("Merging DST onto minute series...")
    combined = merge_dst_context(essentials, dst)

    print("Adding time fields...")
    combined = add_time_fields(combined)

    print("Building derived features...")
    combined = build_features(combined)

    print("Computing impact score...")
    combined = compute_score(combined)

    print("Reordering columns...")
    combined = reorder_columns(combined)

    score_only = combined[["time", "ImpactScore"]].copy()

    print("Saving CSV outputs...")
    combined.to_csv(FULL_OUT, index=False)
    score_only.to_csv(SCORE_OUT, index=False)

    print("Saving stacked synchronized plot...")
    save_plot(combined)

    print("\nDone.")
    print(f"Full dataset saved to:  {FULL_OUT}")
    print(f"Score-only saved to:    {SCORE_OUT}")
    print(f"Plot saved to:          {PLOT_OUT}")
    print(f"Rows: {len(combined):,}")
    print(f"Start: {combined['time'].min()}")
    print(f"End:   {combined['time'].max()}")


if __name__ == "__main__":
    main()
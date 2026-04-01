#!/usr/bin/env python3
"""
Aggregate minutely impact scores to monthly totals and compare them with
monthly airline delay statistics.

Inputs:
    impact_output/combined_impact_dataset.csv
    delay_data/Airline_Delay_Cause.csv

Outputs:
    impact_delay_output/monthly_impact_vs_delays.html
    impact_delay_output/monthly_impact_vs_delays.csv
    impact_delay_output/monthly_impact_vs_delays_summary.txt
"""

from pathlib import Path
import numpy as np
import pandas as pd
from plotly.subplots import make_subplots
import plotly.graph_objects as go


# =========================
# PATHS
# =========================
REPO_ROOT = Path(__file__).resolve().parent

IMPACT_PATH = REPO_ROOT / "impact_output" / "combined_impact_dataset.csv"
AIRLINE_PATH = REPO_ROOT / "delay_data" / "Airline_Delay_Cause.csv"

OUTPUT_DIR = REPO_ROOT / "impact_delay_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HTML_OUT = OUTPUT_DIR / "monthly_impact_vs_delays.html"
CSV_OUT = OUTPUT_DIR / "monthly_impact_vs_delays.csv"
TXT_OUT = OUTPUT_DIR / "monthly_impact_vs_delays_summary.txt"

PLOT_TITLE = "Monthly Impact Score vs Airline Delays"


# =========================
# LOADERS
# =========================
def load_impact_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Impact dataset not found: {path}")

    df = pd.read_csv(path)

    # Try a few likely timestamp column names
    possible_time_cols = ["time", "datetime", "timestamp", "DateTime", "Time"]
    time_col = next((c for c in possible_time_cols if c in df.columns), None)
    if time_col is None:
        raise ValueError(
            f"Impact dataset must contain one of these time columns: {possible_time_cols}. "
            f"Found columns: {list(df.columns)}"
        )

    if "ImpactScore" not in df.columns:
        raise ValueError(
            f"Impact dataset missing required column 'ImpactScore'. "
            f"Found columns: {list(df.columns)}"
        )

    df[time_col] = pd.to_datetime(df[time_col], errors="coerce", utc=True)
    df["ImpactScore"] = pd.to_numeric(df["ImpactScore"], errors="coerce")

    df = df.dropna(subset=[time_col]).copy()
    df = df.rename(columns={time_col: "time"})

    return df


def load_airline_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Airline delay dataset not found: {path}")

    df = pd.read_csv(path)

    required_cols = {"year", "month", "arr_del15", "nas_ct"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"Airline dataset missing required columns: {sorted(missing)}. "
            f"Found columns: {list(df.columns)}"
        )

    for col in ["year", "month", "arr_del15", "nas_ct"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["year", "month"]).copy()
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)

    return df


# =========================
# AGGREGATION
# =========================
def aggregate_impact_monthly(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["month_start"] = out["time"].dt.to_period("M").dt.to_timestamp()

    monthly = (
        out.groupby("month_start", as_index=False)
        .agg(
            monthly_total_impact_score=("ImpactScore", "sum"),
            impact_minutes_used=("ImpactScore", lambda s: s.notna().sum()),
        )
        .sort_values("month_start")
    )

    return monthly


def aggregate_airline_monthly(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["month_start"] = pd.to_datetime(
        dict(year=out["year"], month=out["month"], day=1),
        errors="coerce"
    )

    monthly = (
        out.groupby("month_start", as_index=False)
        .agg(
            monthly_total_delays=("arr_del15", "sum"),
            monthly_nas_delays=("nas_ct", "sum"),
        )
        .sort_values("month_start")
    )

    monthly["monthly_nas_pct_of_total_delays"] = np.where(
        monthly["monthly_total_delays"] > 0,
        100.0 * monthly["monthly_nas_delays"] / monthly["monthly_total_delays"],
        np.nan,
    )

    return monthly


def merge_monthly(impact_monthly: pd.DataFrame, airline_monthly: pd.DataFrame) -> pd.DataFrame:
    merged = pd.merge(
        impact_monthly,
        airline_monthly,
        on="month_start",
        how="inner"
    ).sort_values("month_start")

    return merged


# =========================
# STATS
# =========================
def safe_corr(x: pd.Series, y: pd.Series) -> float:
    pair = pd.concat([x, y], axis=1).dropna()
    if len(pair) < 2:
        return np.nan
    return pair.iloc[:, 0].corr(pair.iloc[:, 1])


def compute_correlations(df: pd.DataFrame) -> dict:
    return {
        "corr_impact_vs_nas_delays": safe_corr(
            df["monthly_total_impact_score"],
            df["monthly_nas_delays"]
        ),
        "corr_impact_vs_total_delays": safe_corr(
            df["monthly_total_impact_score"],
            df["monthly_total_delays"]
        ),
    }


# =========================
# PLOTTING
# =========================
def make_plot(df: pd.DataFrame, correlations: dict, html_out: Path) -> None:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "Monthly Total Impact Score",
            "Monthly Total Delays and Monthly NAS Delays",
            "NAS Delays as % of Total Delays",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=df["month_start"],
            y=df["monthly_total_impact_score"],
            mode="lines+markers",
            name="Impact Score",
        ),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=df["month_start"],
            y=df["monthly_total_delays"],
            mode="lines+markers",
            name="Total Delays (arr_del15)",
        ),
        row=2, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=df["month_start"],
            y=df["monthly_nas_delays"],
            mode="lines+markers",
            name="NAS Delays (nas_ct)",
        ),
        row=2, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=df["month_start"],
            y=df["monthly_nas_pct_of_total_delays"],
            mode="lines+markers",
            name="NAS % of Total Delays",
        ),
        row=3, col=1
    )

    corr_nas = correlations["corr_impact_vs_nas_delays"]
    corr_total = correlations["corr_impact_vs_total_delays"]

    corr_text = (
        f"Impact vs NAS delays corr: "
        f"{corr_nas:.4f}" if pd.notna(corr_nas) else "Impact vs NAS delays corr: NaN"
    )
    corr_text += "<br>"
    corr_text += (
        f"Impact vs total delays corr: "
        f"{corr_total:.4f}" if pd.notna(corr_total) else "Impact vs total delays corr: NaN"
    )

    fig.update_layout(
        template="plotly_dark",
        title=PLOT_TITLE,
        height=1100,
        hovermode="x unified",
        margin=dict(l=60, r=40, t=100, b=60),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),
        annotations=[
            dict(
                text=corr_text,
                xref="paper",
                yref="paper",
                x=1.0,
                y=1.12,
                showarrow=False,
                align="right",
                font=dict(size=12),
            )
        ],
    )

    fig.update_yaxes(title_text="Impact Score Sum", row=1, col=1)
    fig.update_yaxes(title_text="Delay Count", row=2, col=1)
    fig.update_yaxes(title_text="Percent (%)", row=3, col=1)
    fig.update_xaxes(title_text="Month", row=3, col=1)

    fig.write_html(str(html_out), include_plotlyjs="cdn")


# =========================
# OUTPUT
# =========================
def write_summary(df: pd.DataFrame, correlations: dict, txt_out: Path) -> None:
    start_month = df["month_start"].min()
    end_month = df["month_start"].max()

    lines = [
        "Monthly Impact vs Airline Delays Summary",
        "=" * 45,
        "",
        f"Impact input:  {IMPACT_PATH}",
        f"Airline input: {AIRLINE_PATH}",
        f"Output dir:    {OUTPUT_DIR}",
        "",
        f"Months included: {len(df)}",
        f"Start month: {start_month}",
        f"End month:   {end_month}",
        "",
        f"Correlation (Impact Score vs NAS Delays):   {correlations['corr_impact_vs_nas_delays']}",
        f"Correlation (Impact Score vs Total Delays): {correlations['corr_impact_vs_total_delays']}",
        "",
        "Columns in merged CSV:",
        " - month_start",
        " - monthly_total_impact_score",
        " - impact_minutes_used",
        " - monthly_total_delays",
        " - monthly_nas_delays",
        " - monthly_nas_pct_of_total_delays",
    ]

    txt_out.write_text("\n".join(lines), encoding="utf-8")


# =========================
# MAIN
# =========================
def main() -> None:
    print("Loading impact dataset...")
    impact_df = load_impact_data(IMPACT_PATH)

    print("Loading airline delay dataset...")
    airline_df = load_airline_data(AIRLINE_PATH)

    print("Aggregating impact score by month...")
    impact_monthly = aggregate_impact_monthly(impact_df)

    print("Aggregating airline delays by month...")
    airline_monthly = aggregate_airline_monthly(airline_df)

    print("Merging monthly datasets...")
    merged = merge_monthly(impact_monthly, airline_monthly)

    if merged.empty:
        raise ValueError(
            "Merged dataset is empty. The two files do not share overlapping months."
        )

    correlations = compute_correlations(merged)

    print("Saving merged monthly CSV...")
    merged.to_csv(CSV_OUT, index=False)

    print("Saving summary...")
    write_summary(merged, correlations, TXT_OUT)

    print("Building plotly HTML...")
    make_plot(merged, correlations, HTML_OUT)

    print("\nDone.")
    print(f"HTML plot: {HTML_OUT}")
    print(f"CSV data:  {CSV_OUT}")
    print(f"Summary:   {TXT_OUT}")
    print("\nCorrelations:")
    print(f" - Impact vs NAS delays:   {correlations['corr_impact_vs_nas_delays']}")
    print(f" - Impact vs total delays: {correlations['corr_impact_vs_total_delays']}")


if __name__ == "__main__":
    main()
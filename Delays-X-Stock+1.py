#!/usr/bin/env python3
"""
Delta stock vs airline delays analysis

What this script does:
1. Reads delay_data/Airline_Delay_Cause.csv
2. Filters for Delta Air Lines (carrier == "DL")
3. Aggregates monthly total delays and monthly NAS_ct delays
4. Downloads DAL stock data for the same monthly span
5. Builds TWO analysis sets:
   A) Contemporaneous: delay month t vs stock month t
   B) T+1:            delay month t vs stock month t+1
6. For each analysis set, saves:
   - merged CSV
   - nonlinear metrics JSON
   - readable TXT summary
   - stacked Plotly HTML chart

Dependencies:
    pip install pandas numpy plotly yfinance scikit-learn
"""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
from sklearn.feature_selection import mutual_info_regression


# =========================
# USER SETTINGS
# =========================
REPO_ROOT = Path(__file__).resolve().parent
DELAY_CSV = REPO_ROOT / "delay_data" / "Airline_Delay_Cause.csv"

OUTPUT_DIR_BASE = REPO_ROOT / "delta_stock_delay_output"
OUTPUT_DIR_TPLUS1 = REPO_ROOT / "delta_stock_delay_output_t_plus_1"

CARRIER_CODE = "DL"
STOCK_TICKER = "DAL"

# "Total delays" is interpreted here as count of delayed arrivals (15+ min)
TOTAL_DELAYS_COLUMN = "arr_del15"
NAS_DELAYS_COLUMN = "nas_ct"


# =========================
# HELPERS
# =========================
def validate_input_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Delay CSV not found: {path}")


def load_delay_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {
        "year",
        "month",
        "carrier",
        TOTAL_DELAYS_COLUMN,
        NAS_DELAYS_COLUMN,
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in CSV: {sorted(missing)}")

    return df


def build_monthly_delta_delay_series(df: pd.DataFrame) -> pd.DataFrame:
    dl = df[df["carrier"] == CARRIER_CODE].copy()
    if dl.empty:
        raise ValueError(f"No rows found for carrier '{CARRIER_CODE}'.")

    dl["date"] = pd.to_datetime(
        dict(year=dl["year"].astype(int), month=dl["month"].astype(int), day=1)
    )

    monthly = (
        dl.groupby("date", as_index=False)[[TOTAL_DELAYS_COLUMN, NAS_DELAYS_COLUMN]]
        .sum()
        .sort_values("date")
        .reset_index(drop=True)
    )

    monthly = monthly.rename(
        columns={
            TOTAL_DELAYS_COLUMN: "total_delays",
            NAS_DELAYS_COLUMN: "nas_ct_delays",
        }
    )

    return monthly


def download_monthly_stock_data(
    ticker: str, start_month: pd.Timestamp, end_month: pd.Timestamp
) -> pd.DataFrame:
    start = pd.Timestamp(start_month.year, start_month.month, 1)

    # pull a little extra so T+1 has the following month available
    end = (
        pd.Timestamp(end_month.year, end_month.month, 1)
        + pd.offsets.MonthBegin(2)
        + pd.Timedelta(days=7)
    )

    stock = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
    )

    if stock.empty:
        raise ValueError(f"No stock data downloaded for ticker '{ticker}'.")

    if isinstance(stock.columns, pd.MultiIndex):
        stock.columns = [c[0] for c in stock.columns]

    if "Close" not in stock.columns:
        raise ValueError("Downloaded stock data does not contain a 'Close' column.")

    stock = stock[["Close"]].copy()
    stock.index = pd.to_datetime(stock.index)

    monthly_stock = stock.resample("ME").last().reset_index()
    monthly_stock = monthly_stock.rename(
        columns={"Date": "month_end", "Close": "stock_close"}
    )

    if "month_end" not in monthly_stock.columns:
        monthly_stock = monthly_stock.rename(
            columns={monthly_stock.columns[0]: "month_end"}
        )

    monthly_stock["date"] = (
        monthly_stock["month_end"].dt.to_period("M").dt.to_timestamp()
    )

    monthly_stock = (
        monthly_stock[["date", "stock_close"]]
        .dropna()
        .sort_values("date")
        .reset_index(drop=True)
    )

    return monthly_stock


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """
    Distance correlation in [0, 1].
    0 indicates no detected dependence.
    >0 indicates dependence, including nonlinear dependence.
    """
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=float).reshape(-1, 1)

    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if len(x) < 3:
        return float("nan")

    a = np.abs(x - x.T)
    b = np.abs(y - y.T)

    A = a - a.mean(axis=0)[None, :] - a.mean(axis=1)[:, None] + a.mean()
    B = b - b.mean(axis=0)[None, :] - b.mean(axis=1)[:, None] + b.mean()

    dcov2 = np.mean(A * B)
    dvarx = np.mean(A * A)
    dvary = np.mean(B * B)

    if dvarx <= 0 or dvary <= 0:
        return 0.0

    return float(np.sqrt(max(dcov2, 0)) / np.sqrt(np.sqrt(dvarx * dvary)))


def compute_nonlinear_metrics(df: pd.DataFrame, x_col: str, y_col: str) -> dict:
    clean = df[[x_col, y_col]].dropna().copy()
    if len(clean) < 5:
        return {
            "n_obs": int(len(clean)),
            "distance_correlation": None,
            "mutual_information": None,
        }

    x = clean[[x_col]].to_numpy()
    y = clean[y_col].to_numpy(dtype=float)

    dcor = distance_correlation(clean[x_col].to_numpy(), clean[y_col].to_numpy())
    mi = mutual_info_regression(x, y, random_state=42)
    mi_value = float(mi[0]) if len(mi) else float("nan")

    return {
        "n_obs": int(len(clean)),
        "distance_correlation": float(dcor),
        "mutual_information": mi_value,
    }


def build_plot(
    df: pd.DataFrame,
    stock_col: str,
    output_html: Path,
    title: str,
    stock_subplot_title: str,
) -> None:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=(
            stock_subplot_title,
            "Total Delays (arr_del15)",
            "NAS_ct Delays",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df[stock_col],
            mode="lines+markers",
            name=stock_subplot_title,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["total_delays"],
            mode="lines+markers",
            name="Total Delays",
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["nas_ct_delays"],
            mode="lines+markers",
            name="NAS_ct Delays",
        ),
        row=3,
        col=1,
    )

    fig.update_layout(
        title=title,
        height=1000,
        hovermode="x unified",
        showlegend=False,
    )

    fig.update_xaxes(title_text="Month", row=3, col=1)
    fig.update_yaxes(title_text="Stock Price", row=1, col=1)
    fig.update_yaxes(title_text="Delay Count", row=2, col=1)
    fig.update_yaxes(title_text="NAS_ct", row=3, col=1)

    fig.write_html(str(output_html), include_plotlyjs="cdn")


def build_base_dataset(monthly_delays: pd.DataFrame, monthly_stock: pd.DataFrame) -> pd.DataFrame:
    merged = (
        pd.merge(monthly_delays, monthly_stock, on="date", how="inner")
        .sort_values("date")
        .reset_index(drop=True)
    )

    if merged.empty:
        raise ValueError("Merged dataset is empty after aligning stock and delay data.")

    return merged[["date", "stock_close", "total_delays", "nas_ct_delays"]]


def build_tplus1_dataset(monthly_delays: pd.DataFrame, monthly_stock: pd.DataFrame) -> pd.DataFrame:
    stock_t1 = monthly_stock.copy().sort_values("date").reset_index(drop=True)

    # Align each delay month t with stock close from month t+1
    stock_t1["stock_close_t_plus_1"] = stock_t1["stock_close"].shift(-1)
    stock_t1 = stock_t1[["date", "stock_close_t_plus_1"]]

    merged = (
        pd.merge(monthly_delays, stock_t1, on="date", how="inner")
        .sort_values("date")
        .reset_index(drop=True)
    )

    merged = merged.dropna(subset=["stock_close_t_plus_1"]).reset_index(drop=True)

    if merged.empty:
        raise ValueError("T+1 merged dataset is empty after shifting stock by one month.")

    return merged[["date", "stock_close_t_plus_1", "total_delays", "nas_ct_delays"]]


def save_analysis_outputs(
    df: pd.DataFrame,
    stock_col: str,
    output_dir: Path,
    analysis_title: str,
    stock_definition: str,
    stock_subplot_title: str,
    csv_name: str,
    json_name: str,
    txt_name: str,
    html_name: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_total = compute_nonlinear_metrics(df, stock_col, "total_delays")
    metrics_nas = compute_nonlinear_metrics(df, stock_col, "nas_ct_delays")

    metrics = {
        "ticker": STOCK_TICKER,
        "carrier": CARRIER_CODE,
        "analysis_title": analysis_title,
        "date_range": {
            "start": str(df["date"].min().date()),
            "end": str(df["date"].max().date()),
            "months_used": int(len(df)),
        },
        "definitions": {
            stock_col: stock_definition,
            "total_delays": "Monthly sum of arr_del15 for Delta",
            "nas_ct_delays": "Monthly sum of nas_ct for Delta",
            "distance_correlation": "0 to 1; detects general dependence including nonlinear dependence",
            "mutual_information": "Nonnegative; larger values imply stronger dependence",
        },
        "results": {
            f"{stock_col}_vs_total_delays": metrics_total,
            f"{stock_col}_vs_nas_ct_delays": metrics_nas,
        },
    }

    merged_csv = output_dir / csv_name
    df.to_csv(merged_csv, index=False)

    metrics_json = output_dir / json_name
    with open(metrics_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    summary_txt = output_dir / txt_name
    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write(f"{analysis_title}\n")
        f.write("=" * len(analysis_title) + "\n\n")
        f.write(f"Carrier: {CARRIER_CODE}\n")
        f.write(f"Ticker: {STOCK_TICKER}\n")
        f.write(f"Months used: {len(df)}\n")
        f.write(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}\n\n")

        f.write("Definitions\n")
        f.write(f"- {stock_col} = {stock_definition}\n")
        f.write("- total_delays = monthly sum of arr_del15\n")
        f.write("- nas_ct_delays = monthly sum of nas_ct\n\n")

        f.write("Nonlinear correlation results\n")
        f.write(f"1) {stock_col} vs Total Delays\n")
        f.write(f"   Distance correlation: {metrics_total['distance_correlation']}\n")
        f.write(f"   Mutual information:   {metrics_total['mutual_information']}\n")
        f.write(f"   Observations:         {metrics_total['n_obs']}\n\n")

        f.write(f"2) {stock_col} vs NAS_ct Delays\n")
        f.write(f"   Distance correlation: {metrics_nas['distance_correlation']}\n")
        f.write(f"   Mutual information:   {metrics_nas['mutual_information']}\n")
        f.write(f"   Observations:         {metrics_nas['n_obs']}\n")

    plot_html = output_dir / html_name
    build_plot(
        df=df,
        stock_col=stock_col,
        output_html=plot_html,
        title=analysis_title,
        stock_subplot_title=stock_subplot_title,
    )

    print(f"\n{analysis_title}")
    print(f"Saved merged monthly data to: {merged_csv}")
    print(f"Saved nonlinear metrics to:   {metrics_json}")
    print(f"Saved text summary to:        {summary_txt}")
    print(f"Saved interactive plot to:    {plot_html}")


def main() -> None:
    validate_input_file(DELAY_CSV)

    raw_df = load_delay_data(DELAY_CSV)
    monthly_delays = build_monthly_delta_delay_series(raw_df)

    start_month = monthly_delays["date"].min()
    end_month = monthly_delays["date"].max()

    monthly_stock = download_monthly_stock_data(
        ticker=STOCK_TICKER,
        start_month=start_month,
        end_month=end_month,
    )

    # -------------------------
    # Base analysis: month t
    # -------------------------
    base_df = build_base_dataset(monthly_delays, monthly_stock)

    save_analysis_outputs(
        df=base_df,
        stock_col="stock_close",
        output_dir=OUTPUT_DIR_BASE,
        analysis_title="Delta Stock vs Monthly Delays Analysis",
        stock_definition="Month-end adjusted DAL close from Yahoo Finance for the same month t",
        stock_subplot_title="Delta Air Lines Stock Price (DAL, same month t)",
        csv_name="delta_stock_vs_delays_monthly.csv",
        json_name="nonlinear_correlation_results.json",
        txt_name="summary.txt",
        html_name="delta_stock_vs_delays_plot.html",
    )

    # -------------------------
    # T+1 analysis: month t+1
    # -------------------------
    tplus1_df = build_tplus1_dataset(monthly_delays, monthly_stock)

    save_analysis_outputs(
        df=tplus1_df,
        stock_col="stock_close_t_plus_1",
        output_dir=OUTPUT_DIR_TPLUS1,
        analysis_title="Delta Stock (T+1) vs Monthly Delays Analysis",
        stock_definition="Month-end adjusted DAL close from Yahoo Finance for the following month t+1, aligned to delay month t",
        stock_subplot_title="Delta Air Lines Stock Price (DAL, month t+1 aligned to delay month t)",
        csv_name="delta_stock_vs_delays_monthly_t_plus_1.csv",
        json_name="nonlinear_correlation_results_t_plus_1.json",
        txt_name="summary_t_plus_1.txt",
        html_name="delta_stock_vs_delays_plot_t_plus_1.html",
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
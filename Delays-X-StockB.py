#!/usr/bin/env python3
"""
Delta stock vs airline delays analysis

What this script does:
1. Reads delay_data/Airline_Delay_Cause.csv
2. Filters for Delta Air Lines (carrier == "DL")
3. Aggregates monthly total delays and monthly NAS_ct delays
4. Downloads DAL stock data for the same monthly span
5. Builds baseline stacked Plotly charts:
   - Delta stock price
   - Total delays
   - NAS_ct delays
6. Computes nonlinear dependence between:
   - stock price and total delays
   - stock price and NAS_ct delays
7. Builds an RDAL residual return series by removing:
   - market movement (SPY)
   - oil exposure (USO)
   - energy sector exposure (XLE)
8. Saves outputs to separate folders:
   - baseline stock-vs-delays folder
   - RDAL residual-vs-delays folder

Dependencies:
    pip install pandas numpy plotly yfinance scikit-learn statsmodels
"""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
import statsmodels.api as sm
from sklearn.feature_selection import mutual_info_regression


# =========================
# USER SETTINGS
# =========================
REPO_ROOT = Path(__file__).resolve().parent
DELAY_CSV = REPO_ROOT / "delay_data" / "Airline_Delay_Cause.csv"

BASE_OUTPUT_DIR = REPO_ROOT / "delta_stock_delay_output"
RDAL_OUTPUT_DIR = REPO_ROOT / "delta_rdal_delay_output"

CARRIER_CODE = "DL"
STOCK_TICKER = "DAL"
MARKET_TICKER = "SPY"
OIL_TICKER = "USO"
SECTOR_TICKER = "XLE"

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
    ticker: str,
    start_month: pd.Timestamp,
    end_month: pd.Timestamp,
    value_name: str,
) -> pd.DataFrame:
    start = pd.Timestamp(start_month.year, start_month.month, 1)
    end = (
        pd.Timestamp(end_month.year, end_month.month, 1)
        + pd.offsets.MonthBegin(1)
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
        raise ValueError(f"Downloaded stock data for '{ticker}' does not contain 'Close'.")

    stock = stock[["Close"]].copy()
    stock.index = pd.to_datetime(stock.index)

    monthly_stock = stock.resample("ME").last().reset_index()
    monthly_stock = monthly_stock.rename(columns={"Date": "month_end", "Close": value_name})

    if "month_end" not in monthly_stock.columns:
        monthly_stock = monthly_stock.rename(columns={monthly_stock.columns[0]: "month_end"})

    monthly_stock["date"] = monthly_stock["month_end"].dt.to_period("M").dt.to_timestamp()

    monthly_stock = (
        monthly_stock[["date", value_name]]
        .dropna()
        .sort_values("date")
        .reset_index(drop=True)
    )

    return monthly_stock


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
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


def build_stock_plot(df: pd.DataFrame, output_html: Path) -> None:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=(
            "Delta Air Lines Stock Price (DAL)",
            "Total Delays (arr_del15)",
            "NAS_ct Delays",
        ),
    )

    fig.add_trace(
        go.Scatter(x=df["date"], y=df["stock_close"], mode="lines+markers", name="DAL Close"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["date"], y=df["total_delays"], mode="lines+markers", name="Total Delays"),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["date"], y=df["nas_ct_delays"], mode="lines+markers", name="NAS_ct Delays"),
        row=3, col=1,
    )

    fig.update_layout(
        title="Delta Stock vs Monthly Delay Metrics",
        height=1000,
        hovermode="x unified",
        showlegend=False,
    )

    fig.update_xaxes(title_text="Month", row=3, col=1)
    fig.update_yaxes(title_text="Stock Price", row=1, col=1)
    fig.update_yaxes(title_text="Delay Count", row=2, col=1)
    fig.update_yaxes(title_text="NAS_ct", row=3, col=1)

    fig.write_html(str(output_html), include_plotlyjs="cdn")


def build_rdal_plot(df: pd.DataFrame, output_html: Path) -> None:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=(
            "RDAL Residual Return (DAL neutralized vs SPY, USO, XLE)",
            "Total Delays (arr_del15)",
            "NAS_ct Delays",
        ),
    )

    fig.add_trace(
        go.Scatter(x=df["date"], y=df["rdal"], mode="lines+markers", name="RDAL"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["date"], y=df["total_delays"], mode="lines+markers", name="Total Delays"),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["date"], y=df["nas_ct_delays"], mode="lines+markers", name="NAS_ct Delays"),
        row=3, col=1,
    )

    fig.update_layout(
        title="RDAL Residual Return vs Monthly Delay Metrics",
        height=1000,
        hovermode="x unified",
        showlegend=False,
    )

    fig.update_xaxes(title_text="Month", row=3, col=1)
    fig.update_yaxes(title_text="RDAL Residual Return", row=1, col=1)
    fig.update_yaxes(title_text="Delay Count", row=2, col=1)
    fig.update_yaxes(title_text="NAS_ct", row=3, col=1)

    fig.write_html(str(output_html), include_plotlyjs="cdn")


def build_monthly_factor_frame(
    start_month: pd.Timestamp,
    end_month: pd.Timestamp,
) -> pd.DataFrame:
    dal = download_monthly_stock_data(STOCK_TICKER, start_month, end_month, "dal_close")
    spy = download_monthly_stock_data(MARKET_TICKER, start_month, end_month, "spy_close")
    uso = download_monthly_stock_data(OIL_TICKER, start_month, end_month, "uso_close")
    xle = download_monthly_stock_data(SECTOR_TICKER, start_month, end_month, "xle_close")

    merged = dal.merge(spy, on="date", how="inner")
    merged = merged.merge(uso, on="date", how="inner")
    merged = merged.merge(xle, on="date", how="inner")
    merged = merged.sort_values("date").reset_index(drop=True)

    for col in ["dal_close", "spy_close", "uso_close", "xle_close"]:
        merged[col.replace("_close", "_ret")] = np.log(merged[col] / merged[col].shift(1))

    return merged


def build_rdal_series(factor_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    reg_df = factor_df[
        ["date", "dal_ret", "spy_ret", "uso_ret", "xle_ret"]
    ].dropna().copy()

    if len(reg_df) < 10:
        raise ValueError("Not enough monthly observations to estimate RDAL regression safely.")

    X = sm.add_constant(reg_df[["spy_ret", "uso_ret", "xle_ret"]])
    y = reg_df["dal_ret"]

    model = sm.OLS(y, X).fit()
    reg_df["expected_dal_ret"] = model.predict(X)
    reg_df["rdal"] = reg_df["dal_ret"] - reg_df["expected_dal_ret"]

    regression_info = {
        "n_obs": int(len(reg_df)),
        "r_squared": float(model.rsquared),
        "coefficients": {
            "const": float(model.params.get("const", np.nan)),
            "spy_ret": float(model.params.get("spy_ret", np.nan)),
            "uso_ret": float(model.params.get("uso_ret", np.nan)),
            "xle_ret": float(model.params.get("xle_ret", np.nan)),
        },
    }

    return reg_df[["date", "dal_ret", "expected_dal_ret", "rdal"]].copy(), regression_info


def save_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RDAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    validate_input_file(DELAY_CSV)
    raw_df = load_delay_data(DELAY_CSV)
    monthly_delays = build_monthly_delta_delay_series(raw_df)

    start_month = monthly_delays["date"].min()
    end_month = monthly_delays["date"].max()

    # =========================
    # BASELINE STOCK ANALYSIS
    # =========================
    monthly_stock = download_monthly_stock_data(
        ticker=STOCK_TICKER,
        start_month=start_month,
        end_month=end_month,
        value_name="stock_close",
    )

    baseline = (
        pd.merge(monthly_delays, monthly_stock, on="date", how="inner")
        .sort_values("date")
        .reset_index(drop=True)
    )

    if baseline.empty:
        raise ValueError("Baseline merged dataset is empty after aligning stock and delay data.")

    baseline = baseline[["date", "stock_close", "total_delays", "nas_ct_delays"]]

    metrics_total = compute_nonlinear_metrics(baseline, "stock_close", "total_delays")
    metrics_nas = compute_nonlinear_metrics(baseline, "stock_close", "nas_ct_delays")

    baseline_metrics = {
        "ticker": STOCK_TICKER,
        "carrier": CARRIER_CODE,
        "date_range": {
            "start": str(baseline["date"].min().date()),
            "end": str(baseline["date"].max().date()),
            "months_used": int(len(baseline)),
        },
        "definitions": {
            "stock_close": "Monthly DAL adjusted closing price, taken as month-end close from Yahoo Finance",
            "total_delays": "Monthly sum of arr_del15 for Delta",
            "nas_ct_delays": "Monthly sum of nas_ct for Delta",
            "distance_correlation": "0 to 1; detects general dependence including nonlinear dependence",
            "mutual_information": "Nonnegative; larger values imply stronger dependence",
        },
        "results": {
            "stock_vs_total_delays": metrics_total,
            "stock_vs_nas_ct_delays": metrics_nas,
        },
    }

    baseline_csv = BASE_OUTPUT_DIR / "delta_stock_vs_delays_monthly.csv"
    baseline_json = BASE_OUTPUT_DIR / "nonlinear_correlation_results.json"
    baseline_txt = BASE_OUTPUT_DIR / "summary.txt"
    baseline_plot = BASE_OUTPUT_DIR / "delta_stock_vs_delays_plot.html"

    baseline.to_csv(baseline_csv, index=False)
    save_json(baseline_json, baseline_metrics)
    build_stock_plot(baseline, baseline_plot)

    with open(baseline_txt, "w", encoding="utf-8") as f:
        f.write("Delta Stock vs Monthly Delays Analysis\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Carrier: {CARRIER_CODE}\n")
        f.write(f"Ticker: {STOCK_TICKER}\n")
        f.write(f"Months used: {len(baseline)}\n")
        f.write(f"Date range: {baseline['date'].min().date()} to {baseline['date'].max().date()}\n\n")

        f.write("Definitions\n")
        f.write("- total_delays = monthly sum of arr_del15\n")
        f.write("- nas_ct_delays = monthly sum of nas_ct\n")
        f.write("- stock_close = month-end adjusted close from Yahoo Finance\n\n")

        f.write("Nonlinear correlation results\n")
        f.write("1) Stock vs Total Delays\n")
        f.write(f"   Distance correlation: {metrics_total['distance_correlation']}\n")
        f.write(f"   Mutual information:   {metrics_total['mutual_information']}\n")
        f.write(f"   Observations:         {metrics_total['n_obs']}\n\n")

        f.write("2) Stock vs NAS_ct Delays\n")
        f.write(f"   Distance correlation: {metrics_nas['distance_correlation']}\n")
        f.write(f"   Mutual information:   {metrics_nas['mutual_information']}\n")
        f.write(f"   Observations:         {metrics_nas['n_obs']}\n")

    # =========================
    # RDAL RESIDUAL ANALYSIS
    # =========================
    factor_df = build_monthly_factor_frame(start_month, end_month)
    rdal_df, regression_info = build_rdal_series(factor_df)

    rdal_merged = (
        monthly_delays.merge(rdal_df, on="date", how="inner")
        .sort_values("date")
        .reset_index(drop=True)
    )

    if rdal_merged.empty:
        raise ValueError("RDAL merged dataset is empty after aligning delays and residual returns.")

    rdal_metrics_total = compute_nonlinear_metrics(rdal_merged, "rdal", "total_delays")
    rdal_metrics_nas = compute_nonlinear_metrics(rdal_merged, "rdal", "nas_ct_delays")

    rdal_metrics = {
        "ticker": STOCK_TICKER,
        "carrier": CARRIER_CODE,
        "rdal_definition": "RDAL = DAL monthly log return residual after regressing DAL returns on SPY, USO, and XLE monthly log returns",
        "factor_tickers": {
            "market": MARKET_TICKER,
            "oil": OIL_TICKER,
            "sector": SECTOR_TICKER,
        },
        "date_range": {
            "start": str(rdal_merged["date"].min().date()),
            "end": str(rdal_merged["date"].max().date()),
            "months_used": int(len(rdal_merged)),
        },
        "regression": regression_info,
        "definitions": {
            "rdal": "Residual DAL monthly log return after removing SPY, USO, and XLE explained components",
            "total_delays": "Monthly sum of arr_del15 for Delta",
            "nas_ct_delays": "Monthly sum of nas_ct for Delta",
            "distance_correlation": "0 to 1; detects general dependence including nonlinear dependence",
            "mutual_information": "Nonnegative; larger values imply stronger dependence",
        },
        "results": {
            "rdal_vs_total_delays": rdal_metrics_total,
            "rdal_vs_nas_ct_delays": rdal_metrics_nas,
        },
    }

    rdal_csv = RDAL_OUTPUT_DIR / "delta_rdal_vs_delays_monthly.csv"
    rdal_json = RDAL_OUTPUT_DIR / "rdal_nonlinear_correlation_results.json"
    rdal_txt = RDAL_OUTPUT_DIR / "rdal_summary.txt"
    rdal_plot = RDAL_OUTPUT_DIR / "delta_rdal_vs_delays_plot.html"

    rdal_merged.to_csv(rdal_csv, index=False)
    save_json(rdal_json, rdal_metrics)
    build_rdal_plot(rdal_merged, rdal_plot)

    with open(rdal_txt, "w", encoding="utf-8") as f:
        f.write("Delta RDAL Residual vs Monthly Delays Analysis\n")
        f.write("=" * 48 + "\n\n")
        f.write(f"Carrier: {CARRIER_CODE}\n")
        f.write(f"Ticker: {STOCK_TICKER}\n")
        f.write(f"Factor model: DAL ~ {MARKET_TICKER} + {OIL_TICKER} + {SECTOR_TICKER}\n")
        f.write(f"Months used: {len(rdal_merged)}\n")
        f.write(f"Date range: {rdal_merged['date'].min().date()} to {rdal_merged['date'].max().date()}\n\n")

        f.write("Definitions\n")
        f.write("- dal_ret = monthly DAL log return\n")
        f.write("- rdal = dal_ret residual after removing SPY, USO, and XLE explained components\n")
        f.write("- total_delays = monthly sum of arr_del15\n")
        f.write("- nas_ct_delays = monthly sum of nas_ct\n\n")

        f.write("Regression summary\n")
        f.write(f"   Observations: {regression_info['n_obs']}\n")
        f.write(f"   R-squared:    {regression_info['r_squared']}\n")
        f.write(f"   Const:        {regression_info['coefficients']['const']}\n")
        f.write(f"   Beta SPY:     {regression_info['coefficients']['spy_ret']}\n")
        f.write(f"   Beta USO:     {regression_info['coefficients']['uso_ret']}\n")
        f.write(f"   Beta XLE:     {regression_info['coefficients']['xle_ret']}\n\n")

        f.write("Nonlinear correlation results\n")
        f.write("1) RDAL vs Total Delays\n")
        f.write(f"   Distance correlation: {rdal_metrics_total['distance_correlation']}\n")
        f.write(f"   Mutual information:   {rdal_metrics_total['mutual_information']}\n")
        f.write(f"   Observations:         {rdal_metrics_total['n_obs']}\n\n")

        f.write("2) RDAL vs NAS_ct Delays\n")
        f.write(f"   Distance correlation: {rdal_metrics_nas['distance_correlation']}\n")
        f.write(f"   Mutual information:   {rdal_metrics_nas['mutual_information']}\n")
        f.write(f"   Observations:         {rdal_metrics_nas['n_obs']}\n")

    print("Done.")
    print()
    print("BASELINE OUTPUTS")
    print(f"Saved merged monthly data to: {baseline_csv}")
    print(f"Saved nonlinear metrics to:   {baseline_json}")
    print(f"Saved text summary to:        {baseline_txt}")
    print(f"Saved interactive plot to:    {baseline_plot}")
    print()
    print("RDAL OUTPUTS")
    print(f"Saved merged monthly data to: {rdal_csv}")
    print(f"Saved nonlinear metrics to:   {rdal_json}")
    print(f"Saved text summary to:        {rdal_txt}")
    print(f"Saved interactive plot to:    {rdal_plot}")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Download provisional Kyoto Dst index data into a time-indexed pandas DataFrame.

Source pages look like:
https://wdc.kugi.kyoto-u.ac.jp/dst_provisional/YYYYMM/index.html

Output:
- CSV
- Parquet
- printed head/tail summary

Notes:
- Times are interpreted as UTC.
- The monthly table labels hours as 1..24 UT; this script maps them to
  00:00..23:00 of that calendar day.
- Data are provisional and for non-commercial use per the source site.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import pandas as pd
import requests


# ============================================================
# USER SETTINGS
# ============================================================

START_DATE = "2024-01-01"         # inclusive
END_DATE   = "2025-06-30 23:00"   # inclusive

OUTPUT_DIR = Path("dst_output")
OUTPUT_CSV = OUTPUT_DIR / "dst_provisional_hourly.csv"
OUTPUT_PARQUET = OUTPUT_DIR / "dst_provisional_hourly.parquet"

TIMEOUT = 30
USER_AGENT = "Mozilla/5.0 (compatible; DstDownloader/1.0)"


# ============================================================
# INTERNALS
# ============================================================

BASE_MONTH_URL = "https://wdc.kugi.kyoto-u.ac.jp/dst_provisional/{yyyymm}/index.html"


@dataclass
class MonthlyResult:
    yyyymm: str
    rows: List[dict]


def month_starts_between(start: pd.Timestamp, end: pd.Timestamp) -> List[pd.Timestamp]:
    start_month = pd.Timestamp(year=start.year, month=start.month, day=1, tz="UTC")
    end_month = pd.Timestamp(year=end.year, month=end.month, day=1, tz="UTC")
    return list(pd.date_range(start_month, end_month, freq="MS", tz="UTC"))


def normalize_range(start_str: str, end_str: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(start_str)
    end = pd.Timestamp(end_str)

    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    else:
        start = start.tz_convert("UTC")

    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    else:
        end = end.tz_convert("UTC")

    # If user gave only a date for END_DATE, include the full day.
    if len(end_str.strip()) <= 10:
        end = end + pd.Timedelta(hours=23)

    return start, end


def fetch_month_page(yyyymm: str) -> str:
    url = BASE_MONTH_URL.format(yyyymm=yyyymm)
    resp = requests.get(
        url,
        headers={"User-Agent": USER_AGENT},
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    return resp.text


def extract_dst_rows_from_html(html: str, year: int, month: int) -> List[dict]:
    """
    Parse the visible table text from the monthly HTML page.

    We look for lines that begin with a day number and contain 24 hourly values.
    Example row:
      1   23   4 -15 -23 ... -36
    """
    text = html.replace("\r", "")
    lines = text.split("\n")

    rows: List[dict] = []

    # Row format:
    # optional spaces + DAY(1-31) + 24 signed integer values
    pattern = re.compile(r"^\s*(\d{1,2})\s+(-?\d+(?:\s+-?\d+){23})\s*$")

    for line in lines:
        m = pattern.match(line)
        if not m:
            continue

        day = int(m.group(1))
        values = [int(x) for x in m.group(2).split()]

        if len(values) != 24:
            continue

        for hour_label, dst_value in enumerate(values, start=1):
            # The source labels the columns 1..24 UT.
            # We map that to 00:00..23:00 UTC.
            ts = pd.Timestamp(year=year, month=month, day=day, tz="UTC") + pd.Timedelta(hours=hour_label - 1)
            rows.append(
                {
                    "datetime_utc": ts,
                    "dst_nT": dst_value,
                    "year": year,
                    "month": month,
                    "day": day,
                    "hour_utc": hour_label - 1,
                    "source_month": f"{year:04d}{month:02d}",
                }
            )

    return rows


def download_month(year: int, month: int) -> MonthlyResult:
    yyyymm = f"{year:04d}{month:02d}"
    html = fetch_month_page(yyyymm)
    rows = extract_dst_rows_from_html(html, year, month)

    if not rows:
        raise ValueError(f"No hourly Dst rows parsed for {yyyymm}")

    return MonthlyResult(yyyymm=yyyymm, rows=rows)


def build_dst_dataframe(start_date: str, end_date: str) -> pd.DataFrame:
    start, end = normalize_range(start_date, end_date)

    all_rows: List[dict] = []

    for ms in month_starts_between(start, end):
        year = ms.year
        month = ms.month
        yyyymm = f"{year:04d}{month:02d}"
        print(f"Downloading {yyyymm} ...")
        result = download_month(year, month)
        all_rows.extend(result.rows)

    df = pd.DataFrame(all_rows)
    if df.empty:
        raise ValueError("No data downloaded.")

    df = df.sort_values("datetime_utc").drop_duplicates(subset=["datetime_utc"])
    df = df.set_index("datetime_utc")

    # Filter requested range
    df = df.loc[(df.index >= start) & (df.index <= end)].copy()

    return df


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = build_dst_dataframe(START_DATE, END_DATE)

    df.to_csv(OUTPUT_CSV)
    try:
        df.to_parquet(OUTPUT_PARQUET)
        parquet_msg = f"Parquet saved: {OUTPUT_PARQUET}"
    except Exception as e:
        parquet_msg = f"Parquet not written ({e})"

    print("\nDone.")
    print(f"Rows: {len(df):,}")
    print(f"Start: {df.index.min()}")
    print(f"End:   {df.index.max()}")
    print(f"CSV saved: {OUTPUT_CSV}")
    print(parquet_msg)

    print("\nHead:")
    print(df.head())

    print("\nTail:")
    print(df.tail())


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Build a cohesive DSCOVR 1-minute dataset from NOAA NCEI.

Targets:
- m1m = Magnetometer 1 minute average
- f1m = Faraday Cup 1 minute average

Outputs:
1. merged_full.parquet / merged_full.csv
2. essentials.parquet / essentials.csv
   columns: time, Bz, By, Bt, Speed, Density

Notes:
- NOAA DSCOVR catalog supports m1m and f1m datatypes.
- Files are served as daily .nc.gz granules under:
  https://www.ngdc.noaa.gov/dscovr/data/YYYY/MM/<filename>

Edit START_DATE and END_DATE below.
"""

from __future__ import annotations

import gzip
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests
import xarray as xr

# =========================
# USER SETTINGS
# =========================
START_DATE = "2025-01-01"
END_DATE   = "2026-01-01"   # exclusive end is easiest mentally; use 2026-01-01 for all of 2025
OUTDIR = Path("dscovr_1m_build")
SAVE_RAW_FILES = False
REQUEST_TIMEOUT = 90
SLEEP_BETWEEN_DOWNLOADS = 0.15

# =========================
# CONSTANTS
# =========================
CATALOG_URL = "https://www.ngdc.noaa.gov/next-catalogs/rest/dscovr/catalog/filename"
BASE_URL = "https://www.ngdc.noaa.gov/dscovr/data"

RAW_DIR = OUTDIR / "raw"
TMP_DIR = OUTDIR / "tmp"
OUT_DIR = OUTDIR / "output"

for d in (RAW_DIR, TMP_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

session = requests.Session()
session.headers.update({"User-Agent": "dscovr-builder/1.0"})


# =========================
# HELPERS
# =========================
def to_catalog_time(date_str: str) -> str:
    """
    NOAA catalog wants UTC timestamps like yyyy-mm-ddTHH:MMZ.
    """
    return pd.Timestamp(date_str, tz="UTC").strftime("%Y-%m-%dT%H:%MZ")


def month_path_from_filename(filename: str) -> str:
    m = re.search(r"_s(\d{14})_", filename)
    if not m:
        raise ValueError(f"Could not parse month path from filename: {filename}")
    ts = m.group(1)
    yyyy = ts[:4]
    mm = ts[4:6]
    return f"{yyyy}/{mm}"


def get_filenames(data_types: str, start_date: str, end_date: str) -> list[str]:
    """
    Query NOAA catalog for filenames.
    data_types example: 'm1m' or 'f1m'
    """
    params = {
        "processEnvs": "oe",
        "dataTypes": data_types,
        "dataStartTime": to_catalog_time(start_date),
        "dataEndTime": to_catalog_time(end_date),
    }
    r = session.get(CATALOG_URL, params=params, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    payload = r.json()
    items = payload.get("items", [])
    if not isinstance(items, list):
        raise RuntimeError(f"Unexpected catalog response: {json.dumps(payload)[:500]}")
    return sorted(items)


def download_bytes(url: str) -> bytes:
    r = session.get(url, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    return r.content


import tempfile
import os

def open_netcdf_from_gz_bytes(gz_bytes: bytes) -> xr.Dataset:
    with gzip.GzipFile(fileobj=io.BytesIO(gz_bytes)) as gz:
        raw_nc = gz.read()

    tmp = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
    try:
        tmp.write(raw_nc)
        tmp.close()

        for engine in ("netcdf4", "h5netcdf", "scipy"):
            try:
                return xr.open_dataset(tmp.name, engine=engine)
            except Exception:
                pass

        raise RuntimeError(f"Could not open NetCDF temp file: {tmp.name}")
    finally:
        try:
            os.unlink(tmp.name)
        except Exception:
            pass

def normalize_time(df: pd.DataFrame) -> pd.DataFrame:
    """
    Try hard to standardize time column to 'time' in UTC.
    """
    candidate_cols = [c for c in df.columns if c.lower() in {"time", "epoch", "datetime", "date_time"}]
    if "time" not in df.columns and candidate_cols:
        df = df.rename(columns={candidate_cols[0]: "time"})

    if "time" not in df.columns:
        # fallback: maybe time is in index after to_dataframe
        if df.index.name and df.index.name.lower() in {"time", "epoch", "datetime", "date_time"}:
            df = df.reset_index().rename(columns={df.index.name: "time"})
        else:
            raise KeyError("Could not identify a time column.")

    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time").drop_duplicates(subset=["time"])
    return df


def find_column(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    """
    Flexible column finder by exact lower-case match first, then substring match.
    """
    lower_map = {c.lower(): c for c in df.columns}

    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]

    for cand in candidates:
        cand_l = cand.lower()
        matches = [c for c in df.columns if cand_l in c.lower()]
        if matches:
            # prefer shortest / most direct match
            matches = sorted(matches, key=len)
            return matches[0]

    return None


def extract_m1m_fields(ds: xr.Dataset) -> pd.DataFrame:
    """
    Magnetometer 1-minute average.
    Goal: keep time, Bz, Bt

    NOAA variable names can vary, so this function searches flexibly.
    """
    df = ds.to_dataframe().reset_index()
    df = normalize_time(df)

    bz_col = find_column(df, [
        "bz_gsm", "bzgsm", "bz", "bz_gse", "bz_gse_nT"
    ])

    bt_col = find_column(df, [
        "bt", "b_total", "bmag", "field_magnitude", "b_magnitude"
    ])

    by_col = find_column(df, [
        "by_gsm", "bygsm", "by", "by_gse", "by_gse_nT"
    ])

    if bz_col is None:
        raise KeyError(f"Could not find Bz-like column in m1m file. Columns: {list(df.columns)}")
    if bt_col is None:
        raise KeyError(f"Could not find Bt-like column in m1m file. Columns: {list(df.columns)}")
    if by_col is None:
        raise KeyError(f"Could not find By-like column in m1m file. Columns: {list(df.columns)}")

    out = df[["time", bz_col, by_col, bt_col]].copy()
    out = out.rename(columns={
        bz_col: "Bz",
        by_col: "By",
        bt_col: "Bt"
    })
    return out

    

def extract_f1m_fields(ds: xr.Dataset) -> pd.DataFrame:
    """
    Faraday Cup 1-minute average.
    Goal: keep time, Speed, Density
    """
    df = ds.to_dataframe().reset_index()
    df = normalize_time(df)

    speed_col = find_column(df, [
        "speed", "vp", "v", "proton_speed", "solar_wind_speed", "bulk_speed"
    ])

    density_col = find_column(df, [
        "density", "np", "n_p", "proton_density", "number_density"
    ])

    if speed_col is None:
        raise KeyError(f"Could not find Speed-like column in f1m file. Columns: {list(df.columns)}")
    if density_col is None:
        raise KeyError(f"Could not find Density-like column in f1m file. Columns: {list(df.columns)}")

    out = df[["time", speed_col, density_col]].copy()
    out = out.rename(columns={speed_col: "Speed", density_col: "Density"})
    return out


def fetch_and_extract(filename: str, kind: str) -> pd.DataFrame:
    """
    kind: 'm1m' or 'f1m'
    """
    month_path = month_path_from_filename(filename)
    url = f"{BASE_URL}/{month_path}/{filename}"

    gz_bytes = download_bytes(url)

    if SAVE_RAW_FILES:
        raw_path = RAW_DIR / filename
        raw_path.write_bytes(gz_bytes)

    ds = open_netcdf_from_gz_bytes(gz_bytes)

    try:
        if kind == "m1m":
            out = extract_m1m_fields(ds)
        elif kind == "f1m":
            out = extract_f1m_fields(ds)
        else:
            raise ValueError(f"Unknown kind: {kind}")
    finally:
        ds.close()

    out["source_file"] = filename
    return out


def build_family(kind: str, filenames: list[str]) -> pd.DataFrame:
    frames = []
    total = len(filenames)

    for i, fn in enumerate(filenames, start=1):
        print(f"[{kind}] {i}/{total} {fn}")
        try:
            frame = fetch_and_extract(fn, kind=kind)
            frames.append(frame)
        except Exception as e:
            print(f"WARNING: failed on {fn}: {e}", file=sys.stderr)
        time.sleep(SLEEP_BETWEEN_DOWNLOADS)

    if not frames:
        raise RuntimeError(f"No frames built for {kind}")

    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values("time").drop_duplicates(subset=["time"])
    return out


def main() -> None:
    print("Querying NOAA catalog...")
    m1m_files = get_filenames("m1m", START_DATE, END_DATE)
    f1m_files = get_filenames("f1m", START_DATE, END_DATE)

    print(f"Found {len(m1m_files)} m1m files")
    print(f"Found {len(f1m_files)} f1m files")

    if not m1m_files:
        raise RuntimeError("No m1m files found for requested range.")
    if not f1m_files:
        raise RuntimeError("No f1m files found for requested range.")

    m1m_df = build_family("m1m", m1m_files)
    f1m_df = build_family("f1m", f1m_files)

    # Save family-specific essentials
    m1m_df.to_parquet(OUT_DIR / "m1m_essentials.parquet", index=False)
    m1m_df.to_csv(OUT_DIR / "m1m_essentials.csv", index=False)

    f1m_df.to_parquet(OUT_DIR / "f1m_essentials.parquet", index=False)
    f1m_df.to_csv(OUT_DIR / "f1m_essentials.csv", index=False)

    # Full merged essentials
    essentials = pd.merge(
        m1m_df[["time", "Bz", "By", "Bt"]],
        f1m_df[["time", "Speed", "Density"]],
        on="time",
        how="outer",
        sort=True,
    ).sort_values("time")

    essentials.to_parquet(OUT_DIR / "essentials.parquet", index=False)
    essentials.to_csv(OUT_DIR / "essentials.csv", index=False)

    # Slightly richer merged dataset with provenance
    merged_full = pd.merge(
        m1m_df,
        f1m_df,
        on="time",
        how="outer",
        suffixes=("_m1m", "_f1m"),
        sort=True,
    ).sort_values("time")

    merged_full.to_parquet(OUT_DIR / "merged_full.parquet", index=False)
    merged_full.to_csv(OUT_DIR / "merged_full.csv", index=False)

    print("\nDone.")
    print(f"Outputs written to: {OUT_DIR.resolve()}")
    print("Files:")
    print(" - m1m_essentials.parquet / .csv")
    print(" - f1m_essentials.parquet / .csv")
    print(" - essentials.parquet / .csv")
    print(" - merged_full.parquet / .csv")


if __name__ == "__main__":
    main()
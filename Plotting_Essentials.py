#!/usr/bin/env python3
"""
Plot DSCOVR essentials + DST as stacked Plotly charts.

Expected inputs:
    dscovr_1m_build/output/essentials.parquet
    or dscovr_1m_build/output/essentials.csv

    dst_output/dst_provisional_hourly.parquet
    or dst_output/dst_provisional_hourly.csv

Output:
    dscovr_1m_build/output/dscovr_essentials_with_dst_plot.html
"""

from pathlib import Path
import pandas as pd
from plotly.subplots import make_subplots
import plotly.graph_objects as go

# =========================
# USER SETTINGS
# =========================
REPO_ROOT = Path(__file__).resolve().parent

DSCOVR_OUTPUT_DIR = REPO_ROOT / "dscovr_1m_build" / "output"
DST_OUTPUT_DIR = REPO_ROOT / "dst_output"

ESSENTIALS_PARQUET_PATH = DSCOVR_OUTPUT_DIR / "essentials.parquet"
ESSENTIALS_CSV_PATH = DSCOVR_OUTPUT_DIR / "essentials.csv"

DST_PARQUET_PATH = DST_OUTPUT_DIR / "dst_provisional_hourly.parquet"
DST_CSV_PATH = DST_OUTPUT_DIR / "dst_provisional_hourly.csv"

HTML_OUT = DSCOVR_OUTPUT_DIR / "dscovr_essentials_with_dst_plot.html"

TITLE = "DSCOVR Essentials + DST Over Time"
USE_RANGESLIDER = False

# Toggle what gets plotted
PLOT_DST = True
PLOT_BZ = True
PLOT_BT = True
PLOT_BY = True
PLOT_DENSITY = True
PLOT_SPEED = True

# Optional: line width
LINE_WIDTH = 1.2


def load_table(parquet_path: Path, csv_path: Path, label: str) -> pd.DataFrame | None:
    """
    Load parquet if present, else csv if present, else return None.
    """
    if parquet_path.exists():
        print(f"Loaded {label} parquet: {parquet_path}")
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        print(f"Loaded {label} csv: {csv_path}")
        return pd.read_csv(csv_path)

    print(f"[WARN] No {label} file found.")
    print(f"       Tried: {parquet_path}")
    print(f"              {csv_path}")
    return None


def load_essentials() -> pd.DataFrame | None:
    df = load_table(ESSENTIALS_PARQUET_PATH, ESSENTIALS_CSV_PATH, "essentials")
    if df is None:
        return None

    if "time" not in df.columns:
        print("[WARN] Essentials file is missing 'time' column. Skipping essentials plots.")
        return None

    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time").copy()

    if df.empty:
        print("[WARN] Essentials dataset is empty after cleaning.")
        return None

    return df


def load_dst() -> pd.DataFrame | None:
    df = load_table(DST_PARQUET_PATH, DST_CSV_PATH, "DST")
    if df is None:
        return None

    # Based on your attached dst file, expected columns are:
    # datetime_utc, dst_nT, ...
    time_col_candidates = ["datetime_utc", "time", "datetime", "timestamp"]
    value_col_candidates = ["dst_nT", "dst", "Dst", "DST"]

    time_col = next((c for c in time_col_candidates if c in df.columns), None)
    value_col = next((c for c in value_col_candidates if c in df.columns), None)

    if time_col is None or value_col is None:
        print("[WARN] DST file does not contain expected time/value columns.")
        print(f"       Found columns: {list(df.columns)}")
        return None

    out = df[[time_col, value_col]].copy()
    out = out.rename(columns={time_col: "time", value_col: "DST"})

    out["time"] = pd.to_datetime(out["time"], utc=True, errors="coerce")
    out["DST"] = pd.to_numeric(out["DST"], errors="coerce")
    out = out.dropna(subset=["time", "DST"]).sort_values("time").copy()

    if out.empty:
        print("[WARN] DST dataset is empty after cleaning.")
        return None

    return out


def build_plot_specs(essentials_df: pd.DataFrame | None, dst_df: pd.DataFrame | None):
    """
    Create a list of plot specs based on toggles + actual available data.
    Each item is a dict like:
        {
            "title": "Bz",
            "df": essentials_df,
            "time_col": "time",
            "value_col": "Bz",
            "yaxis_title": "Bz"
        }
    """
    specs = []

    def maybe_add(toggle: bool, df: pd.DataFrame | None, value_col: str, title: str, yaxis_title: str):
        if not toggle:
            print(f"[INFO] {title}: toggle is False, skipping.")
            return
        if df is None:
            print(f"[INFO] {title}: source dataframe unavailable, skipping.")
            return
        if value_col not in df.columns:
            print(f"[INFO] {title}: column '{value_col}' not found, skipping.")
            return

        series = pd.to_numeric(df[value_col], errors="coerce")
        valid_mask = series.notna()
        if valid_mask.sum() == 0:
            print(f"[INFO] {title}: no valid numeric data, skipping.")
            return

        plot_df = df.loc[valid_mask, ["time", value_col]].copy()
        if plot_df.empty:
            print(f"[INFO] {title}: empty after filtering, skipping.")
            return

        specs.append({
            "title": title,
            "df": plot_df,
            "time_col": "time",
            "value_col": value_col,
            "yaxis_title": yaxis_title,
        })

    maybe_add(PLOT_DST, dst_df, "DST", "DST", "DST (nT)")
    maybe_add(PLOT_BZ, essentials_df, "Bz", "Bz", "Bz")
    maybe_add(PLOT_BT, essentials_df, "Bt", "Bt", "Bt")
    maybe_add(PLOT_BY, essentials_df, "By", "By", "By")
    maybe_add(PLOT_DENSITY, essentials_df, "Density", "Density", "Density")
    maybe_add(PLOT_SPEED, essentials_df, "Speed", "Speed", "Speed")

    return specs


def make_figure(plot_specs):
    if not plot_specs:
        raise RuntimeError("Nothing to plot. All toggles were off or no valid data was available.")

    fig = make_subplots(
        rows=len(plot_specs),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        subplot_titles=[spec["title"] for spec in plot_specs],
    )

    for i, spec in enumerate(plot_specs, start=1):
        df = spec["df"]
        value_col = spec["value_col"]

        fig.add_trace(
            go.Scattergl(
                x=df["time"],
                y=df[value_col],
                mode="lines",
                name=spec["title"],
                line=dict(width=LINE_WIDTH),
            ),
            row=i,
            col=1,
        )

        fig.update_yaxes(
            title_text=spec["yaxis_title"],
            showgrid=True,
            row=i,
            col=1,
        )

    fig.update_xaxes(showgrid=True)
    fig.update_layout(
        template="plotly_dark",
        title=TITLE,
        height=max(450, 250 * len(plot_specs)),
        hovermode="x unified",
        legend=dict(orientation="h"),
        margin=dict(l=70, r=30, t=80, b=50),
    )

    if USE_RANGESLIDER:
        fig.update_xaxes(rangeslider_visible=True, row=len(plot_specs), col=1)

    fig.update_xaxes(title_text="Time", row=len(plot_specs), col=1)

    return fig


def main():
    DSCOVR_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    essentials_df = load_essentials()
    dst_df = load_dst()

    plot_specs = build_plot_specs(essentials_df, dst_df)
    fig = make_figure(plot_specs)

    fig.write_html(HTML_OUT, include_plotlyjs="cdn")
    print(f"Saved interactive plot to: {HTML_OUT}")


if __name__ == "__main__":
    main()
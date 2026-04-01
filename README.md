# Space-Weather-and-Risk-Adjustment-in-Markets

This repository is an exploratory research workspace for studying whether space-weather conditions, especially geomagnetic-storm-related solar wind and IMF behavior, show up in operational or market-sensitive datasets.

The current focus is on building a rough research loop:

1. Download solar-wind and geomagnetic context data.
2. Engineer a simple impact score from DSCOVR and Dst data.
3. Compare that score, and related delay proxies, against airline delays and Delta Air Lines market behavior.

## Status

This is a research exploration repo, not a finished pipeline.

That means:

- The code is organized as standalone scripts, not as a packaged library or production workflow.
- Several scripts use hard-coded date ranges, paths, and tunable settings near the top of each file.
- Outputs are written directly into repo folders and are meant to support iteration and inspection.
- The models and transformations here should be treated as hypotheses and exploratory proxies, not as validated production signals.

## What This Repo Contains

### Data collection and preprocessing

- `F1M+M1M_Download.py`
  Downloads NOAA DSCOVR 1-minute magnetometer (`m1m`) and Faraday cup (`f1m`) data, merges them, and produces an "essentials" dataset with:
  `time`, `Bz`, `By`, `Bt`, `Speed`, `Density`.

- `DST_Download.py`
  Downloads provisional Kyoto Dst index data and saves an hourly time series.

- `Plotting_Essentials.py`
  Builds an interactive Plotly view of the DSCOVR essentials data alongside Dst.

### Feature engineering / impact scoring

- `Impact_Score.py`
  Merges DSCOVR and Dst data, computes derived solar-wind coupling features, and creates an exploratory `ImpactScore` time series. It also saves combined datasets and an interactive diagnostics plot.

### Delay and market comparison scripts

- `Delays-X-IS.py`
  Aggregates the minutely impact score to monthly totals and compares it with monthly airline delay statistics.

- `Delays-X-Stock.py`
  Compares monthly Delta Air Lines delays with monthly DAL stock prices.

- `Delays-X-Stock+1.py`
  Runs a similar delay-vs-stock comparison with a `t+1` alignment to test whether delay conditions line up better with the following month's stock price.

- `Delays-X-StockB.py`
  Extends the stock analysis by building an RDAL residual return series that attempts to neutralize DAL against broader market, oil, and sector exposures.

## Data Sources Used

The scripts currently pull from or depend on:

- NOAA NCEI DSCOVR solar wind / IMF data
- Kyoto WDC provisional Dst index
- U.S. airline delay data in `delay_data/Airline_Delay_Cause.csv`
- Yahoo Finance market data via `yfinance`

## Repository Layout

Main scripts live at the repo root. Generated artifacts are written into folders such as:

- `dscovr_1m_build/output/`
- `dst_output/`
- `impact_output/`
- `impact_delay_output/`
- `delta_stock_delay_output/`
- `delta_stock_delay_output_t_plus_1/`
- `delta_rdal_delay_output/`

Those folders contain intermediate datasets, summaries, and Plotly HTML outputs that are useful for inspection during research.

## Typical Research Flow

There is no single end-to-end orchestrator yet. The rough workflow is:

1. Run `F1M+M1M_Download.py` to build the DSCOVR essentials dataset.
2. Run `DST_Download.py` to download hourly Dst data.
3. Run `Plotting_Essentials.py` if you want a quick visual QC pass.
4. Run `Impact_Score.py` to produce the combined feature set and exploratory impact score.
5. Run one or more comparison scripts:
   - `Delays-X-IS.py`
   - `Delays-X-Stock.py`
   - `Delays-X-Stock+1.py`
   - `Delays-X-StockB.py`

In practice, each script can also be run independently if its expected input files already exist.

## Environment

There is currently no `requirements.txt` or lockfile. Based on the scripts, the main Python dependencies are:

- `pandas`
- `numpy`
- `requests`
- `xarray`
- `netcdf4` or `h5netcdf` or `scipy` for NetCDF reading
- `plotly`
- `yfinance`
- `scikit-learn`
- `statsmodels`
- `pyarrow` or another parquet engine if you want parquet output

Each script is intended to be run directly with Python after installing the needed packages.

## Important Caveats

- This repository is for exploration, backtesting ideas, and early signal research.
- It is not a production trading system, not a validated forecasting pipeline, and not an automated ETL platform.
- Some transformations are heuristic by design, especially the impact-score construction and the market linkage tests.
- Output files in the repo should be treated as working artifacts or snapshots, not as final published results.

## Possible Next Steps

If this project gets pushed beyond exploration, the next sensible upgrades would be:

- move settings into config files or CLI arguments
- add a reproducible environment file
- separate raw data, intermediate data, and final outputs more cleanly
- add tests around parsing and feature engineering
- formalize the research pipeline into a repeatable workflow
- document assumptions and validation methodology more rigorously

## Summary

This repo is best understood as a working lab notebook in code form: a place to test whether space-weather-related variables can be transformed into useful explanatory signals for delays, factor-sensitive behavior, or stock pricing, before investing in a more formal pipeline.

import os
import yaml
import logging
import pandas as pd
import numpy as np
import yfinance as yf
from typing import Dict, List, Optional

from data.validate import mark_suspend

# Configure logger
logger = logging.getLogger(__name__)

# Load config
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "default.yaml")
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

TZ = config["data"]["timezone"]
CACHE_DIR = config["data"]["cache_dir"]
os.makedirs(CACHE_DIR, exist_ok=True)

def fetch_ohlcv(ticker: str, start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
    """
    Fetch OHLCV data for a single IDX stock.
    Input ticker should be 4 letters (e.g. BBCA).
    Output dataframe will be indexed by timezone-aware datetime (Asia/Jakarta),
    with columns: open, high, low, close, volume, value, frequency.
    """
    # Force uppercase just in case
    ticker = ticker.upper()

    # Internal caching to parquet
    cache_path = os.path.join(CACHE_DIR, f"{ticker}.parquet")

    start_ts = pd.Timestamp(start).tz_localize(TZ).normalize() if pd.Timestamp(start).tz is None else pd.Timestamp(start).tz_convert(TZ).normalize()
    end_ts = pd.Timestamp(end).tz_localize(TZ).normalize() if pd.Timestamp(end).tz is None else pd.Timestamp(end).tz_convert(TZ).normalize()

    # Try cache
    if use_cache and os.path.exists(cache_path):
        try:
            df = pd.read_parquet(cache_path)
            # Check if cache covers requested range
            if not df.empty:
                min_idx = df.index.min()
                max_idx = df.index.max()
                if min_idx <= start_ts and max_idx >= end_ts:
                    # Satisfied by cache
                    return df.loc[start_ts:end_ts].copy()
        except Exception as e:
            logger.warning(f"Error reading cache for {ticker}: {e}")

    # Fetch from yfinance
    yf_ticker = f"{ticker}.JK"

    # Fetch a bit more to ensure we cover the range due to yfinance timezone oddities
    # We use start and end strings in YYYY-MM-DD
    # Adding a day buffer for end date
    fetch_start = start_ts.strftime("%Y-%m-%d")
    fetch_end = (end_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    df = yf.download(yf_ticker, start=fetch_start, end=fetch_end, progress=False)

    # yf.download returns multi-index columns if downloading multiple tickers,
    # but for single ticker it might return simple columns in older versions,
    # and multi-index in newer versions.
    if isinstance(df.columns, pd.MultiIndex):
        # Flatten multi-index
        df.columns = df.columns.get_level_values(0)

    # If empty, return empty dataframe with correct schema
    schema_cols = ['open', 'high', 'low', 'close', 'volume', 'value', 'frequency']
    if df.empty:
        empty_df = pd.DataFrame(columns=schema_cols)
        empty_df.index = pd.DatetimeIndex([], name='date')
        return empty_df

    # Rename columns to lowercase
    df.columns = [c.lower() for c in df.columns]

    # Ensure all required columns exist
    for col in schema_cols:
        if col not in df.columns:
            df[col] = np.nan

    # Keep only the required schema columns
    df = df[schema_cols]

    # Fix index timezone and sort
    df.index.name = 'date'
    if df.index.tz is None:
        df.index = df.index.tz_localize(TZ)
    else:
        df.index = df.index.tz_convert(TZ)
    df.index = df.index.normalize()

    # Remove duplicates and sort
    df = df[~df.index.duplicated(keep="first")].sort_index()

    # Filter to requested range exactly
    df = df.loc[start_ts:end_ts]

    # Update cache (merge if possible)
    if use_cache:
        try:
            if os.path.exists(cache_path):
                old_df = pd.read_parquet(cache_path)
                combined = pd.concat([old_df, df])
                combined = combined[~combined.index.duplicated(keep="last")].sort_index()
                combined.to_parquet(cache_path)
            else:
                df.to_parquet(cache_path)
        except Exception as e:
            logger.warning(f"Error writing cache for {ticker}: {e}")

    return df.copy()


def fetch_universe(tickers: List[str], start: str, end: str, use_cache: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Fetch OHLCV data for multiple tickers.
    Handles errors gracefully per-ticker.
    """
    results = {}
    for ticker in tickers:
        try:
            df = fetch_ohlcv(ticker, start, end, use_cache)
            results[ticker] = df
        except Exception as e:
            logger.error(f"Failed to fetch data for {ticker}: {e}")

    return results

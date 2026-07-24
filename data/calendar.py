import os
import yaml
import pandas as pd
import yfinance as yf

# Load config
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "default.yaml")
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

TZ = config["data"]["timezone"]
BENCHMARK = config["data"]["benchmark"]
CACHE_DIR = config["data"]["cache_dir"]

_CALENDAR_CACHE: pd.DatetimeIndex | None = None

def _load_calendar() -> pd.DatetimeIndex:
    """
    Load the trading calendar from actual benchmark data (e.g. ^JKSE).
    Caches the data to disk to avoid repeated network calls.
    """
    global _CALENDAR_CACHE
    if _CALENDAR_CACHE is not None:
        return _CALENDAR_CACHE

    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{BENCHMARK}_calendar.parquet")

    if os.path.exists(cache_path):
        try:
            df = pd.read_parquet(cache_path)
            if not df.empty:
                _CALENDAR_CACHE = df.index
                if _CALENDAR_CACHE.tz is None:
                    _CALENDAR_CACHE = _CALENDAR_CACHE.tz_localize(TZ)
                elif str(_CALENDAR_CACHE.tz) != TZ:
                    _CALENDAR_CACHE = _CALENDAR_CACHE.tz_convert(TZ)
                return _CALENDAR_CACHE
        except Exception:
            pass

    # Fetch history if not cached
    ticker = yf.Ticker(BENCHMARK)
    df = ticker.history(period="max")

    if df.empty:
        raise ValueError(f"Failed to fetch benchmark data for {BENCHMARK}")

    if df.index.tz is None:
        idx = pd.to_datetime(df.index.date).tz_localize(TZ)
    else:
        idx = df.index.tz_convert(TZ).normalize()

    df.index = idx
    df = df[~df.index.duplicated(keep="first")].sort_index()

    df.to_parquet(cache_path)

    _CALENDAR_CACHE = df.index
    return _CALENDAR_CACHE

def get_trading_days(start, end) -> pd.DatetimeIndex:
    """
    Get all trading days between start and end (inclusive) based on actual market data.
    """
    cal = _load_calendar()

    start_ts = pd.Timestamp(start)
    if start_ts.tz is None:
        start_ts = start_ts.tz_localize(TZ)
    else:
        start_ts = start_ts.tz_convert(TZ)

    end_ts = pd.Timestamp(end)
    if end_ts.tz is None:
        end_ts = end_ts.tz_localize(TZ)
    else:
        end_ts = end_ts.tz_convert(TZ)

    start_ts = start_ts.normalize()
    end_ts = end_ts.normalize()

    mask = (cal >= start_ts) & (cal <= end_ts)
    return cal[mask]

def is_trading_day(date) -> bool:
    """
    Check if a given date is a trading day.
    """
    cal = _load_calendar()

    ts = pd.Timestamp(date)
    if ts.tz is None:
        ts = ts.tz_localize(TZ)
    else:
        ts = ts.tz_convert(TZ)

    ts = ts.normalize()
    return ts in cal

def next_trading_day(date, n: int = 1) -> pd.Timestamp:
    """
    Get the next nth trading day from the given date.
    Can be negative to get past trading days.
    """
    cal = _load_calendar()

    ts = pd.Timestamp(date)
    if ts.tz is None:
        ts = ts.tz_localize(TZ)
    else:
        ts = ts.tz_convert(TZ)

    ts = ts.normalize()

    if n > 0:
        future_days = cal[cal > ts]
        if len(future_days) >= n:
            return future_days[n - 1]
        raise ValueError(f"Not enough future trading days to get n={n} after {ts}")
    elif n < 0:
        past_days = cal[cal < ts]
        if len(past_days) >= abs(n):
            return past_days[n]
        raise ValueError(f"Not enough past trading days to get n={n} before {ts}")
    else:
        if ts in cal:
            return ts
        raise ValueError(f"{ts} is not a trading day, cannot return n=0")

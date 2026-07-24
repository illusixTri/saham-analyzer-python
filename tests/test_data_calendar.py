import os
import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from data.calendar import get_trading_days, is_trading_day, next_trading_day

@pytest.fixture(autouse=True)
def mock_yfinance_and_cache(tmp_path):
    # Mock cache dir
    with patch("data.calendar.CACHE_DIR", str(tmp_path)):
        # Mock yfinance return
        df_jkse = pd.read_parquet("tests/fixtures/jkse.parquet")

        mock_ticker = MagicMock()
        mock_ticker.history.return_value = df_jkse

        with patch("yfinance.Ticker", return_value=mock_ticker):
            # Also clear the in-memory cache to force loading
            import data.calendar
            data.calendar._CALENDAR_CACHE = None
            yield

def test_get_trading_days():
    start = "2023-01-01"
    end = "2023-01-10"
    days = get_trading_days(start, end)

    # Check timezone
    assert str(days.tz) == "Asia/Jakarta"

    # Check it only returns days within the range
    start_ts = pd.Timestamp(start).tz_localize("Asia/Jakarta")
    end_ts = pd.Timestamp(end).tz_localize("Asia/Jakarta")
    assert days.min() >= start_ts
    assert days.max() <= end_ts

def test_is_trading_day():
    df_jkse = pd.read_parquet("tests/fixtures/jkse.parquet")
    valid_date = df_jkse.index[0].strftime("%Y-%m-%d")
    invalid_date = "2022-12-31" # out of range for this synthetic data

    assert is_trading_day(valid_date) is True
    assert is_trading_day(invalid_date) is False

def test_next_trading_day():
    df_jkse = pd.read_parquet("tests/fixtures/jkse.parquet")

    d1 = df_jkse.index[0]
    d2 = df_jkse.index[1]

    # Positive n
    res = next_trading_day(d1, n=1)
    assert res == d2

    # Negative n
    res_neg = next_trading_day(d2, n=-1)
    assert res_neg == d1

    # n = 0
    res_zero = next_trading_day(d1, n=0)
    assert res_zero == d1

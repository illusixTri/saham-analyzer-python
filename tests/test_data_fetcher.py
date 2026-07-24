import os
import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from data.fetcher import fetch_ohlcv, fetch_universe

@pytest.fixture
def mock_cache_dir(tmp_path):
    with patch("data.fetcher.CACHE_DIR", str(tmp_path)):
        yield str(tmp_path)

@pytest.fixture
def normal_data():
    return pd.read_parquet("tests/fixtures/normal.parquet")

def test_fetch_ohlcv_cache_miss(mock_cache_dir, normal_data):
    # Setup mock yfinance return
    with patch("yfinance.download") as mock_download:
        mock_download.return_value = normal_data

        start = "2023-01-01"
        end = "2023-01-10"

        df = fetch_ohlcv("BBCA", start, end, use_cache=True)

        # Check call arguments
        # It should append .JK internally
        args, kwargs = mock_download.call_args
        assert args[0] == "BBCA.JK"

        # Check columns
        expected_cols = ['open', 'high', 'low', 'close', 'volume', 'value', 'frequency']
        assert list(df.columns) == expected_cols

        # Check timezone
        assert str(df.index.tz) == "Asia/Jakarta"

        # Check cache was created
        cache_file = os.path.join(mock_cache_dir, "BBCA.parquet")
        assert os.path.exists(cache_file)

def test_fetch_ohlcv_cache_hit(mock_cache_dir, normal_data):
    # Pre-populate cache
    ticker = "GOTO"
    cache_path = os.path.join(mock_cache_dir, f"{ticker}.parquet")
    normal_data.to_parquet(cache_path)

    with patch("yfinance.download") as mock_download:
        start = normal_data.index.min().strftime("%Y-%m-%d")
        end = normal_data.index.max().strftime("%Y-%m-%d")

        df = fetch_ohlcv(ticker, start, end, use_cache=True)

        # yfinance shouldn't be called
        mock_download.assert_not_called()

        assert not df.empty
        assert len(df) == len(normal_data)

def test_fetch_ohlcv_empty_yfinance(mock_cache_dir):
    with patch("yfinance.download") as mock_download:
        mock_download.return_value = pd.DataFrame()

        df = fetch_ohlcv("UNKNOWN", "2023-01-01", "2023-01-05")

        # Should return empty DF with correct columns
        expected_cols = ['open', 'high', 'low', 'close', 'volume', 'value', 'frequency']
        assert list(df.columns) == expected_cols
        assert df.empty

def test_fetch_universe(mock_cache_dir, normal_data):
    with patch("yfinance.download") as mock_download:
        mock_download.return_value = normal_data

        tickers = ["TLKM", "ASII"]
        res = fetch_universe(tickers, "2023-01-01", "2023-01-10")

        assert "TLKM" in res
        assert "ASII" in res

        assert not res["TLKM"].empty
        assert not res["ASII"].empty

def test_fetch_universe_partial_failure(mock_cache_dir, normal_data):
    def mock_download_side_effect(ticker, **kwargs):
        if ticker == "FAIL.JK":
            raise Exception("Network error")
        return normal_data

    with patch("yfinance.download", side_effect=mock_download_side_effect):
        tickers = ["GOOD", "FAIL"]
        res = fetch_universe(tickers, "2023-01-01", "2023-01-10")

        assert "GOOD" in res
        assert not res["GOOD"].empty

        # FAIL should not crash the process, but shouldn't be in the results (or it returns empty, depending on how fetch_ohlcv fails. fetch_ohlcv does not swallow exceptions from yf.download unless it returns an empty DF, here we raise).
        # Actually our fetch_universe catches exceptions and just logs them.
        assert "FAIL" not in res

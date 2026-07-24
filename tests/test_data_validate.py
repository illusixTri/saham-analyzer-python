import pytest
import pandas as pd
from unittest.mock import patch, MagicMock

from data.validate import validate_ohlcv, mark_suspend

@pytest.fixture(autouse=True)
def mock_get_trading_days():
    # We mock get_trading_days to return the index of the dataframe we pass in,
    # except when we are explicitly testing for gaps.
    with patch("data.validate.get_trading_days") as mock_gtd:
        # By default return a wide range so we don't have gaps
        # We can override this in specific tests
        yield mock_gtd

def test_validate_normal(mock_get_trading_days):
    df = pd.read_parquet("tests/fixtures/normal.parquet")
    mock_get_trading_days.return_value = df.index

    report = validate_ohlcv(df)
    assert report.is_valid is True
    assert not report.suspensions
    assert not report.unexplained_gaps
    assert not report.duplicate_indices
    assert not report.invalid_prices
    assert not report.possible_splits

def test_validate_suspend(mock_get_trading_days):
    df = pd.read_parquet("tests/fixtures/suspend.parquet")
    mock_get_trading_days.return_value = df.index

    report = validate_ohlcv(df)
    assert report.is_valid is False
    assert len(report.suspensions) == 2

def test_validate_gap(mock_get_trading_days):
    df = pd.read_parquet("tests/fixtures/gap.parquet")
    # Simulate that actual trading days are a continuous business date range
    start = df.index.min()
    end = df.index.max()
    full_index = pd.date_range(start=start, end=end, freq="B")
    mock_get_trading_days.return_value = full_index

    report = validate_ohlcv(df)
    assert report.is_valid is False
    assert len(report.unexplained_gaps) > 0

def test_validate_invalid_prices(mock_get_trading_days):
    df = pd.read_parquet("tests/fixtures/invalid.parquet")
    mock_get_trading_days.return_value = df.index

    report = validate_ohlcv(df)
    assert report.is_valid is False
    assert len(report.invalid_prices) == 4

def test_validate_possible_splits(mock_get_trading_days):
    df = pd.read_parquet("tests/fixtures/split.parquet")
    mock_get_trading_days.return_value = df.index

    report = validate_ohlcv(df)
    assert report.is_valid is False
    assert len(report.possible_splits) == 1

def test_validate_duplicate_indices(mock_get_trading_days):
    df = pd.read_parquet("tests/fixtures/duplicate.parquet")
    mock_get_trading_days.return_value = df.index.drop_duplicates()

    report = validate_ohlcv(df)
    assert report.is_valid is False
    assert len(report.duplicate_indices) == 1

def test_mark_suspend():
    df = pd.read_parquet("tests/fixtures/suspend.parquet")

    df_marked = mark_suspend(df)

    assert 'is_suspend' in df_marked.columns
    assert len(df_marked) == len(df)
    assert df_marked['is_suspend'].sum() == 2

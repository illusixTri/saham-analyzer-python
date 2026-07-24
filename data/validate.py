import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List

from data.calendar import get_trading_days, is_trading_day

@dataclass
class ValidationReport:
    is_valid: bool = True
    suspensions: List[pd.Timestamp] = field(default_factory=list)
    unexplained_gaps: List[pd.Timestamp] = field(default_factory=list)
    duplicate_indices: List[pd.Timestamp] = field(default_factory=list)
    invalid_prices: List[pd.Timestamp] = field(default_factory=list)
    possible_splits: List[pd.Timestamp] = field(default_factory=list)

    def log(self):
        if not self.is_valid:
            print("Validation Report: Data has issues.")
            if self.suspensions:
                print(f" - Suspensions: {len(self.suspensions)} dates")
            if self.unexplained_gaps:
                print(f" - Unexplained gaps: {len(self.unexplained_gaps)} dates")
            if self.duplicate_indices:
                print(f" - Duplicate indices: {len(self.duplicate_indices)} dates")
            if self.invalid_prices:
                print(f" - Invalid prices (<=0, NaN, High<Low, Close outside Low-High): {len(self.invalid_prices)} dates")
            if self.possible_splits:
                print(f" - Possible stock splits (>40% change): {len(self.possible_splits)} dates")
        else:
            print("Validation Report: Data is valid.")

def validate_ohlcv(df: pd.DataFrame) -> ValidationReport:
    """
    Validate OHLCV data for IDX stocks.
    """
    report = ValidationReport()
    if df.empty:
        report.is_valid = False
        return report

    # 1. Duplicate indices
    dups = df.index[df.index.duplicated()].tolist()
    if dups:
        report.duplicate_indices = dups
        report.is_valid = False

    # Unique dataframe for further checks
    df_unique = df[~df.index.duplicated(keep="first")]

    # 2. Suspensions: volume == 0 AND open == high == low == close
    # Use isclose for float comparison
    suspend_mask = (df_unique['volume'] == 0) & \
                   np.isclose(df_unique['open'], df_unique['high']) & \
                   np.isclose(df_unique['high'], df_unique['low']) & \
                   np.isclose(df_unique['low'], df_unique['close'])

    suspensions = df_unique.index[suspend_mask].tolist()
    if suspensions:
        report.suspensions = suspensions
        report.is_valid = False

    # 3. Unexplained gaps
    min_date = df_unique.index.min()
    max_date = df_unique.index.max()
    expected_days = get_trading_days(min_date, max_date)

    # Missing dates in dataframe
    missing = expected_days.difference(df_unique.index)
    if not missing.empty:
        report.unexplained_gaps = missing.tolist()
        report.is_valid = False

    # 4. Invalid prices: <=0, NaN, high < low, close outside [low, high]
    price_cols = ['open', 'high', 'low', 'close']
    invalid_mask = pd.Series(False, index=df_unique.index)

    for col in price_cols:
        invalid_mask |= df_unique[col].isna() | (df_unique[col] <= 0)

    # high < low
    invalid_mask |= (df_unique['high'] < df_unique['low'])
    # close outside [low, high]
    invalid_mask |= (df_unique['close'] < df_unique['low']) | (df_unique['close'] > df_unique['high'])

    invalid_prices = df_unique.index[invalid_mask].tolist()
    if invalid_prices:
        report.invalid_prices = invalid_prices
        report.is_valid = False

    # 5. Possible stock split: > 40% change in close without volume spike
    # Simplification for detection: Just > 40% absolute daily change in close.
    # Volume spike check: volume is not more than say 10x 20-day MA
    if len(df_unique) > 1:
        # Calculate percent return using close vs previous close
        # Be mindful of suspension or missing days
        pct_change = df_unique['close'].pct_change().abs()
        possible_split_mask = pct_change > 0.4

        # It's a possible split if price changed drastically
        splits = df_unique.index[possible_split_mask].tolist()
        if splits:
            report.possible_splits = splits
            # We don't necessarily set is_valid to False, it's just a warning.
            # But the prompt says "LAPORKAN", not explicitly fail. We'll mark is_valid=False for strictly following "Data has issues"
            report.is_valid = False

    return report


def mark_suspend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menambah kolom boolean `is_suspend`. Jangan menghapus baris.
    """
    if df.empty:
        df['is_suspend'] = pd.Series(dtype=bool)
        return df

    df = df.copy()

    suspend_mask = (df['volume'] == 0) & \
                   np.isclose(df['open'], df['high']) & \
                   np.isclose(df['high'], df['low']) & \
                   np.isclose(df['low'], df['close'])

    df['is_suspend'] = suspend_mask
    return df

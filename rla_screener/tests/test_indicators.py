import pytest
import pandas as pd
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rla_screener.indicators import atr_rma, ut_bot, ut_bot_long, rs50, roc

def get_sample_df() -> pd.DataFrame:
    # 15 bars of synthetic data
    data = {
        'high':  [10, 12, 11, 14, 15, 13, 16, 18, 17, 19, 20, 22, 21, 23, 25],
        'low':   [8,  9,  10, 11, 12, 10, 14, 15, 14, 16, 17, 19, 18, 20, 22],
        'close': [9,  11, 10, 13, 14, 11, 15, 17, 15, 18, 19, 21, 19, 22, 24],
        'volume': [100]*15
    }
    return pd.DataFrame(data, index=pd.date_range("2026-01-01", periods=15))

def test_atr_rma_synthetic():
    """
    Test perhitungan ATR menggunakan RMA.
    Kita tes pada period=5.

    Bar TR (True Range):
    0: h-l = 10-8 = 2
    1: max(12-9, 12-9, 9-9) = 3  (karena c[0]=9)
    2: max(11-10, 11-11, 10-11) = 1 (c[1]=11) -> tr=1
    3: max(14-11, 14-10, 11-10) = 4 (c[2]=10) -> tr=4
    4: max(15-12, 15-13, 12-13) = 3 (c[3]=13) -> tr=3
    TR array = [2, 3, 1, 4, 3, ...]

    RMA[4] (initial value) = mean(2, 3, 1, 4, 3) = 13/5 = 2.6

    Bar 5 TR:
    5: max(13-10, 13-14, 10-14) = 4 (c[4]=14) -> tr=4
    RMA[5] = (RMA[4] * 4 + TR[5]) / 5 = (2.6 * 4 + 4) / 5 = 14.4 / 5 = 2.88
    """
    df = get_sample_df()
    atr = atr_rma(df, 5)

    # Check NaN for first 4 elements (0, 1, 2, 3)
    assert np.isnan(atr.iloc[0])
    assert np.isnan(atr.iloc[3])

    # Check RMA[4] (index 4)
    assert np.isclose(atr.iloc[4], 2.6)

    # Check RMA[5] (index 5)
    assert np.isclose(atr.iloc[5], 2.88)

def test_ut_bot_no_lookahead():
    """
    Test look-ahead causality untuk UT Bot.
    Nilai indikator pada bar `t` pada seri penuh harus sama dengan
    nilai indikator bar `t` pada seri yang terpotong di `t`.
    """
    df = get_sample_df()
    period = 5
    kv = 2.0

    full_ut = ut_bot(df, period, kv)

    for t in range(5, len(df)):
        truncated_df = df.iloc[:t+1]
        truncated_ut = ut_bot(truncated_df, period, kv)

        assert np.isclose(full_ut.iloc[t], truncated_ut.iloc[t], equal_nan=True), \
            f"Look-ahead bias detected at index {t}: Full={full_ut.iloc[t]}, Trunc={truncated_ut.iloc[t]}"

def test_edge_cases():
    """
    Test konstan series, zero volume, < period bars.
    """
    # 1. Constant series
    df_const = pd.DataFrame({
        'high': [100]*30,
        'low': [100]*30,
        'close': [100]*30,
        'volume': [0]*30
    })

    # ATR should be 0 from period-1 onwards
    atr = atr_rma(df_const, 10)
    assert np.all(atr.iloc[9:] == 0)

    # UT bot step
    ut = ut_bot(df_const, 10, 3.0)
    # Karena harga tetap dan TR=0 (nLoss=0), UT stop harusnya = harga (100) setelah inisialisasi
    assert np.all(ut.iloc[9:] == 100)

    # 2. Short data (< period)
    df_short = pd.DataFrame({
        'high': [100]*5,
        'low': [90]*5,
        'close': [95]*5,
        'volume': [1000]*5
    })

    atr_short = atr_rma(df_short, 10)
    assert atr_short.isna().all()

    ut_short = ut_bot(df_short, 10, 3.0)
    # nLoss semuanya NaN, maka semuanya NaN
    assert ut_short.isna().all()

def test_roc_zero_div():
    """
    Test agar roc tidak division by zero jika ada close=0.
    """
    df_zero = pd.Series([0, 10, 20, 0, 40])
    # period = 2
    # 0 -> NaN
    # 10 -> NaN
    # 20 -> (20 - 0) / 0 = inf -> tapi harusnya di-handle jadi NaN
    # 0 -> (0 - 10) / 10 = -1
    # 40 -> (40 - 20) / 20 = 1

    r = roc(df_zero, 2)
    assert pd.isna(r.iloc[2]) # Karena close[0] = 0
    assert r.iloc[3] == -100.0 # (0-10)/10 * 100
    assert r.iloc[4] == 100.0 # (40-20)/20 * 100

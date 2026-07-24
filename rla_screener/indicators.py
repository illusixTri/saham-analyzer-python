import pandas as pd
import numpy as np

def atr_rma(df: pd.DataFrame, period: int) -> pd.Series:
    """
    Menghitung True Range dan meratakannya dengan RMA (Wilder's Smoothing).
    Sesuai dengan ta.atr() di Pine Script.
    """
    high = df['high'].values
    low = df['low'].values
    close = df['close'].values

    n = len(df)
    tr = np.zeros(n)
    if n > 0:
        tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr1 = high[i] - low[i]
        tr2 = abs(high[i] - close[i-1])
        tr3 = abs(low[i] - close[i-1])
        tr[i] = max(tr1, tr2, tr3)

    rma = np.full(n, np.nan)
    if n < period:
        return pd.Series(rma, index=df.index)

    # Pine's RMA initializes with SMA of the first `period` valid TR values
    sma_first = np.mean(tr[:period])
    rma[period-1] = sma_first

    for i in range(period, n):
        rma[i] = (rma[i-1] * (period - 1) + tr[i]) / period

    return pd.Series(rma, index=df.index)

def ut_bot(df: pd.DataFrame, atr_period: int, key_value: float) -> pd.Series:
    """
    Implementasi UT Bot Trailing Stop secara stateful bar-by-bar.
    Mengikuti presisi Pine Script RLA Hybrid AST LITE v5.
    """
    xATR = atr_rma(df, atr_period).values
    nLoss = key_value * xATR
    src = df['close'].values

    n = len(df)
    ut_stop = np.full(n, np.nan)

    for i in range(n):
        if i == 0:
            # Di Pine, bar pertama diinisialisasi dengan src jika belum ada state
            # Namun karena nLoss masih NaN, lebih aman mengikuti iterasi
            if not pd.isna(nLoss[i]):
                ut_stop[i] = src[i]
            continue

        prev_stop = ut_stop[i-1]

        if pd.isna(nLoss[i]):
            ut_stop[i] = np.nan
        elif pd.isna(prev_stop):
            # Inisialisasi awal saat nLoss pertama kali valid
            ut_stop[i] = src[i]
        else:
            if src[i] > prev_stop and src[i-1] > prev_stop:
                ut_stop[i] = max(prev_stop, src[i] - nLoss[i])
            elif src[i] < prev_stop and src[i-1] < prev_stop:
                ut_stop[i] = min(prev_stop, src[i] + nLoss[i])
            elif src[i] > prev_stop:
                ut_stop[i] = src[i] - nLoss[i]
            else:
                ut_stop[i] = src[i] + nLoss[i]

    return pd.Series(ut_stop, index=df.index, name="ut_stop")

def ut_bot_long(df: pd.DataFrame, atr_period: int, key_value: float) -> pd.Series:
    """
    Mengembalikan kondisi utLong (src > utStop).
    """
    ut_stop = ut_bot(df, atr_period, key_value)
    return df['close'] > ut_stop

def sma(series: pd.Series, period: int) -> pd.Series:
    """
    Simple Moving Average.
    """
    return series.rolling(window=period).mean()

def rs50(df_saham: pd.DataFrame, df_ihsg: pd.DataFrame, period: int) -> pd.Series:
    """
    Menghitung RS50 (Relative Strength vs IHSG).
    Melakukan inner join berdasarkan index tanggal.
    """
    # Gunakan inner join untuk menyelaraskan bar saham dengan bar IHSG
    df_join = df_saham[['close']].join(df_ihsg[['close']], how='inner', lsuffix='_saham', rsuffix='_ihsg')

    # Rasio = close_saham / close_ihsg
    ratio = df_join['close_saham'] / df_join['close_ihsg']

    # rs_score = ((ratio / SMA(ratio, 50)) - 1) * 100
    ratio_sma = sma(ratio, period)
    rs_score = ((ratio / ratio_sma) - 1) * 100

    # Return disesuaikan kembali dengan index df_saham (jika ada yang hilang akan jadi NaN)
    return rs_score.reindex(df_saham.index)

def roc(series: pd.Series, period: int) -> pd.Series:
    """
    Rate of Change.
    (close - close[period]) / close[period] * 100
    """
    shifted = series.shift(period)
    # Hindari division by zero
    shifted = shifted.replace(0, np.nan)
    return (series - shifted) / shifted * 100

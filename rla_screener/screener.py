import pandas as pd
import numpy as np
from typing import Dict, Any

from .config import CONFIG
from .indicators import ut_bot_long, ut_bot, rs50, roc, sma

def run_screener(data: Dict[str, pd.DataFrame], ihsg: pd.DataFrame) -> tuple[pd.DataFrame, bool, str, pd.Timestamp]:
    """
    Menjalankan screener pada semua ticker yang tersedia.
    Return: (results_df, is_ihsg_ok, ihsg_close, signal_date)
    """
    sb = CONFIG['signal_bar']
    min_bars = CONFIG['min_bars']

    results = []

    # 1. Evaluasi IHSG (Index Gate)
    if ihsg.empty or len(ihsg) < min_bars:
        return pd.DataFrame(), False, "N/A", pd.Timestamp.now()

    ihsg_sma20 = sma(ihsg['close'], CONFIG['sma_ihsg_period'])
    ihsg_close_sb = ihsg['close'].iloc[sb]
    ihsg_sma20_sb = ihsg_sma20.iloc[sb]
    idx_ok = ihsg_close_sb > ihsg_sma20_sb

    signal_date = ihsg.index[sb]

    for ticker, df in data.items():
        if len(df) < min_bars:
            results.append({'ticker': ticker, 'gagal_di': 99})
            continue

        # Periksa apakah signal date ada di data saham. Jika tidak, data kurang sinkron.
        # Atau gunakan inner join seperti pada RS50 untuk menyelaraskan indeks.
        # Agar konsisten dengan evaluasi `iloc[-2]`, kita asumsikan bar terakhir adalah bar hari ini.
        # Sinyal dievaluasi di `iloc[-2]`.

        try:
            # 2. UT Bot
            ut_stop = ut_bot(df, CONFIG['atr_period'], CONFIG['key_value'])
            ut_long = df['close'] > ut_stop
            ut_long_sb = ut_long.iloc[sb]
            ut_stop_sb = ut_stop.iloc[sb]

            # 3. RS50
            # Gunakan inner join terlebih dahulu untuk mengecek jumlah bar
            df_join = df[['close']].join(ihsg[['close']], how='inner', lsuffix='_saham', rsuffix='_ihsg')
            if len(df_join) < CONFIG['rs50_min_bars']:
                results.append({'ticker': ticker, 'gagal_di': 99})
                continue

            rs50_series = rs50(df, ihsg, CONFIG['rs50_period'])
            # Jika saham baru IPO atau suspend lama, bisa jadi rs50_series terlalu pendek
            # Perlu dicek apakah nilai pada signal_bar valid
            rs_score_sb = rs50_series.iloc[sb]
            rs_ok = rs_score_sb > 0 if not pd.isna(rs_score_sb) else False

            # 4. Volume
            vol_sma20 = sma(df['volume'], CONFIG['volume_period'])
            close_prev = df['close'].shift(1)
            vol_ok_series = (df['volume'] > vol_sma20) & (df['close'] > close_prev)
            vol_ok_sb = vol_ok_series.iloc[sb]

            # 5. Likuiditas
            typical = (df['high'] + df['low'] + df['close']) / 3
            avg_val_series = sma(typical * df['volume'], CONFIG['volume_period'])
            avg_val_sb = avg_val_series.iloc[sb]
            liq_ok = avg_val_sb >= CONFIG['liquidity_min'] if not pd.isna(avg_val_sb) else False

            # 6. Roc20 & Saham Tidur (Filter Tambahan)
            roc20_series = roc(df['close'], CONFIG['roc_period'])
            roc20_sb = roc20_series.iloc[sb]
            not_late = roc20_sb < CONFIG['roc_max'] if not pd.isna(roc20_sb) else False

            # not_dead
            nd_period = CONFIG['not_dead_period']
            highest_nd = df['high'].rolling(nd_period).max()
            lowest_nd = df['low'].rolling(nd_period).min()
            not_dead_sb = (df['close'].iloc[sb] >= CONFIG['not_dead_min_price']) and (highest_nd.iloc[sb] != lowest_nd.iloc[sb])

            # 7. Evaluasi Gagal Di
            gagal_di = 0
            if not idx_ok:
                gagal_di = 1
            elif not ut_long_sb:
                gagal_di = 2
            elif not rs_ok:
                gagal_di = 3
            elif not vol_ok_sb:
                gagal_di = 4
            elif not liq_ok:
                gagal_di = 5
            elif not not_late:
                gagal_di = 6
            elif not not_dead_sb:
                gagal_di = 7

            entry = df['close'].iloc[sb]
            sl = ut_stop_sb
            risk = entry - sl

            tp1 = np.nan
            tp2 = np.nan
            r_pct = np.nan

            if gagal_di == 0:
                if risk > 0:
                    tp1 = entry + risk * 1.5
                    tp2 = entry + risk * 2.5
                    r_pct = risk / entry * 100
                else:
                    gagal_di = 8 # INVALID_RISK

            results.append({
                'ticker': ticker,
                'close': entry,
                'rs50': rs_score_sb,
                'roc20': roc20_sb,
                'likuiditas': avg_val_sb,
                'entry': entry,
                'sl': sl,
                'tp1': tp1,
                'tp2': tp2,
                'r_pct': r_pct,
                'gagal_di': gagal_di
            })

        except Exception as e:
            print(f"Error memproses filter untuk {ticker}: {e}")
            results.append({'ticker': ticker, 'gagal_di': 99})

    res_df = pd.DataFrame(results)
    return res_df, idx_ok, f"{ihsg_close_sb:,.0f} vs MA20 {ihsg_sma20_sb:,.0f}", signal_date

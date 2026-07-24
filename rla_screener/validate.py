import os
import sys

# Ensure rla_screener is in path so we can import modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rla_screener.data import fetch_data, fetch_ihsg
from rla_screener.indicators import atr_rma, ut_bot, ut_bot_long, rs50, roc
from rla_screener.config import CONFIG
import pandas as pd
from tabulate import tabulate

def validate():
    print("Memulai validasi silang (Cross-Validation) dengan TradingView LITE v5...")
    tickers = ["BBCA", "BBRI", "ANTM"]
    data = fetch_data(tickers, period="1y", min_bars=220)
    ihsg = fetch_ihsg(period="1y", min_bars=220)

    if ihsg.empty:
        print("Data IHSG tidak tersedia untuk validasi.")
        return

    for ticker in tickers:
        print(f"\n{'='*20} Validasi {ticker} {'='*20}")
        if ticker not in data:
            print(f"Data {ticker} tidak cukup/tersedia.")
            continue

        df = data[ticker]

        # Hitung ulang indikator untuk dicetak
        df_val = pd.DataFrame(index=df.index)
        df_val['close'] = df['close']
        df_val['atr'] = atr_rma(df, CONFIG['atr_period'])
        df_val['ut_stop'] = ut_bot(df, CONFIG['atr_period'], CONFIG['key_value'])
        df_val['ut_long'] = ut_bot_long(df, CONFIG['atr_period'], CONFIG['key_value'])
        df_val['rs50'] = rs50(df, ihsg, CONFIG['rs50_period'])
        df_val['roc20'] = roc(df['close'], CONFIG['roc_period'])

        # Ambil 30 bar terakhir
        last_30 = df_val.tail(30).copy()

        # Formatting untuk tampilan tabel
        last_30_display = last_30.copy()
        last_30_display.index = last_30_display.index.strftime('%Y-%m-%d')
        last_30_display['close'] = last_30_display['close'].apply(lambda x: f"{x:.0f}")
        last_30_display['atr'] = last_30_display['atr'].apply(lambda x: f"{x:.2f}")
        last_30_display['ut_stop'] = last_30_display['ut_stop'].apply(lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A")
        last_30_display['ut_long'] = last_30_display['ut_long'].apply(lambda x: "True" if x else "False")
        last_30_display['rs50'] = last_30_display['rs50'].apply(lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A")
        last_30_display['roc20'] = last_30_display['roc20'].apply(lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A")

        last_30_display.reset_index(inplace=True)
        last_30_display.rename(columns={'Date': 'date', 'index': 'date'}, inplace=True)

        print(tabulate(last_30_display, headers='keys', tablefmt='psql', showindex=False))

if __name__ == "__main__":
    validate()

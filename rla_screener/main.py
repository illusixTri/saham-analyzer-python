import os
import sys

# Ensure module can be imported if run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rla_screener.data import load_universe, fetch_data, fetch_ihsg
from rla_screener.screener import run_screener
from rla_screener.report import generate_report

def main():
    try:
        # Load Universe
        universe_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tickers.csv")
        tickers = load_universe(universe_path)
    except Exception as e:
        print(f"Error memuat universe: {e}")
        sys.exit(1)

    print(f"Memuat {len(tickers)} ticker dari universe...")

    # Fetch Data Saham
    data = fetch_data(tickers, period="1y", min_bars=220)

    # Fetch Data IHSG
    ihsg = fetch_ihsg(period="1y", min_bars=220)

    # Run Screener
    res_df, idx_ok, ihsg_info, signal_date = run_screener(data, ihsg)

    # Report
    generate_report(res_df, idx_ok, ihsg_info, signal_date, len(tickers))

if __name__ == "__main__":
    main()

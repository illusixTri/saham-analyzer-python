import os
import pandas as pd
import yfinance as yf
from datetime import datetime
import pytz

def load_universe(path: str = "tickers.csv") -> list[str]:
    """
    Membaca daftar ticker dari file CSV.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File universe {path} tidak ditemukan. Harap buat file tersebut.")
    df = pd.read_csv(path)
    if 'ticker' not in df.columns:
        raise ValueError(f"Kolom 'ticker' tidak ditemukan di {path}.")

    tickers = df['ticker'].dropna().astype(str).str.strip().tolist()
    return tickers

def _process_df(df: pd.DataFrame, min_bars: int) -> pd.DataFrame:
    if df.empty or len(df) < min_bars:
        return pd.DataFrame()

    # Flatten MultiIndex jika ada (biasanya terjadi saat yf.download single ticker dengan columns MultiIndex level harga)
    if isinstance(df.columns, pd.MultiIndex):
        # Ambil nama level terbawah jika yfinance memberikan MultiIndex (misal pada yfinance versi baru)
        df.columns = df.columns.get_level_values(0)

    df.columns = df.columns.str.lower()

    # Drop rows where all of OHLC are NaN
    df = df.dropna(subset=['open', 'high', 'low', 'close'], how='all')

    if len(df) < min_bars:
        return pd.DataFrame()

    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC').tz_convert('Asia/Jakarta')
    else:
        df.index = df.index.tz_convert('Asia/Jakarta')

    df = df.sort_index(ascending=True)
    df = df[~df.index.duplicated(keep='first')]

    return df

def fetch_data(tickers: list[str], period: str = "1y", min_bars: int = 220) -> dict[str, pd.DataFrame]:
    """
    Mengambil data saham batch dan menyimpannya di cache.
    """
    today_str = datetime.now(pytz.timezone('Asia/Jakarta')).strftime("%Y-%m-%d")
    cache_dir = "rla_screener/cache"
    os.makedirs(cache_dir, exist_ok=True)

    result = {}
    to_download = []

    # Cek cache
    for ticker in tickers:
        cache_path = os.path.join(cache_dir, f"{ticker}_{today_str}.parquet")
        if os.path.exists(cache_path):
            try:
                df = pd.read_parquet(cache_path)
                if len(df) >= min_bars:
                    result[ticker] = df
                else:
                    to_download.append(ticker)
            except Exception as e:
                print(f"Error baca cache {ticker}: {e}")
                to_download.append(ticker)
        else:
            to_download.append(ticker)

    if not to_download:
        return result

    print(f"Mengunduh {len(to_download)} ticker dari yfinance...")
    yf_tickers = [f"{t}.JK" for t in to_download]

    try:
        # Download batch
        # group_by='ticker' output multiindex columns (Ticker, Price)
        dl = yf.download(yf_tickers, period=period, group_by="ticker", auto_adjust=True, progress=False)

        for i, ticker in enumerate(to_download):
            try:
                if len(to_download) == 1:
                    df = dl.copy()
                else:
                    df = dl[yf_tickers[i]].copy()

                df = _process_df(df, min_bars)
                if not df.empty:
                    cache_path = os.path.join(cache_dir, f"{ticker}_{today_str}.parquet")
                    df.to_parquet(cache_path)
                    result[ticker] = df
            except Exception as e:
                print(f"Gagal memproses data {ticker}: {e}")
    except Exception as e:
        print(f"Gagal download batch: {e}")

    return result

def fetch_ihsg(period: str = "1y", min_bars: int = 220) -> pd.DataFrame:
    """
    Mengambil data IHSG secara terpisah.
    """
    today_str = datetime.now(pytz.timezone('Asia/Jakarta')).strftime("%Y-%m-%d")
    cache_dir = "rla_screener/cache"
    os.makedirs(cache_dir, exist_ok=True)

    cache_path = os.path.join(cache_dir, f"IHSG_{today_str}.parquet")
    if os.path.exists(cache_path):
        try:
            return pd.read_parquet(cache_path)
        except Exception:
            pass

    print("Mengunduh data IHSG...")
    try:
        dl = yf.download("^JKSE", period=period, auto_adjust=True, progress=False)
        df = _process_df(dl, min_bars)
        if not df.empty:
            df.to_parquet(cache_path)
            return df
    except Exception as e:
        print(f"Gagal memproses data IHSG: {e}")

    return pd.DataFrame()

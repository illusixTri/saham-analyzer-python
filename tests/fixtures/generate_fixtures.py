import os
import pandas as pd
import numpy as np

def generate_synthetic_data(num_days=30, suspend_days=None, gap_days=None, invalid_price_days=None, stock_split_days=None):
    """
    Generate synthetic OHLCV dataframe.
    """
    dates = pd.date_range(start="2023-01-01", periods=num_days, freq="B").tz_localize("Asia/Jakarta")

    # We will just drop dates for gap_days
    if gap_days is not None and not gap_days.empty:
        dates = dates.drop(gap_days)

    df = pd.DataFrame(index=dates)
    df.index.name = "date"

    # Basic data (random walk to prevent large pct_change in normal data)
    start_price = np.random.uniform(1000, 2000)
    returns = np.random.normal(0, 0.02, size=len(df))
    prices = start_price * np.exp(returns.cumsum())

    df["close"] = prices
    df["open"] = df["close"] * np.random.uniform(0.99, 1.01, size=len(df))

    # Make sure high is highest and low is lowest
    max_po = np.maximum(df["open"], df["close"])
    min_po = np.minimum(df["open"], df["close"])
    df["high"] = max_po * np.random.uniform(1.001, 1.05, size=len(df))
    df["low"] = min_po * np.random.uniform(0.95, 0.999, size=len(df))

    df["volume"] = np.random.randint(1000, 100000, size=len(df))
    df["value"] = df["volume"] * df["close"]
    df["frequency"] = np.random.randint(10, 100, size=len(df))

    if suspend_days:
        for d in suspend_days:
            if d in df.index:
                price = df.loc[d, "open"]
                df.loc[d, "high"] = price
                df.loc[d, "low"] = price
                df.loc[d, "close"] = price
                df.loc[d, "volume"] = 0

    if invalid_price_days:
        for d, reason in invalid_price_days:
            if d in df.index:
                if reason == "nan":
                    df.loc[d, "close"] = np.nan
                elif reason == "zero":
                    df.loc[d, "open"] = 0
                elif reason == "high_low":
                    df.loc[d, "high"] = df.loc[d, "low"] - 10
                elif reason == "close_out":
                    df.loc[d, "close"] = df.loc[d, "high"] + 10

    if stock_split_days:
        for d in stock_split_days:
            if d in df.index:
                # Force a drop of > 40%
                idx = df.index.get_loc(d)
                if idx > 0:
                    prev_close = df.iloc[idx - 1]["close"]
                    new_price = prev_close * 0.4 # dropped 60%
                    # We need to adjust all subsequent prices so they don't bounce back up,
                    # creating another false >40% split in the next day
                    df.iloc[idx:, df.columns.get_loc("open")] *= 0.4
                    df.iloc[idx:, df.columns.get_loc("high")] *= 0.4
                    df.iloc[idx:, df.columns.get_loc("low")] *= 0.4
                    df.iloc[idx:, df.columns.get_loc("close")] *= 0.4

    return df


def main():
    os.makedirs("tests/fixtures", exist_ok=True)

    # 1. Normal data
    df_normal = generate_synthetic_data(num_days=30)
    df_normal.to_parquet("tests/fixtures/normal.parquet")

    # 2. Suspend data
    suspend_dates = [df_normal.index[5], df_normal.index[6]]
    df_suspend = generate_synthetic_data(num_days=30, suspend_days=suspend_dates)
    df_suspend.to_parquet("tests/fixtures/suspend.parquet")

    # 3. Gap data (Holiday)
    # E.g. long holiday
    all_dates = pd.date_range(start="2023-01-01", periods=30, freq="B").tz_localize("Asia/Jakarta")
    gap_dates = all_dates[10:15]
    df_gap = generate_synthetic_data(num_days=30, gap_days=gap_dates)
    df_gap.to_parquet("tests/fixtures/gap.parquet")

    # 4. Invalid data
    invalid = [
        (all_dates[2], "nan"),
        (all_dates[3], "zero"),
        (all_dates[4], "high_low"),
        (all_dates[5], "close_out")
    ]
    df_invalid = generate_synthetic_data(num_days=30, invalid_price_days=invalid)
    df_invalid.to_parquet("tests/fixtures/invalid.parquet")

    # 5. Split data
    df_split = generate_synthetic_data(num_days=30, stock_split_days=[all_dates[15]])
    df_split.to_parquet("tests/fixtures/split.parquet")

    # 6. Duplicate index data
    df_dup = generate_synthetic_data(num_days=10)
    df_dup = pd.concat([df_dup, df_dup.iloc[[-1]]])
    df_dup.to_parquet("tests/fixtures/duplicate.parquet")

    # Generate mock JKSE benchmark for calendar
    df_jkse = generate_synthetic_data(num_days=100)
    # Just save the df, calendar uses yf.Ticker, we will mock the return value in tests
    df_jkse.to_parquet("tests/fixtures/jkse.parquet")

if __name__ == "__main__":
    main()

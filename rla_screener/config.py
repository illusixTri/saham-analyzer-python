"""
Configuration for RLA Hybrid Screener.
"""

CONFIG = {
    # Indicator Parameters
    "atr_period": 10,
    "key_value": 3.0,
    "volume_period": 20,
    "sma_ihsg_period": 20,
    "rs50_period": 50,
    "roc_period": 20,
    "roc_max": 25.0,  # roc20 < 25
    "liquidity_min": 10_000_000_000,  # Rp 10 Miliar
    "min_bars": 220,  # Untuk SMA50 + ROC20 + warmup

    # Screener Rules
    "signal_bar": -2,
    "not_dead_period": 20,
    "not_dead_min_price": 50,
    "rs50_min_bars": 60,
}

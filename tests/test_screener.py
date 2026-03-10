# tests/test_screener.py
import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
import screener

def _make_ohlcv(close_prices: list[float]) -> pd.DataFrame:
    """Helper: build minimal OHLCV DataFrame."""
    return pd.DataFrame({
        "timestamp": range(len(close_prices)),
        "open":   close_prices,
        "high":   [p * 1.01 for p in close_prices],
        "low":    [p * 0.99 for p in close_prices],
        "close":  close_prices,
        "volume": [1000.0] * len(close_prices),
    })

def test_score_momentum_high_for_rising_price():
    # 20 candles trending up strongly
    prices = [100 + i * 2 for i in range(20)]
    df = _make_ohlcv(prices)
    score = screener.score_momentum(df)
    assert score > 0.5

def test_score_momentum_low_for_flat_price():
    prices = [100.0] * 20
    df = _make_ohlcv(prices)
    score = screener.score_momentum(df)
    assert score <= 0.5

def test_get_opportunities_returns_list():
    mock_exchange = MagicMock()
    with patch("screener.df_mod.get_top_symbols_by_volume", return_value=["BTC/USDT","ETH/USDT"]):
        with patch("screener.df_mod.get_ohlcv", return_value=_make_ohlcv([100+i for i in range(50)])):
            with patch("screener.df_mod.get_fear_greed_index", return_value=55):
                result = screener.get_opportunities(mock_exchange)
    assert isinstance(result, list)

def test_get_opportunities_falls_back_on_error():
    mock_exchange = MagicMock()
    with patch("screener.df_mod.get_top_symbols_by_volume", side_effect=Exception("API down")):
        result = screener.get_opportunities(mock_exchange)
    assert result == list(screener.config.SCREENER_FALLBACK)

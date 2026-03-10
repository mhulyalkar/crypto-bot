# tests/test_data_fetcher.py
import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
import data_fetcher as df

def test_get_ohlcv_returns_dataframe():
    mock_exchange = MagicMock()
    mock_exchange.fetch_ohlcv.return_value = [
        [1700000000000, 40000, 41000, 39000, 40500, 100],
        [1700001800000, 40500, 41500, 40000, 41000, 120],
    ]
    result = df.get_ohlcv(mock_exchange, "BTC/USDT", "30m", limit=2)
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert len(result) == 2

def test_get_top_symbols_by_volume_returns_list():
    mock_exchange = MagicMock()
    mock_exchange.fetch_tickers.return_value = {
        "BTC/USDT": {"quoteVolume": 5000000, "symbol": "BTC/USDT"},
        "ETH/USDT": {"quoteVolume": 3000000, "symbol": "ETH/USDT"},
        "XRP/USDT": {"quoteVolume": 1000000, "symbol": "XRP/USDT"},
    }
    result = df.get_top_symbols_by_volume(mock_exchange, n=2)
    assert isinstance(result, list)
    assert len(result) == 2
    assert result[0] == "BTC/USDT"   # highest volume first

def test_get_fear_greed_returns_int():
    with patch("requests.get") as mock_get:
        mock_get.return_value.json.return_value = {
            "data": [{"value": "42", "value_classification": "Fear"}]
        }
        result = df.get_fear_greed_index()
        assert isinstance(result, int)
        assert 0 <= result <= 100

def test_get_fear_greed_returns_50_on_error():
    with patch("requests.get", side_effect=Exception("network error")):
        result = df.get_fear_greed_index()
        assert result == 50   # neutral fallback

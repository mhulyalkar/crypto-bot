# tests/test_trader.py
import pytest
from unittest.mock import MagicMock, patch
import trader

def test_paper_buy_does_not_call_exchange():
    exchange = MagicMock()
    result = trader.buy(exchange, "BTC/USDT", usdt_amount=100, price=40000, paper=True)
    exchange.create_order.assert_not_called()
    assert result["symbol"] == "BTC/USDT"
    assert result["side"] == "buy"
    assert result["paper"] is True

def test_paper_sell_does_not_call_exchange():
    exchange = MagicMock()
    result = trader.sell(exchange, "BTC/USDT", qty=0.0025, price=40000, paper=True)
    exchange.create_order.assert_not_called()
    assert result["side"] == "sell"
    assert result["paper"] is True

def test_live_buy_calls_exchange_create_order():
    exchange = MagicMock()
    exchange.create_order.return_value = {"id": "abc123", "status": "filled"}
    result = trader.buy(exchange, "ETH/USDT", usdt_amount=200, price=2000, paper=False)
    exchange.create_order.assert_called_once()
    call_args = exchange.create_order.call_args
    assert call_args[0][0] == "ETH/USDT"
    assert call_args[0][1] == "market"
    assert call_args[0][2] == "buy"

def test_buy_returns_none_on_exchange_error():
    exchange = MagicMock()
    exchange.create_order.side_effect = Exception("insufficient funds")
    result = trader.buy(exchange, "BTC/USDT", usdt_amount=100, price=40000, paper=False)
    assert result is None

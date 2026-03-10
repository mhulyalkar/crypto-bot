"""
Fetches market data via ccxt and external APIs.
"""
import logging
import requests
import pandas as pd
import ccxt

import config

log = logging.getLogger(__name__)

FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=1"


def make_exchange() -> ccxt.Exchange:
    """Create and return a configured ccxt Coinbase exchange instance."""
    exchange = ccxt.coinbase({
        "apiKey":    config.API_KEY,
        "secret":    config.API_SECRET,
        "enableRateLimit": True,
    })
    return exchange


def get_ohlcv(exchange: ccxt.Exchange, symbol: str, timeframe: str, limit: int = 200) -> pd.DataFrame:
    """Fetch OHLCV candles and return as DataFrame."""
    raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df


def get_top_symbols_by_volume(exchange: ccxt.Exchange, n: int = 100) -> list[str]:
    """Return top-n USDT pairs sorted by 24h quote volume descending."""
    tickers = exchange.fetch_tickers()
    usdt_pairs = {
        sym: t for sym, t in tickers.items()
        if sym.endswith("/USDT") and t.get("quoteVolume")
    }
    sorted_pairs = sorted(usdt_pairs.items(), key=lambda x: x[1]["quoteVolume"], reverse=True)
    return [sym for sym, _ in sorted_pairs[:n]]


def get_fear_greed_index() -> int:
    """Fetch the Crypto Fear & Greed Index (0=Extreme Fear, 100=Extreme Greed). Returns 50 on error."""
    try:
        resp = requests.get(FEAR_GREED_URL, timeout=5)
        return int(resp.json()["data"][0]["value"])
    except Exception as e:
        log.warning(f"Fear & Greed fetch failed: {e}")
        return 50

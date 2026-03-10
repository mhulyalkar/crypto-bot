"""
Order execution layer.

In paper mode: logs orders without touching the exchange.
In live mode: places market orders via ccxt.
"""
import logging
from datetime import datetime

import config

log = logging.getLogger(__name__)
trades_log = logging.getLogger("trades")


def buy(exchange, symbol: str, usdt_amount: float, price: float, paper: bool = None) -> dict | None:
    """
    Place a market buy order for `usdt_amount` USDT worth of `symbol`.
    Returns order dict, or None on failure.
    """
    if paper is None:
        paper = config.PAPER_TRADING

    qty = usdt_amount / price
    order = {
        "timestamp": datetime.utcnow().isoformat(),
        "symbol":    symbol,
        "side":      "buy",
        "qty":       qty,
        "price":     price,
        "usdt":      usdt_amount,
        "paper":     paper,
    }

    if paper:
        log.info(f"[PAPER BUY]  {symbol} qty={qty:.6f} @ ${price:,.2f}  (${usdt_amount:.2f})")
        trades_log.info(f"PAPER BUY  {symbol} qty={qty:.6f} price={price} usdt={usdt_amount}")
        return order

    try:
        result = exchange.create_order(symbol, "market", "buy", qty)
        order.update(result)
        log.info(f"[LIVE BUY]   {symbol} qty={qty:.6f} @ ${price:,.2f}  (${usdt_amount:.2f})")
        trades_log.info(f"LIVE BUY   {symbol} qty={qty:.6f} price={price} usdt={usdt_amount}")
        return order
    except Exception as e:
        log.error(f"[Trader] BUY failed for {symbol}: {e}")
        return None


def sell(exchange, symbol: str, qty: float, price: float, paper: bool = None) -> dict | None:
    """
    Place a market sell order for `qty` units of `symbol`.
    Returns order dict, or None on failure.
    """
    if paper is None:
        paper = config.PAPER_TRADING

    usdt_value = qty * price
    order = {
        "timestamp": datetime.utcnow().isoformat(),
        "symbol":    symbol,
        "side":      "sell",
        "qty":       qty,
        "price":     price,
        "usdt":      usdt_value,
        "paper":     paper,
    }

    if paper:
        log.info(f"[PAPER SELL] {symbol} qty={qty:.6f} @ ${price:,.2f}  (${usdt_value:.2f})")
        trades_log.info(f"PAPER SELL {symbol} qty={qty:.6f} price={price} usdt={usdt_value}")
        return order

    try:
        result = exchange.create_order(symbol, "market", "sell", qty)
        order.update(result)
        log.info(f"[LIVE SELL]  {symbol} qty={qty:.6f} @ ${price:,.2f}  (${usdt_value:.2f})")
        trades_log.info(f"LIVE SELL  {symbol} qty={qty:.6f} price={price} usdt={usdt_value}")
        return order
    except Exception as e:
        log.error(f"[Trader] SELL failed for {symbol}: {e}")
        return None

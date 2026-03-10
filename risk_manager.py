"""
Risk management: Kelly position sizing, stop-loss/take-profit checks,
and daily loss circuit breaker.
"""
import logging
import config

log = logging.getLogger(__name__)


def kelly_position_size(portfolio: float, confidence: float) -> float:
    """
    Kelly-inspired position size.
    Scales linearly from 0 at MIN_CONFIDENCE to MAX_POSITION_PCT at confidence=1.
    Capped at MAX_POSITION_PCT of portfolio.
    """
    if confidence < config.MIN_CONFIDENCE:
        return 0.0
    fraction = (confidence - config.MIN_CONFIDENCE) / (1.0 - config.MIN_CONFIDENCE)
    size = portfolio * config.MAX_POSITION_PCT * fraction
    return min(size, portfolio * config.MAX_POSITION_PCT)


def check_stop_loss(entry: float, current: float) -> bool:
    """Return True if current price has dropped >= STOP_LOSS_PCT from entry."""
    return (current - entry) / entry <= -config.STOP_LOSS_PCT


def check_take_profit(entry: float, current: float) -> bool:
    """Return True if current price has risen >= TAKE_PROFIT_PCT from entry."""
    return (current - entry) / entry >= config.TAKE_PROFIT_PCT


class RiskState:
    """Tracks intraday P&L for the circuit breaker."""

    def __init__(self, starting_portfolio: float):
        self.starting_portfolio = starting_portfolio
        self.daily_loss = 0.0

    def record_loss(self, amount: float) -> None:
        self.daily_loss += amount
        log.info(f"[Risk] Daily loss: ${self.daily_loss:.2f}")

    def record_gain(self, amount: float) -> None:
        self.daily_loss = max(0.0, self.daily_loss - amount)

    def is_circuit_breaker_triggered(self) -> bool:
        limit = self.starting_portfolio * config.DAILY_LOSS_LIMIT_PCT
        triggered = self.daily_loss >= limit
        if triggered:
            log.warning(f"[Risk] Circuit breaker triggered! Loss ${self.daily_loss:.2f} >= limit ${limit:.2f}")
        return triggered

    def reset_daily(self) -> None:
        self.daily_loss = 0.0
        log.info("[Risk] Daily loss counter reset")

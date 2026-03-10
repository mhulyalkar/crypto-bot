"""
Main trading loop.

Flow every RUN_INTERVAL_MIN:
  1. Check daily loss circuit breaker
  2. Run screener to get top N symbols
  3. For each symbol:
     a. Check stop-loss / take-profit on open positions
     b. Run predictor → signal + confidence
     c. BUY if signal=1 and confidence >= MIN_CONFIDENCE and room for new position
     d. SELL if signal=-1 and position held
  4. Log portfolio summary
"""
import time
import signal
import logging
from datetime import datetime, date
import schedule

import config
import alerting
import data_fetcher as df_mod
import screener as screener_mod
import predictor as pred_mod
import risk_manager as rm_mod
import trader as trader_mod

alerting.setup_logging()
log = logging.getLogger(__name__)

# ── State ──────────────────────────────────────────────────────────────────────
_exchange  = df_mod.make_exchange()
_predictor = pred_mod.Predictor()
_risk      = rm_mod.RiskState(starting_portfolio=config.STARTING_CAPITAL)
_portfolio = config.STARTING_CAPITAL       # USDT balance (paper)
_positions: dict[str, dict] = {}           # symbol → {qty, entry_price}
_last_trained: date | None = None

_running = True


def handle_shutdown(sig, frame):
    global _running
    log.info("Shutdown signal received. Exiting after current cycle.")
    _running = False


signal.signal(signal.SIGINT,  handle_shutdown)
signal.signal(signal.SIGTERM, handle_shutdown)


# ── Helpers ────────────────────────────────────────────────────────────────────

def maybe_retrain() -> None:
    global _last_trained
    today = date.today()
    if _last_trained is None or (today - _last_trained).days >= config.RETRAIN_INTERVAL_DAYS:
        log.info("[Main] Retraining model...")
        symbols = screener_mod.get_opportunities(_exchange)
        dfs = []
        for sym in symbols:
            try:
                df = df_mod.get_ohlcv(_exchange, sym, config.TIMEFRAME,
                                      limit=config.LOOKBACK_DAYS * 48)
                dfs.append(df)
            except Exception as e:
                log.warning(f"[Main] Couldn't fetch training data for {sym}: {e}")
        if dfs:
            _predictor.train(dfs)
            _predictor.save()
            _last_trained = today


def check_exits(current_prices: dict[str, float]) -> None:
    global _portfolio
    to_close = []
    for sym, pos in _positions.items():
        price = current_prices.get(sym)
        if price is None:
            continue
        if rm_mod.check_stop_loss(pos["entry_price"], price):
            log.warning(f"[Main] Stop-loss hit: {sym}")
            to_close.append((sym, pos, price, "stop-loss"))
        elif rm_mod.check_take_profit(pos["entry_price"], price):
            log.info(f"[Main] Take-profit hit: {sym}")
            to_close.append((sym, pos, price, "take-profit"))

    for sym, pos, price, reason in to_close:
        order = trader_mod.sell(_exchange, sym, pos["qty"], price)
        if order:
            pnl = (price - pos["entry_price"]) * pos["qty"]
            if pnl < 0:
                _risk.record_loss(abs(pnl))
            else:
                _risk.record_gain(pnl)
            _portfolio += order["usdt"]
            del _positions[sym]
            alerting.send_alert(f"{reason.upper()}: {sym}", f"PnL: ${pnl:.2f}")


def run_cycle() -> None:
    global _portfolio

    log.info(f"{'='*60}")
    log.info(f"[Main] Cycle start | Portfolio: ${_portfolio:.2f} | Positions: {len(_positions)}")

    # Circuit breaker
    if _risk.is_circuit_breaker_triggered():
        log.warning("[Main] Circuit breaker active — skipping cycle")
        return

    # Retrain if needed
    maybe_retrain()

    if not _predictor._trained:
        log.warning("[Main] Model not yet trained — paper mode only, skipping orders")
        return

    # Screen for opportunities
    symbols = screener_mod.get_opportunities(_exchange)

    # Fetch current prices
    current_prices: dict[str, float] = {}
    for sym in set(symbols) | set(_positions.keys()):
        try:
            df = df_mod.get_ohlcv(_exchange, sym, config.TIMEFRAME, limit=5)
            current_prices[sym] = float(df["close"].iloc[-1])
        except Exception as e:
            log.warning(f"[Main] Price fetch failed for {sym}: {e}")

    # Check exits on open positions
    check_exits(current_prices)

    # Evaluate new entries
    for sym in symbols:
        if sym in _positions:
            continue   # already holding
        if len(_positions) >= config.MAX_POSITIONS:
            break

        price = current_prices.get(sym)
        if not price:
            continue

        try:
            df = df_mod.get_ohlcv(_exchange, sym, config.TIMEFRAME, limit=200)
            signal, confidence = _predictor.predict(df)
        except Exception as e:
            log.warning(f"[Main] Predict failed for {sym}: {e}")
            continue

        if signal == 1 and confidence >= config.MIN_CONFIDENCE:
            size = rm_mod.kelly_position_size(_portfolio, confidence)
            if size < 1.0:
                continue   # too small to bother
            order = trader_mod.buy(_exchange, sym, usdt_amount=size, price=price)
            if order:
                _portfolio -= size
                _positions[sym] = {"qty": order["qty"], "entry_price": price}

        elif signal == -1 and sym in _positions:
            pos = _positions[sym]
            order = trader_mod.sell(_exchange, sym, qty=pos["qty"], price=price)
            if order:
                pnl = (price - pos["entry_price"]) * pos["qty"]
                if pnl < 0:
                    _risk.record_loss(abs(pnl))
                _portfolio += order["usdt"]
                del _positions[sym]

    log.info(f"[Main] Cycle end   | Portfolio: ${_portfolio:.2f} | Positions: {list(_positions.keys())}")


def reset_daily():
    _risk.reset_daily()
    log.info("[Main] New day — circuit breaker reset")


# ── Scheduler ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info(f"[Main] Crypto bot starting | Paper={config.PAPER_TRADING} | Interval={config.RUN_INTERVAL_MIN}m")
    alerting.send_alert("Bot Started", f"Paper={config.PAPER_TRADING}")

    schedule.every(config.RUN_INTERVAL_MIN).minutes.do(run_cycle)
    schedule.every().day.at("00:01").do(reset_daily)

    run_cycle()   # run immediately on start

    while _running:
        schedule.run_pending()
        time.sleep(10)

    log.info("[Main] Bot stopped cleanly.")

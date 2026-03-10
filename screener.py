"""
3-stage coin screener.

Stage 1: top SCREENER_UNIVERSE coins by 24h USDT volume
Stage 2: top SCREENER_CANDIDATES by momentum score
Stage 3: top SCREENER_TOP_N by final composite score
"""
import logging
import numpy as np
import pandas as pd

import config
import data_fetcher as df_mod

log = logging.getLogger(__name__)


def score_momentum(df: pd.DataFrame) -> float:
    """
    Momentum score [0, 1] based on recent price return and volume spike.
    Uses last 5 candles vs prior 15 candles.
    """
    if len(df) < 20:
        return 0.0
    recent_return = (df["close"].iloc[-1] - df["close"].iloc[-5]) / df["close"].iloc[-5]
    vol_ratio = df["volume"].iloc[-5:].mean() / (df["volume"].iloc[-20:-5].mean() + 1e-9)
    raw = recent_return * 0.6 + (vol_ratio - 1) * 0.4
    return float(np.clip((raw + 0.1) / 0.2, 0, 1))   # normalise roughly to [0,1]


def get_opportunities(exchange) -> list[str]:
    """
    Run the 3-stage screener and return up to SCREENER_TOP_N symbols.
    Falls back to config.SCREENER_FALLBACK on any error.
    """
    try:
        # Stage 1 — volume universe
        universe = df_mod.get_top_symbols_by_volume(exchange, n=config.SCREENER_UNIVERSE)
        log.info(f"[Screener] Stage 1: {len(universe)} symbols")

        fear_greed = df_mod.get_fear_greed_index()
        log.info(f"[Screener] Fear & Greed: {fear_greed}")

        # Stage 2 — momentum score
        momentum_scores: list[tuple[str, float]] = []
        for sym in universe:
            try:
                df = df_mod.get_ohlcv(exchange, sym, config.TIMEFRAME, limit=50)
                score = score_momentum(df)
                momentum_scores.append((sym, score))
            except Exception as e:
                log.debug(f"[Screener] Skipping {sym}: {e}")

        momentum_scores.sort(key=lambda x: x[1], reverse=True)
        stage2 = [sym for sym, _ in momentum_scores[:config.SCREENER_CANDIDATES]]
        log.info(f"[Screener] Stage 2: {len(stage2)} symbols")

        # Stage 3 — composite score (momentum + fear/greed alignment)
        fg_bonus = (fear_greed - 50) / 100   # positive in greed, negative in fear
        composite: list[tuple[str, float]] = []
        for sym, m_score in momentum_scores[:config.SCREENER_CANDIDATES]:
            final = m_score * 0.7 + (fg_bonus * m_score) * 0.3
            composite.append((sym, final))

        composite.sort(key=lambda x: x[1], reverse=True)
        top = [sym for sym, _ in composite[:config.SCREENER_TOP_N]]
        log.info(f"[Screener] Stage 3 top picks: {top}")
        return top

    except Exception as e:
        log.warning(f"[Screener] Failed ({e}), using fallback list")
        return list(config.SCREENER_FALLBACK)

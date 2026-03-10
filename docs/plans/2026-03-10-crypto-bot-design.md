# Crypto Trading Bot — Design

**Date:** 2026-03-10
**Status:** Approved

---

## Overview

A standalone 24/7 crypto trading bot targeting US traders on **Coinbase Advanced Trade**. Uses an ensemble ML model (RandomForest + XGBoost) with crypto-specific features to generate BUY/HOLD/SELL signals. Runs every 15-30 minutes, dynamically screens the top 100 coins by volume down to 10 candidates per cycle, and manages risk on a $1,000 starting portfolio.

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   main.py (scheduler)               │
│           runs every 15-30 min, 24/7                │
└────────┬────────────────────────────────────────────┘
         │
         ▼
┌─────────────────┐    ┌──────────────────────────────┐
│   screener.py   │───▶│  data_fetcher.py             │
│ scans top 100   │    │  Coinbase Adv. Trade API      │
│ coins by volume │    │  + Fear & Greed index (free)  │
│ returns top 10  │    │  + ccxt library               │
└────────┬────────┘    └──────────────────────────────┘
         │
         ▼
┌─────────────────┐
│  predictor.py   │
│  Ensemble ML:   │
│  RandomForest   │
│  + XGBoost      │
│  → BUY/HOLD/SELL│
└────────┬────────┘
         │
         ▼
┌─────────────────┐    ┌──────────────────────────────┐
│ risk_manager.py │    │  trader.py                   │
│ Kelly criterion │───▶│  places market/limit orders  │
│ position sizing │    │  via Coinbase API             │
│ stop-loss/TP    │    └──────────────────────────────┘
└─────────────────┘
         │
         ▼
┌─────────────────┐
│  alerting.py    │
│  trade logs +   │
│  optional email │
└─────────────────┘
```

**Tech stack:** Python 3.12, `ccxt`, `scikit-learn`, `xgboost`, `pandas`, `ta`, `schedule`, `requests`, `optuna`, `colorlog`, `pytz`

---

## Exchange

- **Coinbase Advanced Trade** (US-legal, high liquidity, excellent WebSocket API)
- All pairs traded against USDT
- Fees: ~0.4% taker → reduces with volume

---

## Screener

3-stage progressive filter runs at the start of each cycle:

| Stage | Input | Output | Method |
|---|---|---|---|
| 1 — Volume | All coins | Top 100 | 24h USDT volume via ccxt |
| 2 — Momentum | Top 100 | Top 30 | Price change % + volume spike vs 24h avg |
| 3 — ML Score | Top 30 | Top 10 | Ensemble model confidence score |

**Fallback:** if screener fails at any stage → use hardcoded list: BTC, ETH, SOL, BNB, XRP, ADA, DOGE, AVAX, LINK, DOT

---

## ML Model

### Features

| Category | Features |
|---|---|
| Technical | RSI(14), MACD, Bollinger Bands, EMA 9/21/50, ATR(14), OBV |
| Volume | Volume ratio vs 24h avg, buy/sell volume imbalance |
| Price action | Candle patterns, high/low range, price vs VWAP |
| Crypto-specific | Fear & Greed Index (0–100), BTC dominance % |
| Market structure | 1h, 4h, 1d trend alignment |

### Training

- **Historical data:** 90 days of 30-min OHLCV candles per coin (free via ccxt)
- **Labels:** price change over next 30 min → BUY (>+0.5%), SELL (<-0.5%), HOLD (otherwise)
- **Models:** RandomForest + XGBoost, soft-voted ensemble
- **Retraining:** automatic weekly retraining to stay current
- **Output:** signal (BUY/HOLD/SELL) + confidence score [0, 1]
- **Min confidence to trade:** 0.65

---

## Risk Management

| Rule | Value |
|---|---|
| Starting capital | $1,000 |
| Max position size | 20% of portfolio (~$200) |
| Position sizing method | Kelly Criterion scaled by model confidence |
| Stop-loss per trade | -2% |
| Take-profit per trade | +4% (2:1 risk/reward) |
| Max simultaneous positions | 5 |
| Daily loss circuit breaker | -5% of portfolio ($50) → bot pauses until next day |

---

## Error Handling

- API failures → exponential backoff, 3 retries, then skip cycle and log warning
- Screener failure → fall back to default coin list
- Model not yet trained → enforce paper trading mode, block real orders
- Unexpected exceptions → log full traceback, continue to next cycle

---

## Paper Trading

Default mode is **paper trading** (`PAPER_TRADING = True` in `config.py`). Full logic runs but no real orders are placed. Switch to live by setting `PAPER_TRADING = False` after validating performance.

---

## Project Structure

```
crypto_bot/
├── main.py              # scheduler, main loop (24/7)
├── config.py            # API keys, all tunable parameters
├── data_fetcher.py      # ccxt + Fear & Greed API calls
├── screener.py          # 3-stage coin screener
├── predictor.py         # ensemble ML model (train + predict)
├── risk_manager.py      # Kelly sizing, stop-loss/TP, circuit breaker
├── trader.py            # order execution via Coinbase API
├── alerting.py          # logging + optional email alerts
├── tuner.py             # Optuna hyperparameter optimization
├── requirements.txt
└── tests/
    ├── test_screener.py
    ├── test_predictor.py
    ├── test_risk_manager.py
    └── test_trader.py
```

---

## Configuration Parameters

```python
# Exchange
EXCHANGE         = "coinbaseadvanced"
PAPER_TRADING    = True

# Scheduler
RUN_INTERVAL_MIN = 15

# Screener
SCREENER_UNIVERSE    = 100   # coins to pull in stage 1
SCREENER_CANDIDATES  = 30    # pass stage 2 → stage 3
SCREENER_TOP_N       = 10    # final coins to trade per cycle

# ML
LOOKBACK_DAYS        = 90
RETRAIN_INTERVAL_DAYS = 7
MIN_CONFIDENCE       = 0.65

# Risk
STARTING_CAPITAL     = 1000.0
MAX_POSITION_PCT     = 0.20
STOP_LOSS_PCT        = 0.02
TAKE_PROFIT_PCT      = 0.04
MAX_POSITIONS        = 5
DAILY_LOSS_LIMIT_PCT = 0.05
```

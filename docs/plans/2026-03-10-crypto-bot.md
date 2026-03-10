# Crypto Trading Bot Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a standalone 24/7 crypto trading bot on Coinbase Advanced Trade that uses an ensemble ML model (RandomForest + XGBoost) with a dynamic screener to trade the top opportunities every 15 minutes on a $1,000 portfolio.

**Architecture:** `main.py` scheduler drives a cycle every 15 min: screener narrows ~100 coins to 10, predictor generates BUY/HOLD/SELL signals with confidence scores, risk_manager sizes positions via Kelly Criterion, trader executes orders. Paper trading mode is on by default.

**Tech Stack:** Python 3.12, ccxt, scikit-learn, xgboost, pandas, ta, schedule, requests, optuna, colorlog, pytz, pytest

---

## Task 1: Project scaffolding + config

**Files:**
- Create: `requirements.txt`
- Create: `config.py`
- Create: `tests/__init__.py`

**Step 1: Create requirements.txt**

```
ccxt>=4.2.0
pandas>=2.0.0
numpy>=1.24.0
ta>=0.11.0
scikit-learn>=1.3.0
xgboost>=2.0.0
schedule>=1.2.0
requests>=2.31.0
python-dotenv>=1.0.0
colorlog>=6.7.0
pytz>=2023.3
optuna>=3.0.0
joblib>=1.3.0
pytest>=8.0.0
tenacity>=8.0.0
```

**Step 2: Install dependencies**

```bash
pip install -r requirements.txt
```

Expected: all packages install successfully.

**Step 3: Create config.py**

```python
import os
from dotenv import load_dotenv

load_dotenv()

# ── Exchange ───────────────────────────────────────────────────────────────────
EXCHANGE_ID      = "coinbase"
API_KEY          = os.getenv("COINBASE_API_KEY", "")
API_SECRET       = os.getenv("COINBASE_API_SECRET", "")
PAPER_TRADING    = True   # set False to place real orders

# ── Scheduler ─────────────────────────────────────────────────────────────────
RUN_INTERVAL_MIN = 15

# ── Screener ──────────────────────────────────────────────────────────────────
SCREENER_UNIVERSE   = 100   # coins pulled in stage 1
SCREENER_CANDIDATES = 30    # pass stage 2 → stage 3
SCREENER_TOP_N      = 10    # final coins to trade per cycle
SCREENER_FALLBACK   = ["BTC/USDT","ETH/USDT","SOL/USDT","BNB/USDT","XRP/USDT",
                        "ADA/USDT","DOGE/USDT","AVAX/USDT","LINK/USDT","DOT/USDT"]

# ── ML ────────────────────────────────────────────────────────────────────────
LOOKBACK_DAYS          = 90
RETRAIN_INTERVAL_DAYS  = 7
MIN_CONFIDENCE         = 0.65
LABEL_THRESHOLD_PCT    = 0.005   # 0.5% move = signal
TIMEFRAME              = "30m"
MODEL_PATH             = "model.joblib"

# ── Risk ──────────────────────────────────────────────────────────────────────
STARTING_CAPITAL     = 1000.0
MAX_POSITION_PCT     = 0.20
STOP_LOSS_PCT        = 0.02
TAKE_PROFIT_PCT      = 0.04
MAX_POSITIONS        = 5
DAILY_LOSS_LIMIT_PCT = 0.05

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FILE    = "trading_bot.log"
TRADES_LOG  = "trades.log"

# ── Alerts ────────────────────────────────────────────────────────────────────
EMAIL_ALERTS  = False
ALERT_EMAIL   = os.getenv("ALERT_EMAIL", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
```

**Step 4: Create .env.example**

```
COINBASE_API_KEY=your_key_here
COINBASE_API_SECRET=your_secret_here
ALERT_EMAIL=you@example.com
SMTP_PASSWORD=your_smtp_password
```

**Step 5: Create tests/__init__.py**

Empty file — just `touch tests/__init__.py`

**Step 6: Commit**

```bash
git add requirements.txt config.py .env.example tests/__init__.py
git commit -m "feat: project scaffolding and config"
```

---

## Task 2: data_fetcher.py

**Files:**
- Create: `data_fetcher.py`
- Create: `tests/test_data_fetcher.py`

**Step 1: Write failing tests**

```python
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
```

**Step 2: Run tests to verify they fail**

```bash
pytest tests/test_data_fetcher.py -v
```

Expected: `ModuleNotFoundError: No module named 'data_fetcher'`

**Step 3: Implement data_fetcher.py**

```python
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
```

**Step 4: Run tests to verify they pass**

```bash
pytest tests/test_data_fetcher.py -v
```

Expected: all 4 tests PASS.

**Step 5: Commit**

```bash
git add data_fetcher.py tests/test_data_fetcher.py
git commit -m "feat: data_fetcher with ccxt and Fear & Greed index"
```

---

## Task 3: screener.py

**Files:**
- Create: `screener.py`
- Create: `tests/test_screener.py`

**Step 1: Write failing tests**

```python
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
```

**Step 2: Run tests to verify they fail**

```bash
pytest tests/test_screener.py -v
```

Expected: `ModuleNotFoundError: No module named 'screener'`

**Step 3: Implement screener.py**

```python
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
```

**Step 4: Run tests to verify they pass**

```bash
pytest tests/test_screener.py -v
```

Expected: all 4 tests PASS.

**Step 5: Commit**

```bash
git add screener.py tests/test_screener.py
git commit -m "feat: 3-stage coin screener with momentum scoring"
```

---

## Task 4: predictor.py

**Files:**
- Create: `predictor.py`
- Create: `tests/test_predictor.py`

**Step 1: Write failing tests**

```python
# tests/test_predictor.py
import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
import predictor

def _make_ohlcv(n: int = 200) -> pd.DataFrame:
    np.random.seed(42)
    closes = 100 + np.cumsum(np.random.randn(n) * 0.5)
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="30min"),
        "open":   closes * 0.999,
        "high":   closes * 1.005,
        "low":    closes * 0.995,
        "close":  closes,
        "volume": np.random.uniform(500, 2000, n),
    })

def test_add_features_returns_expected_columns():
    df = _make_ohlcv(100)
    result = predictor.add_features(df)
    for col in ["rsi", "macd", "bb_upper", "ema9", "ema21", "atr", "obv"]:
        assert col in result.columns, f"Missing column: {col}"

def test_make_labels_returns_valid_values():
    df = _make_ohlcv(100)
    labels = predictor.make_labels(df)
    assert set(labels.unique()).issubset({-1, 0, 1})
    assert len(labels) == len(df)

def test_predict_returns_signal_and_confidence():
    p = predictor.Predictor()
    df = _make_ohlcv(200)
    p.train([df])
    signal, confidence = p.predict(df)
    assert signal in (-1, 0, 1)
    assert 0.0 <= confidence <= 1.0

def test_predict_returns_hold_with_zero_confidence_when_untrained():
    p = predictor.Predictor()
    df = _make_ohlcv(50)
    signal, confidence = p.predict(df)
    assert signal == 0
    assert confidence == 0.0
```

**Step 2: Run tests to verify they fail**

```bash
pytest tests/test_predictor.py -v
```

Expected: `ModuleNotFoundError: No module named 'predictor'`

**Step 3: Implement predictor.py**

```python
"""
Ensemble ML predictor (RandomForest + XGBoost).

Signals: 1=BUY, 0=HOLD, -1=SELL
"""
import logging
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import ta

import config

log = logging.getLogger(__name__)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicator columns to OHLCV DataFrame."""
    df = df.copy()
    close = df["close"]
    high  = df["high"]
    low   = df["low"]
    volume = df["volume"]

    # RSI
    df["rsi"] = ta.momentum.RSIIndicator(close, window=14).rsi()

    # MACD
    macd = ta.trend.MACD(close)
    df["macd"]        = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_diff"]   = macd.macd_diff()

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(close, window=20)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_pct"]   = bb.bollinger_pband()

    # EMAs
    df["ema9"]  = ta.trend.EMAIndicator(close, window=9).ema_indicator()
    df["ema21"] = ta.trend.EMAIndicator(close, window=21).ema_indicator()
    df["ema50"] = ta.trend.EMAIndicator(close, window=50).ema_indicator()

    # ATR
    df["atr"] = ta.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()

    # OBV
    df["obv"] = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()

    # Volume ratio
    df["vol_ratio"] = volume / (volume.rolling(20).mean() + 1e-9)

    # Price vs EMA ratios
    df["close_ema9_ratio"]  = close / (df["ema9"]  + 1e-9)
    df["close_ema21_ratio"] = close / (df["ema21"] + 1e-9)

    return df


def make_labels(df: pd.DataFrame, threshold: float = None) -> pd.Series:
    """
    Label each candle: 1=BUY, -1=SELL, 0=HOLD
    based on whether price moves >threshold in the next candle.
    """
    threshold = threshold or config.LABEL_THRESHOLD_PCT
    future_return = df["close"].shift(-1) / df["close"] - 1
    labels = pd.Series(0, index=df.index)
    labels[future_return >  threshold] = 1
    labels[future_return < -threshold] = -1
    return labels


FEATURE_COLS = [
    "rsi", "macd", "macd_signal", "macd_diff",
    "bb_upper", "bb_lower", "bb_pct",
    "ema9", "ema21", "ema50", "atr", "obv",
    "vol_ratio", "close_ema9_ratio", "close_ema21_ratio",
]


class Predictor:
    def __init__(self):
        self._model: Pipeline | None = None
        self._trained = False

    def train(self, dataframes: list[pd.DataFrame]) -> None:
        """Train ensemble on list of OHLCV DataFrames."""
        all_X, all_y = [], []

        for df in dataframes:
            feat = add_features(df).dropna()
            labels = make_labels(feat).iloc[:-1]   # drop last (no future label)
            feat = feat.iloc[:-1]

            X = feat[FEATURE_COLS].values
            y = labels.values
            all_X.append(X)
            all_y.append(y)

        X = np.vstack(all_X)
        y = np.concatenate(all_y)

        rf  = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1)
        xgb = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05,
                             random_state=42, eval_metric="mlogloss", verbosity=0)

        ensemble = VotingClassifier(
            estimators=[("rf", rf), ("xgb", xgb)],
            voting="soft",
        )
        self._model = Pipeline([("scaler", StandardScaler()), ("clf", ensemble)])
        self._model.fit(X, y)
        self._trained = True
        log.info(f"[Predictor] Trained on {len(X)} samples")

    def predict(self, df: pd.DataFrame) -> tuple[int, float]:
        """
        Return (signal, confidence) for the latest candle.
        signal: 1=BUY, 0=HOLD, -1=SELL
        confidence: max class probability [0, 1]
        """
        if not self._trained or self._model is None:
            return 0, 0.0

        feat = add_features(df).dropna()
        if feat.empty:
            return 0, 0.0

        X = feat[FEATURE_COLS].iloc[[-1]].values
        proba = self._model.predict_proba(X)[0]
        signal = int(self._model.predict(X)[0])
        confidence = float(proba.max())
        return signal, confidence

    def save(self, path: str = None) -> None:
        path = path or config.MODEL_PATH
        joblib.dump(self._model, path)
        log.info(f"[Predictor] Model saved to {path}")

    def load(self, path: str = None) -> bool:
        path = path or config.MODEL_PATH
        if os.path.exists(path):
            self._model = joblib.load(path)
            self._trained = True
            log.info(f"[Predictor] Model loaded from {path}")
            return True
        return False
```

**Step 4: Run tests to verify they pass**

```bash
pytest tests/test_predictor.py -v
```

Expected: all 4 tests PASS. (Training may take a few seconds.)

**Step 5: Commit**

```bash
git add predictor.py tests/test_predictor.py
git commit -m "feat: ensemble ML predictor with RandomForest + XGBoost"
```

---

## Task 5: risk_manager.py

**Files:**
- Create: `risk_manager.py`
- Create: `tests/test_risk_manager.py`

**Step 1: Write failing tests**

```python
# tests/test_risk_manager.py
import pytest
import risk_manager as rm

def test_kelly_position_size_scales_with_confidence():
    size_low  = rm.kelly_position_size(portfolio=1000, confidence=0.60)
    size_high = rm.kelly_position_size(portfolio=1000, confidence=0.90)
    assert size_high > size_low

def test_kelly_position_size_capped_at_max():
    size = rm.kelly_position_size(portfolio=1000, confidence=1.0)
    import config
    assert size <= 1000 * config.MAX_POSITION_PCT

def test_check_stop_loss_triggers():
    assert rm.check_stop_loss(entry=100.0, current=97.0) is True

def test_check_stop_loss_does_not_trigger():
    assert rm.check_stop_loss(entry=100.0, current=99.0) is False

def test_check_take_profit_triggers():
    assert rm.check_take_profit(entry=100.0, current=105.0) is True

def test_check_take_profit_does_not_trigger():
    assert rm.check_take_profit(entry=100.0, current=102.0) is False

def test_circuit_breaker_triggers_on_loss():
    rm_state = rm.RiskState(starting_portfolio=1000.0)
    rm_state.record_loss(60.0)   # $60 loss = 6% > 5% limit
    assert rm_state.is_circuit_breaker_triggered() is True

def test_circuit_breaker_not_triggered_on_small_loss():
    rm_state = rm.RiskState(starting_portfolio=1000.0)
    rm_state.record_loss(30.0)   # $30 = 3% < 5% limit
    assert rm_state.is_circuit_breaker_triggered() is False
```

**Step 2: Run tests to verify they fail**

```bash
pytest tests/test_risk_manager.py -v
```

Expected: `ModuleNotFoundError: No module named 'risk_manager'`

**Step 3: Implement risk_manager.py**

```python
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
```

**Step 4: Run tests to verify they pass**

```bash
pytest tests/test_risk_manager.py -v
```

Expected: all 8 tests PASS.

**Step 5: Commit**

```bash
git add risk_manager.py tests/test_risk_manager.py
git commit -m "feat: risk manager with Kelly sizing and circuit breaker"
```

---

## Task 6: trader.py

**Files:**
- Create: `trader.py`
- Create: `tests/test_trader.py`

**Step 1: Write failing tests**

```python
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
```

**Step 2: Run tests to verify they fail**

```bash
pytest tests/test_trader.py -v
```

Expected: `ModuleNotFoundError: No module named 'trader'`

**Step 3: Implement trader.py**

```python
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
```

**Step 4: Run tests to verify they pass**

```bash
pytest tests/test_trader.py -v
```

Expected: all 4 tests PASS.

**Step 5: Commit**

```bash
git add trader.py tests/test_trader.py
git commit -m "feat: trader with paper/live order execution"
```

---

## Task 7: alerting.py + logging setup

**Files:**
- Create: `alerting.py`

No tests needed — this is pure I/O (logging + optional email). Verify manually.

**Step 1: Implement alerting.py**

```python
"""
Logging setup and optional email alerts.
"""
import logging
import smtplib
from email.mime.text import MIMEText

import colorlog
import config


def setup_logging() -> None:
    """Configure colorlog console handler + rotating file handler."""
    handler = colorlog.StreamHandler()
    handler.setFormatter(colorlog.ColoredFormatter(
        "%(log_color)s%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        log_colors={
            "DEBUG":    "cyan",
            "INFO":     "green",
            "WARNING":  "yellow",
            "ERROR":    "red",
            "CRITICAL": "bold_red",
        },
    ))

    file_handler = logging.FileHandler(config.LOG_FILE)
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

    logging.basicConfig(level=logging.INFO, handlers=[handler, file_handler])

    # Separate trades logger
    trades_log = logging.getLogger("trades")
    trades_log.setLevel(logging.INFO)
    trades_log.propagate = False
    th = logging.FileHandler(config.TRADES_LOG)
    th.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    trades_log.addHandler(th)


def send_alert(subject: str, body: str) -> None:
    """Send email alert if EMAIL_ALERTS is enabled."""
    if not config.EMAIL_ALERTS:
        return
    try:
        msg = MIMEText(body)
        msg["Subject"] = f"[CryptoBot] {subject}"
        msg["From"]    = config.ALERT_EMAIL
        msg["To"]      = config.ALERT_EMAIL
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(config.ALERT_EMAIL, config.SMTP_PASSWORD)
            server.send_message(msg)
    except Exception as e:
        logging.getLogger(__name__).warning(f"Email alert failed: {e}")
```

**Step 2: Commit**

```bash
git add alerting.py
git commit -m "feat: alerting with colorlog and optional email"
```

---

## Task 8: main.py (scheduler + main loop)

**Files:**
- Create: `main.py`

**Step 1: Implement main.py**

```python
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
```

**Step 2: Commit**

```bash
git add main.py
git commit -m "feat: main scheduler loop with full trading cycle"
```

---

## Task 9: tuner.py (optional hyperparameter tuning)

**Files:**
- Create: `tuner.py`

**Step 1: Implement tuner.py**

```python
"""
Optuna-based hyperparameter tuner for the ensemble ML model.
Run standalone: python tuner.py
"""
import logging
import optuna
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier

import config
import data_fetcher as df_mod
import predictor as pred_mod

log = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial: optuna.Trial, X: np.ndarray, y: np.ndarray) -> float:
    rf_n  = trial.suggest_int("rf_n_estimators", 50, 300)
    rf_d  = trial.suggest_int("rf_max_depth", 3, 10)
    xgb_n = trial.suggest_int("xgb_n_estimators", 50, 300)
    xgb_d = trial.suggest_int("xgb_max_depth", 2, 8)
    xgb_lr = trial.suggest_float("xgb_learning_rate", 0.01, 0.3, log=True)

    rf  = RandomForestClassifier(n_estimators=rf_n, max_depth=rf_d, random_state=42, n_jobs=-1)
    xgb = XGBClassifier(n_estimators=xgb_n, max_depth=xgb_d, learning_rate=xgb_lr,
                        random_state=42, eval_metric="mlogloss", verbosity=0)

    # Simple ensemble: average predictions
    rf_scores  = cross_val_score(rf,  X, y, cv=3, scoring="f1_macro")
    xgb_scores = cross_val_score(xgb, X, y, cv=3, scoring="f1_macro")
    return float((rf_scores.mean() + xgb_scores.mean()) / 2)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    log.info("[Tuner] Fetching training data...")

    exchange = df_mod.make_exchange()
    dfs = []
    for sym in config.SCREENER_FALLBACK[:5]:
        try:
            df = df_mod.get_ohlcv(exchange, sym, config.TIMEFRAME, limit=config.LOOKBACK_DAYS * 48)
            dfs.append(df)
        except Exception as e:
            log.warning(f"Skipping {sym}: {e}")

    all_X, all_y = [], []
    for df in dfs:
        feat = pred_mod.add_features(df).dropna()
        labels = pred_mod.make_labels(feat).iloc[:-1]
        feat = feat.iloc[:-1]
        all_X.append(feat[pred_mod.FEATURE_COLS].values)
        all_y.append(labels.values)

    X = np.vstack(all_X)
    y = np.concatenate(all_y)

    study = optuna.create_study(direction="maximize")
    study.optimize(lambda trial: objective(trial, X, y), n_trials=50)

    log.info(f"[Tuner] Best params: {study.best_params}")
    log.info(f"[Tuner] Best score:  {study.best_value:.4f}")
```

**Step 2: Commit**

```bash
git add tuner.py
git commit -m "feat: Optuna hyperparameter tuner"
```

---

## Task 10: Final verification

**Step 1: Run full test suite**

```bash
pytest tests/ -v
```

Expected: all tests PASS.

**Step 2: Smoke test (paper mode)**

Create a `.env` file from `.env.example` — you can leave API keys blank for paper mode since no real orders are placed:

```
COINBASE_API_KEY=
COINBASE_API_SECRET=
```

Then run:

```bash
python main.py
```

Expected: bot starts, logs `[Main] Crypto bot starting | Paper=True`, runs one cycle, screener outputs top coins, model trains, cycle completes without errors.

**Step 3: Final commit**

```bash
git add .
git commit -m "feat: crypto trading bot complete — paper mode ready"
```

---

## Setup Instructions (for live trading)

1. Create a Coinbase Advanced Trade account at [coinbase.com](https://coinbase.com)
2. Generate API keys at Settings → API → New API Key (enable trading permissions)
3. Add keys to `.env`:
   ```
   COINBASE_API_KEY=your_key
   COINBASE_API_SECRET=your_secret
   ```
4. Run in paper mode for at least 1 week to validate performance
5. Set `PAPER_TRADING = False` in `config.py` only after validating results
6. Deposit USDT to your Coinbase account

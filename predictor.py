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

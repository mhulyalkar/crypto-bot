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

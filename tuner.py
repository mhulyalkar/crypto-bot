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

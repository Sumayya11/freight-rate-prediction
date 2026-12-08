"""LightGBM model helpers: fitting, metrics and corrupted-target flagging."""
from __future__ import annotations

import numpy as np
import lightgbm as lgb

SEED = 42
# chosen from the Sep-Oct holdout comparison (see experiments.py / report)
FINAL_PARAMS = dict(objective="l1", n_estimators=1200, learning_rate=0.03, num_leaves=63)


def metrics(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return dict(MAE=np.mean(np.abs(y - p)), RMSE=np.sqrt(np.mean((y - p) ** 2)),
                MAPE=100 * np.mean(np.abs(y - p) / y), MedAPE=100 * np.median(np.abs(y - p) / y))


def fit_lgb(X, y, seed=SEED, objective="huber", n_estimators=900, learning_rate=0.03, num_leaves=31, n=None, lr=None, leaves=None):
    """Fit on log(rate). `n`/`lr`/`leaves` are short aliases used by the experiments."""
    m = lgb.LGBMRegressor(objective=objective, alpha=0.3,
                          n_estimators=n or n_estimators, learning_rate=lr or learning_rate,
                          num_leaves=leaves or num_leaves, min_child_samples=40,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                          random_state=seed, verbose=-1)
    m.fit(X, np.log(y))
    return m


def predict(m, X):
    return np.exp(m.predict(X))


def flag_outliers(X, y, thr=0.5, seed=SEED):
    """True where the rate disagrees with an out-of-fold prediction by > exp(thr) (~1.65x).
    These are corrupted targets (rate x0.2-0.4 or x2.5-3.5), ~1.4% of rows."""
    n = len(y); idx = np.random.RandomState(seed).permutation(n); oof = np.zeros(n)
    Xv, yv = X.reset_index(drop=True), y.reset_index(drop=True)
    for fold in np.array_split(idx, 4):
        tr = np.setdiff1d(idx, fold)
        m = fit_lgb(Xv.iloc[tr], yv.iloc[tr], n=300, lr=0.08)
        oof[fold] = np.log(yv.iloc[fold]) - m.predict(Xv.iloc[fold])
    return np.abs(oof) > thr

"""LightGBM helpers with fixed hyperparameters."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd


def class_weights(y: pd.Series, n_classes: int) -> dict[int, float]:
    counts = y.value_counts().to_dict()
    n = len(y)
    return {
        c: float(np.sqrt(n / (n_classes * max(counts.get(c, 0), 1))))
        for c in range(n_classes)
        if c in counts
    }


def multiclass(X: pd.DataFrame, y: pd.Series, n_classes: int,
               params: dict, seed: int) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=n_classes,
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        num_leaves=params["num_leaves"],
        min_child_samples=params["min_child_samples"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        reg_alpha=params["reg_alpha"],
        reg_lambda=params["reg_lambda"],
        class_weight=class_weights(y, n_classes),
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(X, y)
    return model


def binary(X: pd.DataFrame, y: pd.Series, params: dict,
           seed: int) -> lgb.LGBMClassifier:
    pos = max(int((y == 1).sum()), 1)
    neg = max(int((y == 0).sum()), 1)
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        num_leaves=params["num_leaves"],
        min_child_samples=params["min_child_samples"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        reg_alpha=params["reg_alpha"],
        reg_lambda=params["reg_lambda"],
        scale_pos_weight=neg / pos,
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(X, y)
    return model


def aligned_proba(model: lgb.LGBMClassifier, X: pd.DataFrame,
                  n_classes: int) -> np.ndarray:
    raw = model.predict_proba(X)
    out = np.zeros((len(X), n_classes), dtype=float)
    for i, cls in enumerate(model.classes_):
        if 0 <= int(cls) < n_classes:
            out[:, int(cls)] = raw[:, i]
    total = out.sum(axis=1, keepdims=True)
    empty = total[:, 0] == 0
    if empty.any():
        out[empty] = 1.0 / n_classes
        total = out.sum(axis=1, keepdims=True)
    return out / total

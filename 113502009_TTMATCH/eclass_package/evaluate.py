"""Competition metric helpers and prior correction."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def macro_f1(y: np.ndarray, pred: np.ndarray, n_classes: int,
             weights: np.ndarray | None = None) -> float:
    return float(f1_score(y, pred, labels=list(range(n_classes)),
                          average="macro", zero_division=0,
                          sample_weight=weights))


def auc(y: np.ndarray, p: np.ndarray,
        weights: np.ndarray | None = None) -> float:
    return float(roc_auc_score(y, p, sample_weight=weights))


def overall(action_f1: float, point_f1: float,
            server_auc: float) -> float:
    return 0.4 * action_f1 + 0.4 * point_f1 + 0.2 * server_auc


def correct_prior(p: np.ndarray, prior: np.ndarray, beta: float) -> np.ndarray:
    q = p / np.maximum(prior, 1e-9) ** beta
    return q / q.sum(axis=1, keepdims=True)


def weighted_prior(y: np.ndarray, n_classes: int,
                   weights: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, weights=weights, minlength=n_classes).astype(float)
    counts = np.maximum(counts, 1e-6)
    return counts / counts.sum()


def tune_beta(p: np.ndarray, y: np.ndarray, n_classes: int,
              weights: np.ndarray, prior: np.ndarray,
              grid: np.ndarray) -> tuple[float, float]:
    best_beta = 0.0
    best_score = -1.0
    for beta in grid:
        pred = correct_prior(p, prior, beta).argmax(axis=1)
        score = macro_f1(y, pred, n_classes, weights)
        if score > best_score:
            best_beta = float(beta)
            best_score = score
    return best_beta, best_score


def tune_thresholds(p: np.ndarray, y: np.ndarray, n_classes: int,
                    weights: np.ndarray, span: float = 0.08,
                    steps: int = 17, iters: int = 6
                    ) -> tuple[np.ndarray, float]:
    thresholds = np.zeros(n_classes)
    best = macro_f1(y, p.argmax(axis=1), n_classes, weights)
    grid = np.linspace(-span, span, steps)
    for _ in range(iters):
        improved = False
        for c in range(n_classes):
            local = np.array([
                macro_f1(y, (p - (thresholds + d * np.eye(n_classes)[c])).argmax(axis=1),
                         n_classes, weights)
                for d in grid
            ])
            j = int(local.argmax())
            if local[j] > best + 1e-9:
                best = float(local[j])
                thresholds = thresholds + grid[j] * np.eye(n_classes)[c]
                improved = True
        if not improved:
            break
    return thresholds, best

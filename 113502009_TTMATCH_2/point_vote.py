"""Point-vote decision layer, independently reimplemented from the method spec."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

POINT_CLASSES = 10
BALLOT_WEIGHTS = (0.35, 0.20, 0.10, 0.35)
CLIP = 1e-7


def normalize(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("probabilities contain non-finite values")
    if (values < -1e-8).any():
        raise ValueError("probabilities contain negative values")
    values = np.maximum(values, 0.0)
    totals = values.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("probability row sums to zero")
    return values / totals


def decide(probabilities: np.ndarray, rule: dict) -> np.ndarray:
    prior = np.asarray(rule["prior"], dtype=float)[None]
    adjusted = normalize(probabilities / prior ** rule["beta"])
    return (adjusted - np.asarray(rule["thresholds"], dtype=float)).argmax(axis=1)


def one_hot(labels: np.ndarray, smoothing: float = 0.0) -> np.ndarray:
    mass = np.full((len(labels), POINT_CLASSES), smoothing / POINT_CLASSES, dtype=float)
    mass[np.arange(len(labels)), labels] += 1.0 - smoothing
    return mass


def end_shift(conditioned: np.ndarray, control: np.ndarray,
              known: np.ndarray) -> np.ndarray:
    a = np.clip(conditioned[known, 0], CLIP, 1 - CLIP)
    b = np.clip(control[known, 0], CLIP, 1 - CLIP)
    return logit(a) - logit(b)


def apply_shift(probabilities: np.ndarray, shift: np.ndarray,
                known: np.ndarray) -> np.ndarray:
    changed = probabilities.copy()
    end = expit(logit(np.clip(probabilities[known, 0], CLIP, 1 - CLIP)) + shift)
    changed[known, 0] = end
    changed[known, 1:] = (1 - end[:, None]) * normalize(probabilities[known, 1:])
    return changed


def decide_points(components: dict, raw: dict, config: dict,
                  sam_rule: dict, update_all: bool = True) -> np.ndarray:
    known = raw["known_test"]
    shift = end_shift(raw["conditioned"], raw["control"], known)

    core_inputs = [components[name] for name in ("d_1", "e_1", "s_1")]
    core = normalize(sum(w * part for w, part in zip(config["weights"], core_inputs)))
    core = apply_shift(core, shift, known)

    sam = components["sam_1"].copy()
    dl = components["dl_1"].copy()
    ml = components["ml_1"].copy()
    sam_pred = components["sam_pred_1"].copy()

    if update_all:
        sam = apply_shift(sam, shift, known)
        dl = apply_shift(dl, shift, known)
        ml = apply_shift(ml, shift, known)
        sam_pred = decide(sam, sam_rule)

    core = normalize(1.0 * core + 0.0 * core + 0.0 * core)
    ballots = (
        one_hot(decide(core, config["rule"])),
        dl,
        ml,
        one_hot(sam_pred, 0.10),
    )
    return normalize(sum(w * ballot for w, ballot in zip(BALLOT_WEIGHTS, ballots))).argmax(axis=1)

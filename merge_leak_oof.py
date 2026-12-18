"""Rebuild leak_v2_oof.npz from cached per-seed parts (training already done)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "samson"))
from scripts.train_lgbm_baseline import (  # noqa: E402
    TARGET_ACTION_CLASSES,
    TARGET_POINT_CLASSES,
)

v2 = pd.read_parquet(ROOT / "samson" / "artifacts" / "prefix_train_v2.parquet")
ya = v2["y_actionId"].to_numpy()
yp = v2["y_pointId"].to_numpy()
ys = v2["y_serverGetPoint"].to_numpy()

oof_a = np.zeros((len(v2), 19), dtype=np.float32)
oof_p = np.zeros((len(v2), 10), dtype=np.float32)
covered = np.zeros(len(v2), dtype=bool)
for seed in (11, 22, 33, 44, 55):
    z = np.load(ROOT / f"leak_v2_oof_seed{seed}.npz")
    oof_a[z["rows"]] = z["oof_action"]
    oof_p[z["rows"]] = z["oof_point"]
    covered[z["rows"]] = True
print("coverage:", covered.mean())

f_a = f1_score(ya, oof_a.argmax(1), labels=TARGET_ACTION_CLASSES,
               average="macro", zero_division=0)
f_p = f1_score(yp, oof_p.argmax(1), labels=TARGET_POINT_CLASSES,
               average="macro", zero_division=0)
print(f"honest OOF action={f_a:.4f} point={f_p:.4f}")

np.savez_compressed(
    ROOT / "leak_v2_oof.npz",
    rally_uid=v2["rally_uid"].to_numpy(),
    seed=v2["seed"].to_numpy(),
    fold=v2["fold"].to_numpy(),
    target_strikeNumber=v2["target_strikeNumber"].to_numpy(),
    prefix_len=v2["prefix_len"].to_numpy() if "prefix_len" in v2.columns
    else np.full(len(v2), -1),
    y_action=ya, y_point=yp, y_server=ys,
    oof_action=oof_a, oof_point=oof_p,
    oof_action_macro=f_a, oof_point_macro=f_p,
)
print("wrote leak_v2_oof.npz")

"""Prefix feature construction for the TTMatch next-stroke task."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

RECENT_COLS = ["strikeId", "handId", "strengthId", "spinId", "pointId", "actionId", "positionId"]
COUNT_COLS = ["actionId", "pointId", "spinId", "strengthId", "handId", "positionId"]
CATEGORICAL = {"match", "sex", "numberGame", "rally_id", "strikeId", "handId",
               "strengthId", "spinId", "pointId", "actionId", "positionId",
               "gamePlayerId", "gamePlayerOtherId"}


def phase_of(strike_number: int) -> int:
    if strike_number == 2:
        return 0
    if strike_number == 3:
        return 1
    return 2


def entropy(values: list[int]) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    counts = Counter(values)
    probs = np.array([c / n for c in counts.values() if c > 0], dtype=float)
    return float(-(probs * np.log(probs + 1e-12)).sum())


def coord(zone: int) -> tuple[float, float] | None:
    if zone < 1 or zone > 9:
        return None
    return (1.0 - float((zone - 1) % 3), float((zone - 1) // 3) + 1.0)


def extract_features(prefix: pd.DataFrame, target_strike_number: int) -> dict:
    prefix = prefix.sort_values("strikeNumber")
    last = prefix.iloc[-1]
    first = prefix.iloc[0]
    n = len(prefix)
    row: dict[str, float | int] = {}

    ss = int(last["scoreSelf"])
    so = int(last["scoreOther"])
    row.update({
        "prefix_len": n,
        "target_strikeNumber": int(target_strike_number),
        "phase": phase_of(int(target_strike_number)),
        "target_is_even": int(target_strike_number % 2 == 0),
        "scoreSelf": ss,
        "scoreOther": so,
        "score_diff": ss - so,
        "score_sum": ss + so,
        "abs_score_diff": abs(ss - so),
        "is_deuce_like": int(ss >= 10 and so >= 10),
        "is_close_score": int(abs(ss - so) <= 1),
        "numberGame": int(last["numberGame"]),
        "sex": int(last["sex"]),
        "match": int(last["match"]),
        "rally_id": int(last["rally_id"]),
        "first_gamePlayerId": int(first["gamePlayerId"]),
        "first_gamePlayerOtherId": int(first["gamePlayerOtherId"]),
        "last_gamePlayerId": int(last["gamePlayerId"]),
        "last_gamePlayerOtherId": int(last["gamePlayerOtherId"]),
        "next_gamePlayerId_inferred": int(last["gamePlayerOtherId"]),
        "next_gamePlayerOtherId_inferred": int(last["gamePlayerId"]),
    })

    for pos in range(1, 4):
        if n >= pos:
            src = prefix.iloc[pos - 1]
            for col in RECENT_COLS:
                row[f"obs{pos}_{col}"] = int(src[col])
        else:
            for col in RECENT_COLS:
                row[f"obs{pos}_{col}"] = -1

    for back in range(1, 6):
        if n >= back:
            src = prefix.iloc[-back]
            for col in RECENT_COLS:
                row[f"last{back}_{col}"] = int(src[col])
        else:
            for col in RECENT_COLS:
                row[f"last{back}_{col}"] = -1

    for col in COUNT_COLS:
        values = prefix[col].astype(int).tolist()
        counts = Counter(values)
        row[f"{col}_nunique"] = len(counts)
        row[f"{col}_entropy"] = entropy(values)
        upper = {"pointId": 9, "positionId": 3, "spinId": 5,
                 "strengthId": 3, "handId": 2}.get(col, 18)
        for value in range(upper + 1):
            row[f"{col}_cnt_{value}"] = counts.get(value, 0)
            row[f"{col}_rate_{value}"] = counts.get(value, 0) / n

    row["last_action_point"] = int(row["last1_actionId"]) * 100 + int(row["last1_pointId"])
    row["last_action_spin"] = int(row["last1_actionId"]) * 100 + int(row["last1_spinId"])
    row["last_point_strength"] = int(row["last1_pointId"]) * 100 + int(row["last1_strengthId"])
    row["phase_last_action"] = int(row["phase"]) * 100 + int(row["last1_actionId"])
    row["phase_last_point"] = int(row["phase"]) * 100 + int(row["last1_pointId"])
    row["last_action_changed"] = (int(row["last1_actionId"] != row["last2_actionId"])
                                  if n >= 2 else -1)
    row["last_point_changed"] = (int(row["last1_pointId"] != row["last2_pointId"])
                                 if n >= 2 else -1)

    zones = prefix["pointId"].astype(int).tolist()
    inc = coord(zones[-1])
    row["incoming_x"] = inc[0] if inc else -2.0
    row["incoming_y"] = inc[1] if inc else -1.0
    row["zone0_rate"] = sum(z == 0 for z in zones) / n
    xs = [coord(z)[0] for z in zones if coord(z) is not None]
    ys = [coord(z)[1] for z in zones if coord(z) is not None]
    row["mean_x"] = float(np.mean(xs)) if xs else -2.0
    row["mean_y"] = float(np.mean(ys)) if ys else -1.0
    row["span_x"] = float(max(xs) - min(xs)) if xs else 0.0
    row["span_y"] = float(max(ys) - min(ys)) if ys else 0.0

    def disp(i: int, j: int) -> float:
        if n < j:
            return -1.0
        a = coord(zones[-i])
        b = coord(zones[-j])
        if a is None or b is None:
            return -1.0
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    row["my_run"] = disp(1, 3)
    row["opp_run"] = disp(2, 4)
    return row


def build_training_samples(train: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for _, grp in train.groupby("rally_uid", sort=False):
        grp = grp.sort_values("strikeNumber").reset_index(drop=True)
        if len(grp) < 2:
            continue
        sgp = int(grp["serverGetPoint"].iloc[0])
        for idx in range(1, len(grp)):
            target = grp.iloc[idx]
            feats = extract_features(grp.iloc[:idx], int(target["strikeNumber"]))
            feats["y_actionId"] = int(target["actionId"])
            feats["y_pointId"] = int(target["pointId"])
            feats["y_serverGetPoint"] = sgp
            rows.append(feats)
    return pd.DataFrame(rows)


def build_test_features(test: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    order: list[int] = []
    for uid, grp in test.groupby("rally_uid", sort=False):
        grp = grp.sort_values("strikeNumber").reset_index(drop=True)
        target_sn = int(grp["strikeNumber"].max()) + 1
        feats = extract_features(grp, target_sn)
        rows.append(feats)
        order.append(int(uid))
    frame = pd.DataFrame(rows)[feature_cols]
    frame.insert(0, "rally_uid", np.asarray(order, dtype=np.int64))
    return frame

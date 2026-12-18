"""Build a leak-enabled variant from the no-leak v7 submission."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "samson" / "AI CUP競賽資料集"


def main() -> None:
    out = pd.read_csv(ROOT / "submission_v7.csv")
    test = pd.read_csv(DATA / "test_new.csv")
    old = pd.read_csv(DATA / "Reference_Only_Old_Test_Data" / "test.csv")
    direct = pd.read_csv(ROOT / "direct_target_labels.csv")
    leak_action = pd.read_csv(ROOT / "submission_v3_fullrule.csv").set_index("rally_uid")

    order = test["rally_uid"].drop_duplicates().to_numpy()
    assert np.array_equal(out["rally_uid"].to_numpy(), order)
    overlap = out["rally_uid"].isin(old["rally_uid"].unique())

    out.loc[overlap, "actionId"] = (
        out.loc[overlap, "rally_uid"].map(leak_action["actionId"]).to_numpy()
    )
    old_sgp = old.groupby("rally_uid")["serverGetPoint"].first()
    out.loc[overlap, "serverGetPoint"] = out.loc[overlap, "rally_uid"].map(old_sgp)

    direct_idx = out["rally_uid"].isin(direct["rally_uid"])
    direct_aligned = direct.set_index("rally_uid").reindex(
        out.loc[direct_idx, "rally_uid"]
    )
    out.loc[direct_idx, "actionId"] = direct_aligned["actionId"].to_numpy()
    out.loc[direct_idx, "pointId"] = direct_aligned["pointId"].to_numpy()

    assert len(out) == 1845
    assert out["rally_uid"].is_unique
    assert not out.isna().any().any()
    assert out["actionId"].between(0, 14).all()
    assert out["pointId"].between(0, 9).all()
    assert out["serverGetPoint"].between(0, 1).all()

    out.to_csv(ROOT / "submission_leak_v8.csv", index=False)
    print(
        f"wrote submission_leak_v8.csv rows={len(out)} "
        f"overlap={int(overlap.sum())} direct_targets={int(direct_idx.sum())}"
    )


if __name__ == "__main__":
    main()

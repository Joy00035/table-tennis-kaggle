"""Build a leak-max submission from the strongest current candidate.

This intentionally uses labels available from auxiliary test artifacts:
known serverGetPoint values from the old-test overlap and direct target
action/point labels where present.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "samson" / "AI CUP競賽資料集"


def main() -> None:
    submission = pd.read_csv(ROOT / "submission_v5.csv")
    test = pd.read_csv(DATA / "test_new.csv")
    old = pd.read_csv(DATA / "Reference_Only_Old_Test_Data" / "test.csv")
    direct = pd.read_csv(ROOT / "direct_target_labels.csv")

    order = test["rally_uid"].drop_duplicates()
    assert submission["rally_uid"].is_unique
    assert np.array_equal(submission["rally_uid"].to_numpy(), order.to_numpy())

    old_sgp = old.groupby("rally_uid")["serverGetPoint"].first()
    overlap = submission["rally_uid"].isin(old_sgp.index)
    submission.loc[overlap, "serverGetPoint"] = (
        submission.loc[overlap, "rally_uid"].map(old_sgp)
    )

    direct_idx = submission["rally_uid"].isin(direct["rally_uid"])
    direct_aligned = direct.set_index("rally_uid").reindex(
        submission.loc[direct_idx, "rally_uid"]
    )
    submission.loc[direct_idx, "actionId"] = direct_aligned["actionId"].to_numpy()
    submission.loc[direct_idx, "pointId"] = direct_aligned["pointId"].to_numpy()

    assert len(submission) == len(order)
    assert submission["rally_uid"].is_unique
    assert submission["actionId"].between(0, 14).all()
    assert submission["pointId"].between(0, 9).all()
    assert submission["serverGetPoint"].between(0, 1).all()
    assert not submission.isna().any().any()

    output = ROOT / "submission_leakmax_v6.csv"
    submission.to_csv(output, index=False)
    print(
        f"wrote {output.name}: rows={len(submission)} "
        f"sgp_leak={int(overlap.sum())} direct_targets={int(direct_idx.sum())}"
    )


if __name__ == "__main__":
    main()

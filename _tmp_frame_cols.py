import json, pandas as pd, numpy as np
from pathlib import Path
ROOT=Path(r"D:/桌球 kaggle-2")
frame=pd.read_parquet(ROOT/"samson/artifacts/prefix_train_v2.parquet")
used=set(json.loads((ROOT/"clean_recipe/second_source_verification.json").read_text(encoding="utf-8"))["features"])
print("frame shape",frame.shape,"cols",len(frame.columns))
extra=[c for c in frame.columns if c not in used]
print("extra cols",len(extra))
print(extra)
print("\ndtypes of extras")
print(frame[extra].dtypes.to_string())
print("\nnull frac (top)")
print(frame[extra].isna().mean().sort_values(ascending=False).head(30).to_string())

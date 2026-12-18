import json
import numpy as np, pandas as pd
from pathlib import Path
import run_clean_recipe as base
ROOT=Path(r"D:/桌球 kaggle-2")
z=np.load(ROOT/"clean_recipe_postcal/oof_components.npz")
vi=z["v2_index"]
print("vi",vi.shape,vi.min(),vi.max(),vi[:10])
frame=pd.read_parquet(ROOT/"samson/artifacts/prefix_train_v2.parquet").iloc[vi].reset_index(drop=True)
print("frame",frame.shape,"unique rally",frame.rally_uid.nunique(),"target strike",frame.target_strikeNumber.describe().to_dict())
print("ya",np.bincount(frame.y_actionId),"yp",np.bincount(frame.y_pointId),"ys",np.bincount(frame.y_serverGetPoint))
test=pd.read_csv(ROOT/"samson/AI CUP競賽資料集/test_new.csv")
dist=test.groupby("rally_uid").size().value_counts(normalize=True)
w=base.weights(frame.prefix_len.to_numpy(),dist)
print("w",w.shape,np.isnan(w).sum(),w.min(),w.max(),w.sum())
print("prefix_len",frame.prefix_len.value_counts().to_dict())
print("dist",dist.to_dict())
base_cols=json.loads((ROOT/"clean_recipe/second_source_verification.json").read_text(encoding="utf-8"))["features"]
print("n base",len(base_cols),"missing",[c for c in base_cols if c not in frame.columns][:10])
X=frame[base_cols].astype(float)
print("X",X.shape,"nan",X.isna().sum().sum(),"const",(X.nunique()<=1).sum())
print(X.iloc[:3,:8].to_string())

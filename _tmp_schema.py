import pandas as pd, numpy as np
from pathlib import Path
D=Path(r"D:/桌球 kaggle-2/samson/AI CUP競賽資料集")
tr=pd.read_csv(D/"train.csv"); te=pd.read_csv(D/"test_new.csv"); old=pd.read_csv(D/"Reference_Only_Old_Test_Data/test.csv")
ex=pd.read_csv(r"D:/桌球 kaggle-2/samson/another_data/train.csv"); ext=pd.read_csv(r"D:/桌球 kaggle-2/samson/another_data/test.csv")
print("train cols",list(tr.columns))
print("dtypes",tr.dtypes.to_dict())
for c in tr.columns:
    u=tr[c].nunique()
    print(f"{c:20s} nuniq={u:6d} min={tr[c].min() if u>1 else ''} max={tr[c].max() if u>1 else ''} sample={tr[c].dropna().unique()[:8]}")
print("\nEXTERNAL cols equal",list(ex.columns)==list(tr.columns),list(ex.columns))
print("external dtypes diff",{c:(str(tr[c].dtype),str(ex[c].dtype)) for c in tr.columns if tr[c].dtype!=ex[c].dtype})
print("external target dist action",ex.actionId.value_counts().sort_index().to_dict())
print("external target dist point",ex.pointId.value_counts().sort_index().to_dict())
print("official action",tr.actionId.value_counts().sort_index().to_dict())
print("official point",tr.pointId.value_counts().sort_index().to_dict())
# strikeId semantics
print("\nstrikeId by rally sample")
r=tr[tr.rally_id==tr.rally_id.iloc[0]]
print(r[["rally_id","strikeNumber","strikeId","gamePlayerId","actionId","pointId","scoreSelf","scoreOther"]].head(20).to_string())
# does strikeId increase within rally?
g=tr.sort_values(["rally_id","strikeNumber"]).groupby("rally_id")
print("strikeId monotonic within rally frac",(g.strikeId.diff().dropna()>0).mean())
print("strikeId min/max",tr.strikeId.min(),tr.strikeId.max())
# match/game counts
print("matches train",tr.match.nunique(),"games per match",tr.groupby("match").numberGame.nunique().describe().to_dict())
print("numberGame values",sorted(tr.numberGame.unique()))
print("test numberGame",sorted(te.numberGame.unique()))
# score ranges
print("score ranges",tr.scoreSelf.min(),tr.scoreSelf.max(),tr.scoreOther.min(),tr.scoreOther.max())
# server inference: per rally, first strike gamePlayerId is server?
first=tr.sort_values(["rally_id","strikeNumber"]).groupby("rally_id").first()
print("first action dist",first.actionId.value_counts().sort_index().to_dict())
print("first gamePlayerId vs server? first rows sample")
print(first[["match","numberGame","gamePlayerId","scoreSelf","scoreOther"]].head(10).to_string())

import pandas as pd, numpy as np
from pathlib import Path
D=Path(r"D:/桌球 kaggle-2/samson/AI CUP競賽資料集")
tr=pd.read_csv(D/"train.csv"); te=pd.read_csv(D/"test_new.csv")
print("test cols",list(te.columns))
# rally_id semantics
g=tr.groupby("rally_uid")
print("rally_id constant per rally_uid",(g.rally_id.nunique()==1).mean())
print("score constant per rally_uid",(g.scoreSelf.nunique()==1).mean(),(g.scoreOther.nunique()==1).mean())
# sample one match/game
m=tr[(tr.match==1)&(tr.numberGame==1)].sort_values(["rally_uid","strikeNumber"])
print(m[["rally_uid","rally_id","strikeNumber","scoreSelf","scoreOther","strikeId","gamePlayerId","gamePlayerOtherId","actionId","pointId","serverGetPoint"]].head(60).to_string())
print("\nstrikeId vs strikeNumber")
print(pd.crosstab(tr.strikeId,tr.strikeNumber.clip(upper=6)).to_string())
print("\nshare strikeId",tr.strikeId.value_counts(normalize=True).to_dict())
print("action by strikeId means")
print(tr.groupby("strikeId").actionId.agg(["mean","std","count"]).to_string())
print("\nfirst stroke strikeId",tr.sort_values(["rally_uid","strikeNumber"]).groupby("rally_uid").first().strikeId.value_counts().to_dict())
print("last stroke strikeId",tr.sort_values(["rally_uid","strikeNumber"]).groupby("rally_uid").last().strikeId.value_counts().to_dict())
# rally length distribution
rl=tr.groupby("rally_uid").size()
print("rally length describe",rl.describe().to_dict(),"max",rl.max())
# number of rallies per game
print("rallies per game",tr.groupby(["match","numberGame"]).rally_uid.nunique().describe().to_dict())
# external schema
ex=pd.read_csv(r"D:/桌球 kaggle-2/samson/another_data/train.csv"); ext=pd.read_csv(r"D:/桌球 kaggle-2/samson/another_data/test.csv")
print("\nexternal cols",list(ex.columns))
for c in ex.columns:
    print(f" {c:20s} nuniq={ex[c].nunique():6d} sample={ex[c].dropna().unique()[:6]}")
print("external action",ex.actionId.value_counts().sort_index().to_dict())
print("external point",ex.pointId.value_counts().sort_index().to_dict())
print("external matches",ex.match.nunique(),"rallies",ex.rally_uid.nunique(),"players",ex.gamePlayerId.nunique())
print("external rally_id nuniq",ex.rally_id.nunique(),"strickNumber max",ex.strickNumber.max())
print("external first serveId",ex.sort_values(["rally_uid","strickNumber"]).groupby("rally_uid").first().serveId.value_counts().head(10).to_dict())

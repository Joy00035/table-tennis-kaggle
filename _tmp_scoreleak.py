import pandas as pd, numpy as np
from pathlib import Path
D=Path(r"D:/桌球 kaggle-2/samson/AI CUP競賽資料集")
te=pd.read_csv(D/"test_new.csv"); old=pd.read_csv(D/"Reference_Only_Old_Test_Data/test.csv")
# one row per rally: first row = serve
g=te.sort_values(["match","numberGame","rally_id","strikeNumber"])
first=g.groupby("rally_uid",as_index=False).first()
print("test rallies",len(first),"matches",first.match.nunique())
print("score pair sample")
for m in [first.match.iloc[0]]:
    s=first[first.match==m].sort_values(["numberGame","rally_id"])
    print(s[["rally_uid","numberGame","rally_id","scoreSelf","scoreOther","gamePlayerId","gamePlayerOtherId"]].head(40).to_string())
# consistency: within game, first-row score should increment by 1 each rally
def check(df):
    bad=0; tot=0; inc_known=0
    for (m,ng),s in df.groupby(["match","numberGame"]):
        s=s.sort_values("rally_id")
        for i in range(1,len(s)):
            a=s.iloc[i-1]; b=s.iloc[i]
            da=b.scoreSelf-a.scoreSelf; db=b.scoreOther-a.scoreOther
            tot+=1
            if not ((da==1 and db==0) or (da==0 and db==1)):
                bad+=1
    return tot,bad
print("train-like check on test first rows (tot,bad)",check(first))
# known overlap: infer winner from next rally and compare to old label
oldw=old.drop_duplicates("rally_uid").set_index("rally_uid").serverGetPoint
rows=[]
for (m,ng),s in first.groupby(["match","numberGame"]):
    s=s.sort_values("rally_id").reset_index(drop=True)
    for i in range(len(s)-1):
        a=s.iloc[i]; b=s.iloc[i+1]
        ds=b.scoreSelf-a.scoreSelf; do=b.scoreOther-a.scoreOther
        if (ds==1 and do==0) or (ds==0 and do==1):
            winner_is_server = ds==1  # first row perspective: scoreSelf=server score
            rows.append({"rally_uid":int(a.rally_uid),"inferred":int(winner_is_server),"ds":ds,"do":do})
inf=pd.DataFrame(rows)
print("inferable rallies",len(inf),"of",len(first))
m=inf.join(oldw.rename("truth"),on="rally_uid").dropna()
print("known inferable",len(m),"accuracy",(m.inferred==m.truth).mean())
print(m.head(20).to_string())
# unknown inferable count
known=set(oldw.index)
print("unknown inferable",int((~inf.rally_uid.isin(known)).sum()),"unknown total",int((~first.rally_uid.isin(known)).sum()))
print("unknown no-infer",int((~first.rally_uid.isin(known)).sum()-(~inf.rally_uid.isin(known)).sum()))

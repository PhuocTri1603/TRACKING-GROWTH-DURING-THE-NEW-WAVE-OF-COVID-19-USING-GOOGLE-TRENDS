import pandas as pd
import json,time
from pathlib import Path
from pytrends.request import TrendReq
out=Path("nowcasting/output/registry");out.mkdir(parents=True,exist_ok=True)
f=pd.read_csv("nowcasting/config/features.csv",keep_default_na=False,dtype=str)
p=TrendReq(hl="en-US",tz=360,timeout=(10,30))
def walk(n):
    yield n
    for c in n.get("children",[]): yield from walk(c)
tree=list(walk(p.categories()))
for i,row in f.iterrows():
    if row.query_id: continue
    try:
        if row.query_type=="category":
            matches=[{"id":str(n["id"]),"title":n["name"]} for n in tree if n.get("name")==row.legacy_name]
        else:
            matches=p.suggestions(row.legacy_name)
            time.sleep(5)
        (out/(row.feature_id+".json")).write_text(json.dumps(matches,ensure_ascii=False))
        exact=[x for x in matches if x.get("title")==row.legacy_name and (row.query_type=="category" or x.get("type")=="Topic")]
        # Current exact labels are candidates, not verified historical IDs.
        f.loc[i,"status"]="unique_candidate" if len(exact)==1 else "needs_review"
        if len(exact)==1: f.loc[i,"query_id"]=str(exact[0].get("id",exact[0].get("mid","")))
    except Exception as e:
        f.loc[i,"status"]="request_failed"
        (out/"error.txt").write_text(str(e))
        break
    f.to_csv(out/"features_candidates.csv",index=False)
f.to_csv(out/"features_candidates.csv",index=False)
print(f.status.value_counts())

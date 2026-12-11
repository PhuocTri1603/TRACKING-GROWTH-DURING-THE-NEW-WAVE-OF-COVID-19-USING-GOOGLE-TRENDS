import pandas as pd
import json,time
from pathlib import Path
from pytrends.request import TrendReq
out=Path("nowcasting/output/registry");out.mkdir(parents=True,exist_ok=True)
checkpoint=out/"features_candidates.csv"
f=pd.read_csv(checkpoint if checkpoint.exists() else "nowcasting/config/features.csv",keep_default_na=False,dtype=str)
p=TrendReq(hl="en-US",tz=360,timeout=(10,30))
def walk(n):
    yield n
    for c in n.get("children",[]): yield from walk(c)
tree=list(walk(p.categories()))
for i,row in f.iterrows():
    if row.query_id or row.status=="needs_review": continue
    try:
        if row.query_type=="category":
            matches=[{"id":str(n["id"]),"title":n["name"]} for n in tree if n.get("name")==row.legacy_name]
        else:
            for attempt in range(3):
                try:
                    matches=p.suggestions(row.legacy_name)
                    break
                except Exception:
                    if attempt==2: raise
                    time.sleep(15*(attempt+1))
            time.sleep(5)
        (out/(row.feature_id+".json")).write_text(json.dumps(matches,ensure_ascii=False))
        exact=[x for x in matches if x.get("title")==row.legacy_name and (row.query_type=="category" or x.get("type")=="Topic")]
        # Current exact labels are candidates, not verified historical IDs.
        f.loc[i,"status"]="unique_candidate" if len(exact)==1 else "needs_review"
        if len(exact)==1: f.loc[i,"query_id"]=str(exact[0].get("id",exact[0].get("mid","")))
    except Exception as e:
        f.loc[i,"status"]="request_failed"
        with (out/"error.txt").open("a") as log: log.write(f"{row.feature_id}: {e}\n")
        f.to_csv(checkpoint,index=False)
        if "429" in str(e): break
        continue
    f.to_csv(out/"features_candidates.csv",index=False)
f.to_csv(out/"features_candidates.csv",index=False)
print(f.status.value_counts())

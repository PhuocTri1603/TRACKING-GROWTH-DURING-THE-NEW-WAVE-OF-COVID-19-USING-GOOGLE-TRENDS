import json
from pathlib import Path
from datetime import datetime, timezone
from pytrends.request import TrendReq
import pandas as pd
import time

OUT = Path("nowcasting/output/trends")
OUT.mkdir(parents=True, exist_ok=True)
status = {}
def save():
    (OUT/"status.json").write_text(json.dumps(status, indent=2))
def attempt(name, fn):
    try:
        result = fn()
        status[name] = {"status":"ok", "retrieved_at":datetime.now(timezone.utc).isoformat()}
        save()
        return result
    except Exception as exc:
        status[name] = {"status":"failed", "error":str(exc), "type":type(exc).__name__}
        save()
        return None
client = attempt("connection", lambda: TrendReq(hl="en-US", tz=360, timeout=(10,30)))
if client is not None:
    tree = attempt("categories", client.categories)
    if tree is not None:
        (OUT/"categories.json").write_text(json.dumps(tree,ensure_ascii=False))
        def walk(node, path=()):
            p=path+(node.get("name",""),)
            yield {"name":node.get("name"),"id":node.get("id"),"path":" / ".join(p)}
            for child in node.get("children",[]):
                yield from walk(child,p)
        cats=pd.DataFrame(list(walk(tree)))
        cats.to_csv(OUT/"category_tree.csv",index=False)
        registry=pd.read_csv("nowcasting/config/features.csv")
        candidates=registry.merge(cats,left_on="legacy_name",right_on="name",how="inner")
        candidates[candidates.query_type=="category"].to_csv(OUT/"category_candidates.csv",index=False)
    time.sleep(5)
    suggestions=attempt("topic_suggestions",lambda:client.suggestions("Unemployment"))
    if suggestions is not None:
        (OUT/"topic_candidates.json").write_text(json.dumps(suggestions,ensure_ascii=False))
    def fetch(name, kw, cat):
        params={"kw_list":kw,"cat":cat,"geo":"VN","timeframe":"today 3-m","gprop":""}
        client.build_payload(**params)
        df=client.interest_over_time()
        if df.empty:
            raise ValueError("Empty response")
        df.to_csv(OUT/(name+".csv"))
        (OUT/(name+"_request.json")).write_text(json.dumps(params))
    if tree is not None:
        match=cats[cats.name=="Shopping"]
        if len(match)==1:
            time.sleep(5)
            attempt("category_pilot",lambda:fetch("category_pilot",[""],int(match.iloc[0].id)))
        else:
            status["category_pilot"]={"status":"blocked","reason":"Shopping category not uniquely resolved"}
    if suggestions is not None:
        match=[x for x in suggestions if x.get("title")=="Unemployment" and x.get("type")=="Topic"]
        if len(match)==1:
            time.sleep(5)
            attempt("topic_pilot",lambda:fetch("topic_pilot",[match[0]["mid"]],0))
        else:
            status["topic_pilot"]={"status":"blocked","reason":"Topic not uniquely resolved"}
save()
print(json.dumps(status,indent=2))
if not all(status.get(k,{}).get("status")=="ok" for k in ["category_pilot","topic_pilot"]):
    raise SystemExit(1)

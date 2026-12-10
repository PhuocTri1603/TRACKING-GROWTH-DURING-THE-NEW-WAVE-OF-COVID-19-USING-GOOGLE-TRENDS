import json,unicodedata
from pathlib import Path
import pandas as pd
from pytrends.request import TrendReq
import time
out=Path("nowcasting/output/registry")
f=pd.read_csv(out/"features_candidates.csv",dtype=str,keep_default_na=False)
legacy=set("""/m/01kcnl /g/11f15dfhh7 /m/0d3fyv /m/0218w7 /g/11jg4ldpyf /m/0jt7xwz /g/11fl1rz2wz /m/03nw7w /m/08tqx8 /g/121k2p3x /m/02p18sk /m/0g_fl /g/11b63943yt /m/0h3p28z /m/08nwn8 /m/05y7_j /g/1211cg58 /m/07s_c /m/0k0pxrc /m/02p2c9s /m/088p1q /m/05c4t6r /m/01mxnf /m/033gpp /m/01vnp9 /g/1tdp5qx8 /g/11b6c41qzv /g/1tj2fh73 /m/04115t2 /g/11b5ypr_nn /m/0666d1 /m/09v3khf /g/11bwpqw8vr /g/12bmrxgtx /m/0gn3x3 /m/03gsy96 /m/0273t5w /m/01m123 /m/0dfm1w /m/025tgfr /m/02gyy_ /g/11c1wj020w /m/03rfz7 /m/01dnzs /g/11h1sqgm4 /m/0g8n5 /m/012qn2 /m/04n7dpf /m/02crs_ /g/121bk8gc /m/09jvc1 /g/11bbmr3x8s /m/06bmj /m/0dr8s9 /g/11j5frgy02 /m/04_1hv3 /m/0gz_4 /m/02yc2 /m/04lbbc /m/01hhz /m/0352k1 /m/01vjsq /m/0h1dr /g/1229dkk4 /m/01sr3q /g/121gd9s1 /m/03w7y7 /m/07k55_3 /m/087xfl /m/03h0typ /g/1ydw76zpn /m/02tp2m /m/08l37x /m/076zpk1 /m/0dllzkg""".split())
def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())
p=TrendReq(hl="en-US",tz=360,timeout=(10,30))
def walk(n):
    yield n
    for c in n.get("children",[]): yield from walk(c)
tree=list(walk(p.categories()))
review=[]
used=set(f.query_id)-{""}
for i,row in f.iterrows():
    if row.query_id: continue
    name=norm(row.legacy_name)
    candidates=[]
    if row.query_type=="category":
        candidates=[{"id":str(n["id"]),"title":n["name"]} for n in tree if norm(n["name"])==name or (len(name)>25 and norm(n["name"]).startswith(name))]
    else:
        file=out/(row.feature_id+".json")
        matches=json.loads(file.read_text()) if file.exists() else []
        candidates=[{"id":x["mid"],"title":x["title"]} for x in matches if x.get("mid") in legacy and norm(x.get("title",""))==name]
    unique={x["id"]:x for x in candidates if x["id"] not in used}
    if len(unique)==1:
        key=next(iter(unique))
        f.loc[i,["query_id","status"]]=[key,"unique_candidate"]
        used.add(key)
    review.append({"feature_id":row.feature_id,"legacy_name":row.legacy_name,"candidates":candidates,"selected":f.loc[i,"query_id"]})
f.to_csv(out/"features_candidates.csv",index=False)
(out/"reconciliation.json").write_text(json.dumps(review,ensure_ascii=False,indent=2))
(out/"legacy_mids.json").write_text(json.dumps(sorted(legacy)))
print(f.status.value_counts())

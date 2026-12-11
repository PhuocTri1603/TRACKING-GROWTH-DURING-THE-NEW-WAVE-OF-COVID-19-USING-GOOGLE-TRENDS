import argparse,json,time
from pathlib import Path
import pandas as pd
from pytrends.request import TrendReq
a=argparse.ArgumentParser()
a.add_argument("--geo",default="VN")
a.add_argument("--limit",type=int,default=10)
a.add_argument("--registry",default="nowcasting/output/registry/features_candidates.csv")
a.add_argument("--allow-candidates",action="store_true")
a.add_argument("--frequency",choices=["monthly","weekly"],default="monthly")
args=a.parse_args()
out=Path("nowcasting/output/raw")/args.geo
if args.frequency=="weekly": out=out/"weekly"
out.mkdir(parents=True,exist_ok=True)
f=pd.read_csv(args.registry,keep_default_na=False,dtype=str)
p=TrendReq(hl="en-US",tz=360,timeout=(10,30))
allowed=["verified"]+ (["unique_candidate"] if args.allow_candidates else [])
count=0
attempted=0
rate_limited=False
for row in f.itertuples():
    if row.status not in allowed or not row.query_id: continue
    dest=out/(row.feature_id+".csv")
    if dest.exists(): continue
    if attempted>=args.limit: break
    attempted+=1
    params=dict(kw_list=[""] if row.query_type=="category" else [row.query_id],cat=int(row.query_id) if row.query_type=="category" else 0,geo=args.geo,timeframe="2020-01-01 2026-12-10" if args.frequency=="monthly" else "2022-01-01 2026-12-10",gprop="")
    try:
        for attempt in range(3):
            try:
                p.build_payload(**params)
                d=p.interest_over_time()
                break
            except Exception as exc:
                if '429' in str(exc) or attempt==2: raise
                time.sleep(20*(attempt+1))
        if d.empty: raise ValueError("empty response")
        gaps=pd.Series(d.index).diff().dropna().dt.days
        expected=(27,32) if args.frequency=="monthly" else (7,7)
        if gaps.empty or not gaps.between(*expected).all(): raise ValueError("Unexpected frequency")
        d.to_csv(dest)
        dest.with_suffix(".json").write_text(json.dumps({"params":params,"status":row.status,"retrieved_at":pd.Timestamp.now(tz="UTC").isoformat()}))
        count+=1
        time.sleep(12)
    except Exception as e:
        (out/"error.json").write_text(json.dumps({"feature":row.feature_id,"error":str(e)}))
        if "429" in str(e):
            rate_limited=True
            break
        continue
print("new series",count,"attempted",attempted)
if rate_limited: raise SystemExit(75)
if count==0 and not list(out.glob("*.csv")): raise SystemExit("No eligible series")

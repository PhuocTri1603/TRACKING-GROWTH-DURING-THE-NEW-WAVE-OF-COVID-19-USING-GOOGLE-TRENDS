import argparse,json,time
from pathlib import Path
import pandas as pd
from pytrends.request import TrendReq
a=argparse.ArgumentParser()
a.add_argument("--refresh",action="store_true")
a.add_argument("--geo",default="VN")
a.add_argument("--limit",type=int,default=10)
a.add_argument("--registry",default="nowcasting/output/registry/features_candidates.csv")
a.add_argument("--allow-candidates",action="store_true")
a.add_argument("--topic-batch",type=int,choices=range(1,6),default=1)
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
today=pd.Timestamp.now(tz="UTC").normalize()
def due(r):
    dest=out/(r.feature_id+".csv")
    if not dest.exists(): return True
    if not args.refresh: return False
    try:
        meta=json.loads(dest.with_suffix(".json").read_text())
        return (today-pd.Timestamp(meta["retrieved_at"]).normalize()).days >= (7 if args.frequency=="weekly" else 28)
    except (ValueError,KeyError,OSError): return True
pending=[r for r in f.itertuples() if r.status in allowed and r.query_id and due(r)]
pending.sort(key=lambda r: (out/(r.feature_id+".csv")).exists())
topics=[r for r in pending if r.query_type=="topic"]
groups=[topics[i:i+args.topic_batch] for i in range(0,len(topics),args.topic_batch)]
groups += [[r] for r in pending if r.query_type=="category"]
groups.sort(key=lambda g: (out/(g[0].feature_id+".csv")).exists())
for group in groups:
    if attempted>=args.limit: break
    attempted+=1
    row=group[0]
    params=dict(kw_list=[""] if row.query_type=="category" else [r.query_id for r in group],cat=int(row.query_id) if row.query_type=="category" else 0,geo=args.geo,timeframe=("2020-01-01" if args.frequency=="monthly" else (today-pd.Timedelta(days=1819)).strftime("%Y-%m-%d"))+" "+today.strftime("%Y-%m-%d"),gprop="")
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
        for item in group:
            dest=out/(item.feature_id+".csv")
            if item.query_type=="topic":
                if item.query_id not in d.columns: continue
                series=d[item.query_id]
                # Do not accept all-zero or severely quantized grouped series.
                if len(group)>1 and (series.max()<20 or (series>0).sum()<len(series)*0.5):
                    continue
                cols=[item.query_id]+(["isPartial"] if "isPartial" in d else [])
                single=d[cols]
            else:
                single=d
            if dest.exists():
                old=pd.read_csv(dest,index_col=0,parse_dates=True)
                if single.index.min()>old.index.min() or single.index.max()<old.index.max():
                    print("Refresh would truncate history; retain old series",item.feature_id)
                    continue
            single.to_csv(dest)
            dest.with_suffix(".json").write_text(json.dumps({"params":params,"status":item.status,"normalization":"shared_request" if len(group)>1 else "single_request","retrieved_at":pd.Timestamp.now(tz="UTC").isoformat()}))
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

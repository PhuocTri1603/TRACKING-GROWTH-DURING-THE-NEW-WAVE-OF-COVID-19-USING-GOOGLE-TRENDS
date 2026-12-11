from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

root=Path("nowcasting")
out=root/"data/model"
bundle=joblib.load(out/"ann.joblib")
features=bundle["features"]
reg=pd.read_csv(root/"data/checkpoint/registry/features_candidates.csv",dtype=str).fillna("")
assert set(reg.legacy_name)==set(features) and len(reg)==161
raw=root/"data/checkpoint/raw"
results=[]
coverage=[]
for geo in bundle["countries"]:
    monthly={}
    weekly={}
    for row in reg.itertuples():
        # Candidate mappings are not yet authenticated against the thesis.
        if row.status!="verified": continue
        for freq,cols in [("monthly",monthly),("weekly",weekly)]:
            p=raw/geo/("weekly" if freq=="weekly" else "")/(row.feature_id+".csv")
            if not p.exists(): continue
            d=pd.read_csv(p,index_col=0,parse_dates=True)
            meta=json.loads(p.with_suffix(".json").read_text())
            params=meta["params"]
            if params["geo"]!=geo: continue
            if row.query_type=="topic" and params["kw_list"]!=[row.query_id]: continue
            if row.query_type=="category" and str(params["cat"])!=row.query_id: continue
            if "isPartial" in d: d=d[d.isPartial.astype(str).str.lower()!="true"]
            v=d.drop(columns=["isPartial"],errors="ignore")
            if len(v.columns)!=1 or v.empty: continue
            s=pd.to_numeric(v.iloc[:,0],errors="coerce")
            s.index=s.index.to_period("M" if freq=="monthly" else "W-SAT")
            if s.index.has_duplicates: continue
            s=s.reindex(pd.period_range(s.index.min(),s.index.max(),freq=s.index.freq))
            cols[row.legacy_name]=s
    quarterly={}
    for name,s in monthly.items():
        s=s[s.index<pd.Timestamp.today().to_period("M")]
        q=s.groupby(s.index.asfreq("Q")).agg(["mean","count"])
        quarterly[name]=q["mean"].where(q["count"]==3)
    for freq,cols,lag in [("quarterly",quarterly,4),("monthly",monthly,12),("weekly",weekly,52)]:
        coverage.append(dict(countries=geo,frequency=freq,available_features=len(cols)))
        if len(cols)!=161: continue
        x=pd.DataFrame(cols).reindex(columns=features).sort_index()
        x=np.log(x.where(x>0)).diff(lag)
        x=x.loc[np.isfinite(x).all(axis=1)]
        if x.empty: continue
        dates=x.index.to_timestamp(how="start" if freq!="quarterly" else "end").normalize()
        for c in bundle["countries"]: x[c]=float(c==geo)
        y=np.mean([m.predict(x) for m in bundle["models"]],axis=0)
        results.append(pd.DataFrame(dict(date=dates.strftime("%Y-%m-%d"),countries=geo,frequency=freq,nowcast=y,source="rolling_verified")))
old=pd.read_csv(out/"nowcasts.csv")
if results:
    new=pd.concat(results,ignore_index=True)
    old=pd.concat([old,new],ignore_index=True).drop_duplicates(["date","countries","frequency"],keep="last")
old.sort_values(["countries","frequency","date"]).to_csv(out/"nowcasts.csv",index=False)
pd.DataFrame(coverage).to_csv(out/"rolling_coverage.csv",index=False)
pd.read_csv(root/"data/adb/gdp_quarterly.csv").to_csv(out/"official_gdp.csv",index=False)
status=dict(verified_features=int(reg.status.eq("verified").sum()),new_predictions=sum(len(d) for d in results),total_predictions=len(old),updated_at=pd.Timestamp.now(tz="UTC").isoformat())
(out/"rolling_status.json").write_text(json.dumps(status,indent=2))
print(json.dumps(status,indent=2))

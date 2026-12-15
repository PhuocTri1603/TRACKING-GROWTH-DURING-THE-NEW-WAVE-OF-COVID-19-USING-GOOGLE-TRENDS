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
observed_masks={}
inputs=[]
coverage=[]
for geo in bundle["countries"]:
    monthly={}
    weekly={}
    for row in reg.itertuples():
        # Candidate mappings are not yet authenticated against the thesis.
        if row.status not in ("verified","unique_candidate"): continue
        for freq,cols in [("monthly",monthly),("weekly",weekly)]:
            p=raw/geo/("weekly" if freq=="weekly" else "")/(row.feature_id+".csv")
            if not p.exists(): continue
            d=pd.read_csv(p,index_col=0,parse_dates=True)
            if not p.with_suffix(".json").exists(): continue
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
        if not cols: continue
        x=pd.DataFrame(cols).reindex(columns=features).sort_index()
        x=np.log(x.where(x>0)).diff(lag).replace([np.inf,-np.inf],np.nan)
        observed_masks[(geo,freq)]=x.notna()
        observed=x.notna().sum(axis=1)
        archive=pd.read_csv({"quarterly":"qquarterly.csv","monthly":"qmonthly.csv","weekly":"qweekly.csv"}[freq])
        archive=archive[archive.countries.eq(geo)].copy()
        archive["date"]=pd.to_datetime(archive.date,format="mixed",dayfirst=True)
        archive=archive.sort_values("date")
        archive=archive.loc[np.isfinite(archive[features].astype(float)).all(axis=1)]
        if archive.empty: continue
        last=archive.iloc[-1]
        cutoff=last.date.to_period(x.index.freq)
        x=x.loc[x.index>cutoff]
        observed=observed.reindex(x.index)
        x=x.ffill().fillna(last[features].astype(float))
        x=x.loc[observed.gt(0)&np.isfinite(x).all(axis=1)]
        if x.empty: continue
        dates=x.index.to_timestamp(how="start" if freq!="quarterly" else "end").normalize()
        inputs.append((geo,freq,dates,x.copy(),observed.reindex(x.index)))

import hashlib
train=pd.read_csv("train1.csv")
train["date"]=pd.PeriodIndex(train.date,freq="Q").to_timestamp(how="end").strftime("%Y-%m-%d")
gdp=pd.read_csv(root/"data/adb/gdp_quarterly.csv")
extra=[]
for geo,freq,dates,x,observed in inputs:
    if freq!="quarterly": continue
    d=x.reset_index(drop=True)
    d["date"]=dates.strftime("%Y-%m-%d")
    d["countries"]=geo
    d=d.merge(gdp[["date","countries","growth"]],on=["date","countries"])
    extra.append(d)
if extra:
    train=pd.concat([train,*extra],ignore_index=True).drop_duplicates(["date","countries"],keep="first")
def design(x,geo):
    return pd.concat([x[features],pd.DataFrame({c:float(c==geo) for c in bundle["countries"]},index=x.index)],axis=1)
X=pd.concat([train[features],pd.DataFrame({c:train.countries.eq(c).astype(float) for c in bundle["countries"]})],axis=1)
signature=hashlib.sha256(train.to_csv(index=False).encode()).hexdigest()

def predict(x):
    return np.mean([m.predict(x) for m in bundle["models"]],axis=0)
dest=Path("nvidia-event-results")
dest.mkdir(exist_ok=True)
baseline=X.mean(axis=0).to_numpy()
rng=np.random.default_rng(42)
orders=[]
for _ in range(32):
    o=rng.permutation(len(baseline))
    orders.extend([o,o[::-1]])
saved=pd.read_csv(out/"nowcasts.csv")
rows=[]
for geo,freq,dates,x,observed in inputs:
    if freq!="weekly": continue
    z=design(x,geo)
    for i,date in enumerate(dates):
        if date<pd.Timestamp("2026-09-01"): continue
        point=z.iloc[i].to_numpy()
        n=len(point)
        phi=np.zeros(n)
        for order in orders:
            a=np.tile(baseline,(n+1,1))
            for k,j in enumerate(order): a[k+1:,j]=point[j]
            p=predict(pd.DataFrame(a,columns=z.columns))
            phi[order]+=np.diff(p)/len(orders)
        y=float(p[-1])
        assert abs(phi.sum()+p[0]-y)<1e-8
        ref=saved.loc[(saved.countries==geo)&(saved.frequency==freq)&(saved.date==date.strftime("%Y-%m-%d")),"nowcast"]
        assert len(ref)==1 and abs(float(ref.iloc[0])-y)<1e-6
        for j,name in enumerate(features):
            obs=bool(observed_masks[(geo,freq)].loc[x.index[i],name])
            rows.append(dict(country=geo,date=date.strftime("%Y-%m-%d"),feature=name,attention=float(point[j]) if obs else np.nan,shap=float(phi[j]),observed=obs,prediction=y))
d=pd.DataFrame(rows)
assert not d.empty and not d.duplicated(["country","date","feature"]).any()
d.to_csv(dest/"weekly_series.csv",index=False)
import plotly
from plotly.offline import get_plotlyjs
payload=d.to_json(orient="records").replace("</","<\\/")
html=Path("nowcasting/research/nvidia_explorer_template.html").read_text()
(dest/"nvidia_explorer.html").write_text(html.replace("/*PLOTLY*/",get_plotlyjs()).replace("/*DATA*/",payload))
print(d.groupby("country").agg(weeks=("date","nunique"),latest=("date","max"),observed=("observed","sum")).to_string())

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
dest=Path("ai-event-results")
dest.mkdir(exist_ok=True)
baseline=X.mean(axis=0).to_numpy()
rng=np.random.default_rng(42)
orders=[]
for _ in range(32):
    o=rng.permutation(len(baseline))
    orders.extend([o,o[::-1]])
saved=pd.read_csv(out/"nowcasts.csv")
events=pd.read_csv(root/"research/ai_events.csv")
rows=[]
for geo,freq,dates,x,observed in inputs:
    if freq not in ("weekly","monthly"): continue
    z=design(x,geo)
    for i,date in enumerate(dates):
        pdate=date.to_period("W-SAT" if freq=="weekly" else "M")
        matches=[]
        for e in events.itertuples():
            ep=pd.Timestamp(e.date).to_period(pdate.freq)
            k=pdate.ordinal-ep.ordinal
            if freq=="weekly" and e.date_status=="month_only_proxy_not_exact": continue
            if abs(k)<= (12 if freq=="weekly" else 3):
                matches.append((e.event,k))
        if not matches: continue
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
        for event,k in matches:
            for j,name in enumerate(z.columns):
                obs=bool(observed_masks[(geo,freq)].loc[x.index[i],name]) if name in features else True
                rows.append(dict(event=event,country=geo,frequency=freq,date=date,relative_period=k,feature=name,shap=phi[j],attention=point[j] if obs and name in features else np.nan,prediction=y))
d=pd.DataFrame(rows)
d.to_csv(dest/"event_panel.csv",index=False)
res=[]
dynamic=[]
for keys,q in d.groupby(["event","country","frequency","feature"]):
    event,geo,freq,feature=keys
    for h in ([4,12] if freq=="weekly" else [1,3]):
        pre=q[q.relative_period.between(-h,-1)]
        post=q[q.relative_period.between(1,h)]
        for outcome in ["attention","shap"]:
            a=pre[outcome].dropna(); b=post[outcome].dropna()
            res.append(dict(event=event,country=geo,frequency=freq,feature=feature,horizon=h,outcome=outcome,n_pre=len(a),n_post=len(b),delta=b.mean()-a.mean() if len(a)==len(b)==h else np.nan))
    ref=q[q.relative_period==-1]
    if len(ref)==1:
        for row in q.itertuples():
            dynamic.append(dict(event=event,country=geo,frequency=freq,feature=feature,k=row.relative_period,attention_change=row.attention-ref.attention.iloc[0],shap_change=row.shap-ref.shap.iloc[0]))
a=pd.DataFrame(res)
a.to_csv(dest/"event_changes.csv",index=False)
pd.DataFrame(dynamic).to_csv(dest/"dynamic_event_profiles.csv",index=False)
# Matched country-feature comparisons against tariff event, no imputed attention.
tar=a[a.event=="tariff_2025"].drop(columns="event").rename(columns={"delta":"tariff_delta"})
m=a[a.event!="tariff_2025"].merge(tar[["country","frequency","feature","horizon","outcome","tariff_delta"]],on=["country","frequency","feature","horizon","outcome"])
m["difference"]=m.delta-m.tariff_delta
m.to_csv(dest/"matched_tariff_comparison.csv",index=False)
print(a.groupby(["event","frequency","horizon","outcome"]).delta.count().to_string())

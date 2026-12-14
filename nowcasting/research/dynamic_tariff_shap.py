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
raw_inputs={}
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
    raw_inputs[(geo,"weekly")]=pd.DataFrame(weekly)
    raw_inputs[(geo,"monthly")]=pd.DataFrame(monthly)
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
dest=Path("dynamic-results")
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
    if geo not in ("VN","CN") or freq not in ("weekly","monthly"): continue
    z=design(x,geo)
    pre=("2025-01-05","2025-03-23") if freq=="weekly" else ("2025-01-01","2025-03-01")
    post=("2025-04-06","2025-06-22") if freq=="weekly" else ("2025-04-01","2025-06-01")
    for i,date in enumerate(dates.strftime("%Y-%m-%d")):
        period="pre" if pre[0]<=date<=pre[1] else "post" if post[0]<=date<=post[1] else None
        if period is None:
            if freq=="weekly" and date=="2025-03-30": period="event"
            else: continue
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
        ref=saved.loc[(saved.countries==geo)&(saved.frequency==freq)&(saved.date==date),"nowcast"]
        assert len(ref)==1 and abs(float(ref.iloc[0])-y)<1e-6,(geo,freq,date,y,ref.tolist())
        for j,name in enumerate(z.columns):
            rows.append(dict(country=geo,frequency=freq,date=date,period=period,feature=name,shap=phi[j],input=point[j],observed_count=int(observed.iloc[i]),prediction=y,baseline=float(p[0])))
d=pd.DataFrame(rows)
assert len(d)==62*183,len(d)
d.to_csv(dest/"shap_long.csv",index=False)
a=d[d.period!="event"].groupby(["frequency","country","feature","period"]).shap.mean().unstack()
a["delta"]=a.post-a.pre
b=a.delta.unstack("country")
b["difference"]=b.VN-b.CN
b.to_csv(dest/"decomposition.csv")
for freq in ("weekly","monthly"):
    t=b.loc[freq].sort_values("difference")
    print(freq,"total",t.difference.sum())
    print(t.head(12).to_string())
    print(t.tail(12).to_string())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
focus=["Agriculture & Forestry","Hotels & Accommodations","Agricultural Equipment","Jobs","Government"]
d=d[d.feature.isin(focus)].copy()
def lookup(row,mask=False):
    source=(observed_masks if mask else raw_inputs)[(row.country,row.frequency)]
    period=pd.Timestamp(row.date).to_period("W-SAT" if row.frequency=="weekly" else "M")
    if row.feature not in source or period not in source.index: return False if mask else np.nan
    return source.at[period,row.feature]
d["raw_svi"]=d.apply(lookup,axis=1)
d["observed_yoy"]=d.apply(lambda r:lookup(r,True),axis=1)
d["date"]=pd.to_datetime(d.date)
d.to_csv(dest/"dynamic_focus.csv",index=False)
for freq in ("weekly","monthly"):
    for feature in focus:
        t=d[(d.frequency==freq)&(d.feature==feature)]
        fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True)
        for country in ("VN","CN"):
            u=t[t.country==country].sort_values("date")
            axes[0].plot(u.date,u.raw_svi,marker="o",label=country)
            axes[1].plot(u.date,u.input,marker="o",label=country)
            missing=u[~u.observed_yoy]
            axes[1].scatter(missing.date,missing.input,marker="x",color="black")
            axes[2].plot(u.date,u.shap,marker="o",label=country)
        for ax,label in zip(axes,["Raw SVI (within-country scale)","ANN input: log YoY (x = imputed)","Signed SHAP (pp)"]):
            ax.axvline(pd.Timestamp("2025-04-02"),color="red",linestyle="--")
            ax.set_ylabel(label)
            ax.legend()
        fig.suptitle(feature+" | "+freq)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(dest/(freq+"-"+focus.index(feature).__str__()+".png"),dpi=150)
        plt.close(fig)
        p=t.pivot(index="date",columns="country",values="shap")
        p["gap"]=p.VN-p.CN
        print("DYNAMIC",freq,feature)
        print(p.round(4).to_string())
        print("OBSERVED",t.groupby(["country","period"]).observed_yoy.agg(["sum","count"]).to_string())

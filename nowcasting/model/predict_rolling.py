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
from sklearn.neural_network import MLPRegressor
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
if extra and len(train)>1403 and bundle.get("training_signature")!=signature:
    bundle["models"]=[MLPRegressor(hidden_layer_sizes=(300,10),solver="adam",activation="relu",learning_rate_init=.001,tol=1e-4,max_iter=7000,early_stopping=True,random_state=seed).fit(X,train.growth) for seed in range(0,5000,1000)]
    bundle["training_signature"]=signature
    bundle["training_rows"]=len(train)
    joblib.dump(bundle,out/"ann.joblib")
def predict(x):
    return np.mean([m.predict(x) for m in bundle["models"]],axis=0)
# Sampled permutation Shapley: four antithetic pairs against one training reference.
# Latest observation per economy/frequency only, with explicit baseline.
baseline=X.mean(axis=0).to_numpy()
rng=np.random.default_rng(42)
shap_rows=[]
for geo,freq,dates,x,observed in inputs:
    z=design(x,geo)
    y=predict(z)
    results.append(pd.DataFrame(dict(date=dates.strftime("%Y-%m-%d"),countries=geo,frequency=freq,nowcast=y,source="rolling_provisional")))
    point=z.iloc[-1].to_numpy()
    n=len(point)
    orders=[]
    for _ in range(4):
        order=rng.permutation(n)
        orders.extend([order,order[::-1]])
    paths=[]
    for order in orders:
        a=np.tile(baseline,(n+1,1))
        for k,j in enumerate(order): a[k+1:,j]=point[j]
        paths.append(a)
    p=predict(pd.DataFrame(np.concatenate(paths),columns=z.columns)).reshape(len(orders),n+1)
    phi=np.zeros(n)
    for order,vals in zip(orders,p): phi[order]+=np.diff(vals)/len(orders)
    shap_rows.append(dict(countries=geo,frequency=freq,date=dates[-1].strftime("%Y-%m-%d"),features=features,values=phi[:len(features)].tolist(),baseline=float(p[0,0]),country_contribution=float(phi[len(features):].sum()),nowcast=float(y[-1]),source="rolling_provisional",method="sampled_permutation_8_mean_reference"))
(out/"rolling_shap.json").write_text(json.dumps(shap_rows,allow_nan=False))
print("Training rows:",len(train),"Latest SHAP explanations:",len(shap_rows))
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

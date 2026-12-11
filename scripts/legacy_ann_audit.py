import hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.neural_network import MLPRegressor
from statsmodels.tsa.ar_model import AutoReg

out=Path("audit-output"); out.mkdir(exist_ok=True)
report={"python":platform.python_version(),"sklearn":sklearn.__version__,"pandas":pd.__version__,"files":{},"comparisons":{}}
def save():
    (out/"audit.json").write_text(json.dumps(report,indent=2,default=str))
def load(path, freq):
    d=pd.read_csv(path)
    dates=pd.to_datetime(d.date,format="%Y-%m-%d" if freq=="Q" else "%d/%m/%Y",errors="coerce")
    # The training labels are calendar quarters (e.g. 2021Q1), not ISO dates.
    quarter_dates=pd.to_datetime(pd.PeriodIndex(d.date.astype(str),freq="Q").to_timestamp(how="end").normalize(),errors="coerce") if path=="train1.csv" or path.endswith("/qshapley.csv") else None
    if quarter_dates is not None: dates=dates.fillna(pd.Series(quarter_dates,index=d.index))
    dates=dates.fillna(pd.to_datetime(d.date,format="%Y-%m-%d",errors="coerce"))
    report["files"][path]={"sha256":hashlib.sha256(Path(path).read_bytes()).hexdigest(),"shape":list(d.shape),"countries":sorted(d.countries.dropna().unique()),"start":str(dates.min()),"end":str(dates.max()),"invalid_dates":int(dates.isna().sum()),"duplicate_keys":int(d.assign(date=dates).duplicated(["date","countries"]).sum()),"missing_cells":int(d.isna().sum().sum()),"missing_rows":int(d.isna().any(axis=1).sum())}
    save()
    if dates.isna().any(): raise ValueError("Unparsed dates: "+path)
    d.date=dates
    return d
train=load("train1.csv","Q")
inputs={f:load(p,f) for f,p in {"Q":"qquarterly.csv","M":"qmonthly.csv","W":"qweekly.csv"}.items()}
archives={f:load(p,f) for f,p in {"Q":"Result/qtracker1.csv","M":"Result/mtracker.csv","W":"Result/wtracker1.csv"}.items()}
for p in Path("Result").glob("*shapley.csv"):
    load(str(p),"Q" if p.name.startswith("q") else "M" if p.name.startswith("m") else "W")
def design(d, drop=False):
    d=d.join(pd.get_dummies(d.countries))
    if drop: d=d.dropna()
    return d.set_index(["date","countries"])
t=design(train); X=t.iloc[:,1:]; y=t.iloc[:,0]
assert y.name=="growth"
models=[]
for i in range(5):
    m=MLPRegressor(hidden_layer_sizes=(300,10),solver="adam",activation="relu",learning_rate_init=.001,tol=1e-4,max_iter=7000,early_stopping=True,random_state=i*1000)
    m.fit(X,y); models.append(m)
    print("member",i,"iterations",m.n_iter_,flush=True)
report["iterations"]=[m.n_iter_ for m in models]; save()
for f,d in inputs.items():
    a=design(d,True)
    if list(a.columns)!=list(X.columns):
        report["comparisons"][f]={"blocked":"feature order mismatch","missing":list(set(X)-set(a)),"extra":list(set(a)-set(X))}; save(); continue
    pred=np.mean([m.predict(a) for m in models],axis=0)
    p=a.index.to_frame(index=False); p["reproduced"]=pred
    p.to_csv(out/f"{f}_predictions.csv",index=False)
    old=archives[f]
    z=p.merge(old,on=["date","countries"],validate="one_to_one")
    e=z.reproduced-z.tracker
    report["comparisons"][f]={"predicted":len(p),"archived":len(old),"matched":len(z),"rmse_difference":float(np.sqrt(np.mean(e**2))),"mae_difference":float(e.abs().mean()),"max_abs_difference":float(e.abs().max()),"correlation":float(z.reproduced.corr(z.tracker)),"within_1e-6":int((e.abs()<=1e-6).sum())}
    z.to_csv(out/f"{f}_comparison.csv",index=False); save()
    if f=="Q":
        q=z.merge(train[["date","countries","growth"]],on=["date","countries"],validate="one_to_one")
        rows=[]
        for country,g in q.groupby("countries"):
            g=g.sort_values("date").set_index("date")
            if len(g)<=10: continue
            g["ar"]=AutoReg(g.growth,4).fit().predict()
            for label,start,end in [("all","2005-01-01","2021-09-30"),("crisis","2008-10-01","2010-12-31"),("covid","2020-01-01","2021-09-30")]:
                h=g.loc[start:end].dropna(subset=["ar","growth","tracker","reproduced"])
                if h.empty: continue
                rm=lambda col:float(np.sqrt(np.mean((h.growth-h[col])**2)))
                rows.append({"country":country,"period":label,"n":len(h),"archived_rmse":rm("tracker"),"rerun_rmse":rm("reproduced"),"ar_rmse":rm("ar")})
        pd.DataFrame(rows).to_csv(out/"rmse_diagnostic.csv",index=False)
# Monthly discrepancy diagnostics; no changes to model or archive.
z=pd.read_csv(out/"M_comparison.csv",parse_dates=["date"])
z["error"]=z.reproduced-z.tracker
z["year"]=z.date.dt.year
z["month"]=z.date.dt.month
def metrics(g):
    e=g.error
    return pd.Series({"n":len(g),"bias":e.mean(),"mae":e.abs().mean(),"rmse":np.sqrt((e**2).mean()),"max_abs":e.abs().max(),"corr":g.reproduced.corr(g.tracker)})
for key in ["countries","year","month"]:
    a=z.groupby(key).apply(metrics)
    a.to_csv(out/f"monthly_by_{key}.csv")
    print("MONTHLY BY",key,a.to_string(),flush=True)
lags=[]
for lag in range(-3,4):
    a=z.sort_values(["countries","date"]).copy()
    a["reproduced"]=a.groupby("countries").reproduced.shift(lag)
    a=a.dropna(subset=["reproduced"]); a["error"]=a.reproduced-a.tracker
    lags.append({"lag":lag,**metrics(a).to_dict()})
print("MONTHLY LAGS",pd.DataFrame(lags).to_string(index=False))
pd.DataFrame(lags).to_csv(out/"monthly_lags.csv",index=False)
# Check affine relationship and quarterly aggregation, diagnostic only.
slope,intercept=np.polyfit(z.reproduced,z.tracker,1)
print("MONTHLY AFFINE",slope,intercept,"residual RMSE",np.sqrt(np.mean((slope*z.reproduced+intercept-z.tracker)**2)))
z["quarter"]=z.date.dt.to_period("Q")
a=z.groupby(["countries","quarter"])[["reproduced","tracker"]].mean().reset_index()
q=pd.read_csv(out/"Q_comparison.csv",parse_dates=["date"])
q["quarter"]=q.date.dt.to_period("Q")
a=a.merge(q[["countries","quarter","tracker"]].rename(columns={"tracker":"quarter_tracker"}),on=["countries","quarter"])
for c in ["reproduced","tracker"]:
    print("MONTHLY AGGREGATION",c,np.sqrt(np.mean((a[c]-a.quarter_tracker)**2)))
# Reconstruct all three original RMSE measures on the available matched GDP sample.
d=pd.read_csv(out/"rmse_diagnostic.csv")
q=pd.read_csv(out/"Q_comparison.csv",parse_dates=["date"]).merge(train[["date","countries","growth"]],on=["date","countries"])
rows=[]
for country,g in q.groupby("countries"):
    g=g.sort_values("date").set_index("date")
    if len(g)<=10: continue
    g["ar"]=AutoReg(g.growth,4).fit().predict()
    for label,start,end in [("all","2005-01-01","2021-09-30"),("crisis","2008-10-01","2010-12-31"),("covid","2020-01-01","2021-09-30")]:
        h=g.loc[start:end].dropna(subset=["ar","growth","tracker","reproduced"])
        if h.empty: continue
        rm=lambda c:np.sqrt(np.mean((h.growth-h[c])**2))
        for source in ["tracker","reproduced"]:
            u=rm(source)
            rows.append({"country":country,"period":label,"source":source,"n":len(h),"unadjusted":u,"standardised":u/np.std(h.growth),"relative_ar4":u/rm("ar")})
a=pd.DataFrame(rows); a.to_csv(out/"rmse_three_measures.csv",index=False)
print("RMSE RECONSTRUCTION",a[a.source=="reproduced"].to_string(index=False))
# Expose workbook cells and thesis passages in logs for direct review.
book=pd.ExcelFile("Result/RSMEs.xlsx")
for sheet in book.sheet_names:
    b=pd.read_excel(book,sheet_name=sheet,header=None)
    print("ARCHIVED RMSE WORKBOOK",sheet,b.shape,b.to_string(index=False,header=False))
lines=(out/"thesis.txt").read_text(errors="replace").splitlines()
hits=[i for i,line in enumerate(lines) if any(k in line.lower() for k in ["rmse","root mean square","autoregressive","hidden layer","monthly tracker","ensemble","standardised","standardized"])]
selected=set(j for i in hits for j in range(max(0,i-3),min(len(lines),i+8)))
print("THESIS EXCERPTS")
for i in sorted(selected): print(f"{i+1}: {lines[i]}")
print(json.dumps(report,indent=2,default=str))

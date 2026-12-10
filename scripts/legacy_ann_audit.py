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
print(json.dumps(report,indent=2,default=str))

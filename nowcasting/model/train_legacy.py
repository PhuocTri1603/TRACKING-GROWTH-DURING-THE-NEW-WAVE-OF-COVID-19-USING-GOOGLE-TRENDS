from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.neural_network import MLPRegressor

root=Path("nowcasting")
out=root/"data/model"
out.mkdir(parents=True,exist_ok=True)
train=pd.read_csv("train1.csv")
features=[c for c in train if c not in ["date","countries","growth"]]
countries=sorted(train.countries.unique())
assert len(features)==161 and len(countries)==22
def design(d):
    if not d.countries.isin(countries).all(): raise ValueError("Unknown economy")
    x=d[features].astype(float)
    for c in countries: x[c]=(d.countries==c).astype(float)
    return x
X=design(train)
y=train.growth.astype(float)
assert np.isfinite(X).all().all() and np.isfinite(y).all()
models=[]
for seed in range(0,5000,1000):
    model=MLPRegressor(hidden_layer_sizes=(300,10),solver="adam",activation="relu",learning_rate_init=.001,tol=1e-4,max_iter=7000,early_stopping=True,random_state=seed)
    models.append(model.fit(X,y))
joblib.dump(dict(models=models,features=features,countries=countries),out/"ann.joblib")
def predict(d,frequency,source):
    x=design(d)
    valid=np.isfinite(x).all(axis=1)
    d=d.loc[valid].copy()
    x=x.loc[valid]
    d["nowcast"]=np.mean([m.predict(x) for m in models],axis=0) if len(x) else np.array([])
    d["frequency"]=frequency
    d["source"]=source
    return d[["date","countries","frequency","nowcast","source"]]
results=[]
for freq,file in [("quarterly","qquarterly.csv"),("monthly","qmonthly.csv"),("weekly","qweekly.csv")]:
    d=pd.read_csv(file)
    d["date"]=pd.to_datetime(d.date,format="mixed",dayfirst=True,errors="raise").dt.strftime("%Y-%m-%d")
    results.append(predict(d,freq,"legacy_thesis"))
pred=pd.concat(results,ignore_index=True)
pred.to_csv(out/"nowcasts.csv",index=False)
gdp=pd.read_csv(root/"data/adb/gdp_quarterly.csv")
gdp.to_csv(out/"official_gdp.csv",index=False)
meta=dict(training_rows=len(train),features=len(features),countries=len(countries),training_end=str(train.date.max()),predictions=pred.groupby("frequency").size().to_dict(),model="legacy_ann_ensemble",updated_trends_used=False,training_metrics="not out-of-sample")
(out/"metadata.json").write_text(json.dumps(meta,indent=2))
print(json.dumps(meta,indent=2))

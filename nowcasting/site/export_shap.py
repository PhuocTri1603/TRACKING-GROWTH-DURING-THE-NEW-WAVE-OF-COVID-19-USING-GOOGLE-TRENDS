import json
from pathlib import Path
import pandas as pd
import numpy as np

out=Path("_site/data/shap")
out.mkdir(parents=True,exist_ok=True)
features=pd.read_csv("nowcasting/config/features.csv").legacy_name.tolist()
for freq,file in [("quarterly","qshapley.csv"),("monthly","mshapley.csv"),("weekly","wpadshapley.csv")]:
    d=pd.read_csv(Path("Result")/file)
    assert set(features).issubset(d.columns)
    if freq=="quarterly":
        d["date"]=pd.PeriodIndex(d.date,freq="Q").to_timestamp(how="end").normalize()
    else:
        d["date"]=pd.to_datetime(d.date,format="mixed",dayfirst=True)
    d=d.dropna(subset=["date","countries"])
    for geo,g in d.groupby("countries"):
        g=g.sort_values("date")
        a=g[features].to_numpy(dtype=float)
        valid=np.isfinite(a).all(axis=1)
        g=g.loc[valid]
        a=a[valid]
        payload=dict(features=features,dates=g.date.dt.strftime("%Y-%m-%d").tolist(),values=a.round(6).tolist(),source="original_thesis_archive")
        (out/f"{freq}-{geo}.json").write_text(json.dumps(payload,allow_nan=False,separators=(",",":")))
    print(freq,len(d))

from pathlib import Path
import pandas as pd
import numpy as np
root=Path("nowcasting")
reg=pd.read_csv(root/"data/checkpoint/registry/features_candidates.csv",dtype=str).fillna("")
gdp=pd.read_csv(root/"data/adb/gdp_quarterly.csv",parse_dates=["date"])
raw=root/"data/checkpoint/raw"
out=root/"data/processed"
out.mkdir(parents=True,exist_ok=True)
coverage=[]
panels=[]
for geo in pd.read_csv(root/"config/economies.csv").geo:
    columns={}
    for row in reg.itertuples():
        for freq in ["monthly","weekly"]:
            p=raw/geo/("weekly" if freq=="weekly" else "")/(row.feature_id+".csv")
            n=0
            if p.exists():
                d=pd.read_csv(p,index_col=0,parse_dates=True)
                vals=d.drop(columns=["isPartial"],errors="ignore")
                if len(vals.columns)==1:
                    s=pd.to_numeric(vals.iloc[:,0],errors="coerce")
                    if "isPartial" in d: s=s[d.isPartial.astype(str).str.lower()!="true"]
                    n=int(s.notna().sum())
                    if freq=="monthly":
                        s.index=s.index.to_period("M")
                        s=s[s.index < pd.Timestamp.today().to_period("M")]
                        q=s.groupby(s.index.asfreq("Q")).agg(["mean","count"])
                        q=q["mean"].where(q["count"]==3)
                        q=q.reindex(pd.period_range(q.index.min(),q.index.max(),freq="Q"))
                        columns[row.feature_id]=np.log(q.where(q>0)).diff(4)
            coverage.append(dict(countries=geo,feature_id=row.feature_id,frequency=freq,observations=n,registry_status=row.status))
    if columns:
        panel=pd.DataFrame(columns).reindex(columns=reg.feature_id)
        panel.index=panel.index.to_timestamp(how="end").normalize()
        panel.index.name="date"
        panel["countries"]=geo
        panels.append(panel.reset_index())
pd.DataFrame(coverage).to_csv(out/"trends_coverage.csv",index=False)
if panels:
    panel=pd.concat(panels,ignore_index=True)
    gdp.merge(panel,on=["date","countries"],how="left",validate="one_to_one").to_csv(out/"gdp_trends_quarterly.csv",index=False)

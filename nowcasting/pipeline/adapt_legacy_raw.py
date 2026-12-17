"""Offline adapter: preserve existing candidate policy; quarantine conflicting IDs."""
import json
from pathlib import Path
import pandas as pd
import numpy as np

root = Path("nowcasting/data")
reg = pd.read_csv(root/"legacy_mapping_audit.csv", dtype=str).fillna("")
assert len(reg)==161 and reg.legacy_name.tolist()==pd.read_csv("train1.csv",nrows=0).columns[3:].tolist()
assert reg.feature_id.is_unique
report=[]
for row in reg.itertuples():
    eligible = row.status in ("verified","unique_candidate") and (row.query_type=="category" or row.query_id==row.original_order_mid)
    if not eligible:
        report.append(dict(feature_id=row.feature_id,status="mapping_pending"))
        continue
    for geo_dir in sorted((root/"legacy_raw").iterdir()):
        if not geo_dir.is_dir() or len(geo_dir.name)!=2: continue
        geo=geo_dir.name
        for freq in ("weekly","monthly"):
            folder=geo_dir/freq/row.query_type/row.query_id.strip("/").replace("/","_")
            dest=root/"checkpoint/raw"/geo/("weekly" if freq=="weekly" else "")/(row.feature_id+".csv")
            for src in sorted(folder.glob("*.csv"),reverse=True):
                try:
                    d=pd.read_csv(src,index_col=0,parse_dates=True)
                    if not isinstance(d.index,pd.DatetimeIndex) or d.index.hasnans or d.index.has_duplicates or not d.index.is_monotonic_increasing: continue
                    if "isPartial" not in d: continue
                    v=d.drop(columns="isPartial")
                    if len(v.columns)!=1 or d.empty: continue
                    if row.query_type=="topic" and v.columns[0]!=row.query_id: continue
                    x=pd.to_numeric(v.iloc[:,0],errors="coerce")
                    if not np.isfinite(x).all() or not x.between(0,100).all(): continue
                    complete=d.loc[d.isPartial.astype(str).str.lower().eq("false")]
                    if complete.empty: continue
                    periods=complete.index.to_period("W-SAT" if freq=="weekly" else "M")
                    if periods.has_duplicates or len(periods)<(53 if freq=="weekly" else 13): continue
                    if len(periods)!=len(pd.period_range(periods.min(),periods.max(),freq=periods.freq)): continue
                    if dest.exists():
                        old=pd.read_csv(dest,index_col=0,parse_dates=True)
                        if "isPartial" in old: old=old.loc[old.isPartial.astype(str).str.lower().ne("true")]
                        if not old.empty and (complete.index.min()>old.index.min() or complete.index.max()<old.index.max()): continue
                    meta_path=dest.with_suffix(".json")
                    stamp=pd.to_datetime(src.stem,format="%Y%m%dT%H%M%SZ",utc=True)
                    if meta_path.exists():
                        oldmeta=json.loads(meta_path.read_text())
                        oldstamp=pd.to_datetime(oldmeta.get("retrieved_at"),utc=True,errors="coerce")
                        if pd.notna(oldstamp) and stamp<=oldstamp: break
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    d.to_csv(dest)
                    meta=dict(params=dict(geo=geo,kw_list=[row.query_id] if row.query_type=="topic" else [""],cat=int(row.query_id) if row.query_type=="category" else 0,gprop=""),retrieved_at=stamp.isoformat(),status="success",normalization="singleton_snapshot",source=str(src),mapping_evidence=row.mapping_evidence)
                    meta_path.write_text(json.dumps(meta,indent=2))
                    report.append(dict(feature_id=row.feature_id,geo=geo,frequency=freq,status="adapted",source=str(src)))
                    break
                except (ValueError, OSError, KeyError, TypeError, pd.errors.ParserError):
                    continue
pd.DataFrame(report).to_csv(root/"legacy_adapter_report.csv",index=False)
print(pd.DataFrame(report).status.value_counts().to_string())

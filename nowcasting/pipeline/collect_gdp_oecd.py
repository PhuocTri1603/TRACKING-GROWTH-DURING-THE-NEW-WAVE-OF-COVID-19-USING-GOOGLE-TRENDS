import requests
from pathlib import Path
import pandas as pd
from io import StringIO
import json
out=Path("nowcasting/output/gdp");out.mkdir(parents=True,exist_ok=True)
# OECD quarterly national accounts: retrieve data with labels and preserve original units.
url="https://sdmx.oecd.org/public/rest/v1/data/OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA,1.0/"
status={}
for geo in ["AUS","JPN","KOR","NZL","VNM"]:
    try:
        r=requests.get(url+geo+".Q.......",params={"startPeriod":"2019-Q1"},headers={"Accept":"application/vnd.sdmx.data+csv;version=2.0.0"},timeout=90)
        r.raise_for_status()
        d=pd.read_csv(StringIO(r.text))
        if "OBS_VALUE" not in d or d.empty: raise ValueError("No observations")
        d.to_csv(out/(geo+"_qna_raw.csv"),index=False)
        status[geo]={"rows":len(d),"status":"raw_unfiltered"}
    except Exception as e: status[geo]={"status":"failed","error":str(e)}
    (out/"oecd_status.json").write_text(json.dumps(status,indent=2))
for geo in ["AUS","JPN","KOR","NZL"]:
    if status[geo]["status"]=="raw_unfiltered": continue
    try:
        sid="NAEXKP01"+geo+"Q659S"
        resp=requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",params={"id":sid,"cosd":"2019-01-01"},timeout=60)
        resp.raise_for_status()
        d=pd.read_csv(StringIO(resp.text))
        if sid not in d or pd.to_numeric(d[sid],errors="coerce").notna().sum()==0: raise ValueError("No numeric observations")
        d.to_csv(out/(geo+"_fred_raw.csv"),index=False)
        status[geo]={"status":"raw_unfiltered","source":"FRED","series":sid,"rows":len(d),"note":"Verify series definition before integration"}
    except Exception as e: status[geo]["fallback_error"]=str(e)
(out/"oecd_status.json").write_text(json.dumps(status,indent=2))
print(status)
if not any(x["status"]=="raw_unfiltered" for x in status.values()): raise SystemExit(1)

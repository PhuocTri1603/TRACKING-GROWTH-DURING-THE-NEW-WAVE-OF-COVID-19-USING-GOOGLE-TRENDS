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
        r=requests.get(url+geo+".Q.......",params={"startPeriod":"2020-Q1","format":"csvfile-with-labels"},timeout=90)
        r.raise_for_status()
        d=pd.read_csv(StringIO(r.text))
        if "OBS_VALUE" not in d or d.empty: raise ValueError("No observations")
        d.to_csv(out/(geo+"_qna_raw.csv"),index=False)
        status[geo]={"rows":len(d),"status":"raw_unfiltered"}
    except Exception as e: status[geo]={"status":"failed","error":str(e)}
    (out/"oecd_status.json").write_text(json.dumps(status,indent=2))
print(status)
if not any(x["status"]=="raw_unfiltered" for x in status.values()): raise SystemExit(1)

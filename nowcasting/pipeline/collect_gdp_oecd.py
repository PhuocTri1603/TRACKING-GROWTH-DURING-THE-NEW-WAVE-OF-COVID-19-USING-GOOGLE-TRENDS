import requests,json
import pandas as pd
from pathlib import Path
from io import StringIO
out=Path("nowcasting/output/gdp");out.mkdir(parents=True,exist_ok=True)
status={}
base="https://sdmx.oecd.org/public/rest/v1/data/OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA_EXPENDITURE_GROWTH_OECD,1.1/"
try:
    r=requests.get(base+"Q..AUS+JPN+KOR+NZL.S1..B1GQ......G1.",params={"startPeriod":"2019-Q1","format":"csvfile"},timeout=90)
    r.raise_for_status()
    d=pd.read_csv(StringIO(r.text))
    if d.empty or "OBS_VALUE" not in d: raise ValueError("No observations")
    d.to_csv(out/"oecd_qoq_raw.csv",index=False)
    status["OECD"]={"status":"raw_qoq_requires_review","rows":len(d),"url":r.url}
except Exception as e: status["OECD"]={"status":"failed","error":str(e)}
# Discover actual quarterly GDP series rather than guess identifiers.
for geo in ["VN","AU","JP","KR","NZ"]:
    try:
        r=requests.get("https://api.db.nomics.world/v22/series/IMF/IFS",params={"q":geo+" GDP","limit":100,"observations":0},timeout=60)
        r.raise_for_status()
        docs=r.json().get("series",{}).get("docs",[])
        (out/(geo+"_imf_candidates.json")).write_text(json.dumps(docs,indent=2))
        status[geo]={"status":"metadata_only","candidates":len(docs)}
    except Exception as e: status[geo]={"status":"failed","error":str(e)}
(out/"oecd_status.json").write_text(json.dumps(status,indent=2))
print(status)
if status["OECD"]["status"]=="failed": raise SystemExit(1)

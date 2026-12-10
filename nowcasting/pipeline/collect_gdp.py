"""Probe IMF SDMX 2.1 quarterly real GDP via DBnomics mirror; no imputation."""
import json
from pathlib import Path
import requests
import pandas as pd
from datetime import datetime, timezone

out=Path("nowcasting/output/gdp")
out.mkdir(parents=True,exist_ok=True)
# OECD quarterly national accounts via DBnomics discovery: inspect metadata,
# do not assume series keys, units or seasonal adjustment.
url="https://api.db.nomics.world/v22/series/IMF/IFS"
status={"source":url,"retrieved_at":datetime.now(timezone.utc).isoformat()}
try:
    r=requests.get(url,params={"limit":1,"observations":0},timeout=45)
    r.raise_for_status()
    data=r.json()
    (out/"source_metadata.json").write_text(json.dumps(data,indent=2))
    status["status"]="metadata_only"
    status["note"]="Series codes and GDP units require verification before collection."
except Exception as exc:
    status.update(status="failed",error=str(exc))
(out/"status.json").write_text(json.dumps(status,indent=2))
print(json.dumps(status,indent=2))
if status["status"]=="failed": raise SystemExit(1)

"""Discover ADB quarterly national accounts and normalize verified GDP YoY exports."""
import argparse
import json
import re
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://kidb.adb.org/api/v5/sdmx/data/ADB,DF_NA/"
ARIC = "https://aric.adb.org/macroindicators/userdefined"

def normalize(frame):
    required = {"countries", "quarter", "growth"}
    if not required.issubset(frame.columns):
        raise ValueError("Expected countries,quarter,growth; map the verified ARIC export first")
    d = frame[list(sorted(required))].copy()
    allowed = set(pd.read_csv(ROOT / "config/economies.csv").geo)
    if not set(d.countries).issubset(allowed):
        raise ValueError("Unknown economy code")
    if not d.quarter.astype(str).str.fullmatch(r"\d{4}-Q[1-4]").all():
        raise ValueError("Expected YYYY-Qn")
    d["growth"] = pd.to_numeric(d.growth, errors="raise")
    d = d.dropna(subset=["growth"])
    d["date"] = pd.PeriodIndex(d.quarter, freq="Q").to_timestamp(how="end").normalize()
    d = d[d.date.dt.year.ge(2005) & d.date.le(pd.Timestamp.today().normalize())]
    if d.duplicated(["countries","date"]).any() or d.empty:
        raise ValueError("Duplicate keys or empty dataset")
    d["source"] = "ADB ARIC"
    return d[["date","countries","growth","source"]].sort_values(["countries","date"])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aric-csv", type=Path, help="Verified ARIC quarterly GDP YoY export mapped to canonical columns")
    p.add_argument("--discover", action="store_true")
    a = p.parse_args()
    out = ROOT / "output" / "adb_gdp"
    out.mkdir(parents=True, exist_ok=True)
    status = {"retrieved_at": datetime.now(timezone.utc).isoformat(), "aric_url": ARIC}
    if a.aric_csv:
        d = normalize(pd.read_csv(a.aric_csv))
        d.to_csv(out / "gdp_quarterly.csv", index=False)
        coverage = d.groupby("countries").date.agg(["min","max","count"])
        coverage.to_csv(out / "coverage.csv")
        status.update(status="normalized_aric_export", rows=len(d), economies=len(coverage))
    elif not a.discover:
        import csv
        from io import StringIO
        codes = dict(zip("AM AU AZ BN CN GE HK ID IN JP KG KR KZ LK MN MY NZ PH SG TH TW VN".split(), [5,6,8,19,26,47,27,59,58,65,73,72,67,127,88,83,96,108,121,139,135,160]))
        session = requests.Session()
        session.headers.update({"User-Agent":"GDP Nowcasting Observatory research collector","Referer":ARIC})
        session.get(ARIC, timeout=60).raise_for_status()
        endpoint = "https://aric.adb.org/database/economic-financial-indicators-result"
        raw = out / "raw"
        raw.mkdir(exist_ok=True)
        records = []
        for geo, cid in codes.items():
            params = [("mode","csv"),("cty[]",str(cid)),("frq[]","4"),("ind[]","548"),("prec","full"),("fm","01"),("fy","2005"),("tm","10"),("ty",str(datetime.now().year))]
            try:
                response = session.post(endpoint,data=params,timeout=90)
                (raw/(geo+".response")).write_bytes(response.content)
                response.raise_for_status()
                body = response.content.decode("utf-8-sig",errors="replace")
                if "<html" in body.lower() or "<!doctype" in body.lower():
                    raise ValueError("HTML returned instead of CSV")
                rows = list(csv.reader(StringIO(body)))
                # Accept only a table explicitly labelled GDP Growth YoY, with
                # quarter labels on one axis. Preserve unknown layouts for review.
                import re
                def quarter(v):
                    v=v.strip()
                    m=re.fullmatch(r"(\\d{4})[ -]?Q([1-4])",v,re.I)
                    if m: return m[1]+"-Q"+m[2]
                    m=re.fullmatch(r"Q([1-4])[ -]?(\\d{4})",v,re.I)
                    if m: return m[2]+"-Q"+m[1]
                label=lambda v: "gdp growth" in v.lower() and ("y-o-y" in v.lower() or "yoy" in v.lower())
                found=[]
                for j,row in enumerate(rows):
                    qcols={k:quarter(v) for k,v in enumerate(row) if quarter(v)}
                    if qcols:
                        for line in rows[j+1:]:
                            if any(label(v) for v in line):
                                for k,q in qcols.items():
                                    if k<len(line):
                                        val=pd.to_numeric(line[k].strip().replace(",",""),errors="coerce")
                                        if pd.notna(val): found.append({"countries":geo,"quarter":q,"growth":val})
                    gcols=[k for k,v in enumerate(row) if label(v)]
                    if len(gcols)==1:
                        k=gcols[0]
                        for line in rows[j+1:]:
                            qs=[quarter(v) for v in line if quarter(v)]
                            if len(qs)==1 and k<len(line):
                                val=pd.to_numeric(line[k].strip().replace(",",""),errors="coerce")
                                if pd.notna(val): found.append({"countries":geo,"quarter":qs[0],"growth":val})
                if not found: raise ValueError("Unrecognized GDP CSV layout; inspect raw response")
                d=normalize(pd.DataFrame(found).drop_duplicates())
                records.append(d)
                status[geo]={"status":"collected","rows":len(d),"latest":str(d.date.max()),"http":response.status_code}
            except Exception as exc:
                status[geo]={"status":"failed","error":str(exc)}
            import time
            time.sleep(2)
        if records:
            d=pd.concat(records,ignore_index=True)
            d.to_csv(out/"gdp_quarterly.csv",index=False)
            d.groupby("countries").date.agg(["min","max","count"]).to_csv(out/"coverage.csv")
        status["economies"]=len(records)
        status["status"]="complete" if len(records)==22 else "incomplete"
    else:
        # Discovery only: do not infer indicator meaning or frequency from a code.
        for name, url, params in [
            ("indicators", "https://kidb.adb.org/api/dataflow/indicators/DF_NA", {}),
            ("quarterly_probe", BASE+"Q..", {"startPeriod":"2025-Q1","format":"sdmx-csv"}),
            ("aric_form", ARIC, {})]:
            try:
                response = requests.get(url, params=params, timeout=60)
                (out / (name+".txt")).write_text(response.text, encoding="utf-8")
                status[name] = {"http":response.status_code,"url":response.url,"bytes":len(response.content)}
            except requests.RequestException as exc:
                status[name] = {"error":str(exc)}
        status["status"] = "discovery_only_no_gdp_published"
    (out / "status.json").write_text(json.dumps(status, indent=2))
    print(json.dumps(status, indent=2))
    if status["status"] == "incomplete": raise SystemExit(1)

if __name__ == "__main__":
    main()

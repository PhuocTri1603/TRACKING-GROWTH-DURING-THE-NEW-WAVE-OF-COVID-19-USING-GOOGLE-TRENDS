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
    p.add_argument("--refresh", action="store_true")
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
        import time
        names = dict(zip(codes, ["Armenia","Australia","Azerbaijan","Brunei Darussalam","People's Republic of China","Georgia","Hong Kong, China","Indonesia","India","Japan","Kyrgyz Republic","Republic of Korea","Kazakhstan","Sri Lanka","Mongolia","Malaysia","New Zealand","Philippines","Singapore","Thailand","Taipei,China","Viet Nam"]))
        def parse(body, geo):
            rows=list(csv.reader(StringIO(body)))
            meta={r[0].strip():r[1].strip() for r in rows if len(r)==2 and r[0].endswith(":")}
            clean=lambda x: re.sub(r"[^a-z]", "", x.lower())
            if clean(meta.get("Country:","")) != clean(names[geo]):
                raise ValueError("Unexpected country: "+str(meta.get("Country:")))
            if meta.get("Indicator:")!="GDP Growth (y-o-y, %)" or meta.get("Unit:")!="Percent":
                raise ValueError("Unexpected indicator or unit")
            found=[]
            for row in rows:
                if len(row)!=2: continue
                m=re.fullmatch(r"(\d{4})-(01|04|07|10)",row[0].strip())
                if not m or not row[1].strip(): continue
                value=pd.to_numeric(row[1].strip(),errors="raise")
                found.append({"countries":geo,"quarter":m[1]+"-Q"+str((int(m[2])-1)//3+1),"growth":value})
            d=normalize(pd.DataFrame(found))
            return d,meta
        endpoint = "https://aric.adb.org/database/economic-financial-indicators-result"
        raw = out / "raw"
        raw.mkdir(exist_ok=True)
        records = []
        for geo,cid in codes.items():
            file=raw/(geo+".response")
            errors=[]
            for attempt in range(4):
                try:
                    cached=attempt==0 and file.exists() and not a.refresh
                    if not cached:
                        with requests.Session() as session:
                            session.headers.update({"User-Agent":"GDP Nowcasting Observatory research collector","Referer":ARIC})
                            session.get(ARIC,timeout=30).raise_for_status()
                            params=[("mode","csv"),("cty[]",str(cid)),("frq[]","4"),("ind[]","548"),("prec","full"),("fm","01"),("fy","2005"),("tm","10"),("ty",str(datetime.now().year))]
                            response=session.post(endpoint,data=params,timeout=45)
                            response.raise_for_status()
                            file.write_bytes(response.content)
                    d,meta=parse(file.read_text(encoding="utf-8-sig"),geo)
                    records.append(d)
                    status[geo]={"status":"collected","rows":len(d),"latest":str(d.date.max()),"cached":cached,"metadata":meta}
                    break
                except Exception as exc:
                    errors.append(str(exc))
                    status[geo]={"status":"failed","errors":errors}
                    if attempt<3: time.sleep(5*(attempt+1))
            time.sleep(1)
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

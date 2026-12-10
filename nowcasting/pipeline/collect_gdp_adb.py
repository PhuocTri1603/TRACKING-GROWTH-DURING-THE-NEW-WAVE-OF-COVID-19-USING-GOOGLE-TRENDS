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

if __name__ == "__main__":
    main()

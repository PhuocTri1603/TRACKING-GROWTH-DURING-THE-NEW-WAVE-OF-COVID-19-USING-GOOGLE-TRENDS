from pathlib import Path
import json,time
import pandas as pd
import requests
import numpy as np

out=Path("semiconductor-exposure-results")
out.mkdir(exist_ok=True)
raw=out/"raw"
raw.mkdir(exist_ok=True)
codes=dict(zip("AM AU AZ BN CN GE HK ID IN JP KG KR KZ LK MN MY NZ PH SG TH TW VN".split(),[51,36,31,96,156,268,344,360,699,392,417,410,398,144,496,458,554,608,702,764,490,704]))
iso=dict(zip(codes,"ARM AUS AZE BRN CHN GEO HKG IDN IND JPN KGZ KOR KAZ LKA MNG MYS NZL PHL SGP THA TWN VNM".split()))
old=pd.read_csv("nowcasting/research/trade_2024_snapshot.csv").set_index("country")
s=requests.Session()
errors=[]
def get(url,params,name):
    for attempt in range(3):
        try:
            r=s.get(url,params=params,timeout=45)
            (raw/(name+".json")).write_text(r.text)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException,ValueError) as e:
            if attempt==2:
                errors.append(dict(query=name,error=str(e)))
                return None
            time.sleep(5*(attempt+1))
def trade(geo,partner,flow,year,hs):
    code=codes[geo]
    name=f"{geo}-{partner}-{flow}-{year}-{hs}"
    j=get("https://comtradeapi.un.org/public/v1/preview/C/A/HS",dict(period=str(year),reporterCode=code,partnerCode=partner,cmdCode=hs,flowCode=flow,partner2Code=0,customsCode="C00",motCode=0,maxRecords=500),name)
    time.sleep(1.5)
    rows=[x for x in (j or {}).get("data",[]) if int(x["reporterCode"])==code and int(x["partnerCode"])==partner and x["flowCode"]==flow and str(x["cmdCode"])==hs and str(x.get("period"))==str(year)]
    if len(rows)!=1 or rows[0].get("primaryValue") is None:
        errors.append(dict(query=name,error=f"Expected one valid reporter record; found {len(rows)}"))
        return np.nan
    v=float(rows[0]["primaryValue"])
    return v if np.isfinite(v) and v>=0 else np.nan
def gdp(geo):
    j=get(f"https://api.worldbank.org/v2/country/{iso[geo]}/indicator/NY.GDP.MKTP.CD",dict(date=2024,format="json"),geo+"-GDP")
    try:
        v=float(j[1][0]["value"])
        assert v>0 and j[1][0]["date"]=="2024"
        return v
    except (TypeError,IndexError,KeyError,ValueError,AssertionError):
        errors.append(dict(query=geo+"-GDP",error="No valid 2024 WB nominal GDP"))
        return np.nan
rows=[]
for year in [2022,2024]:
    for geo in codes:
        for partner in [0,842,156]:
            if partner==codes[geo]: continue
            for flow in ["X","M"]:
                vals={hs:trade(geo,partner,flow,year,hs) for hs in ["8541","8542"]}
                rows.append(dict(country=geo,year=year,partner=partner,flow=flow,**{"hs"+k:v for k,v in vals.items()},semiconductor_usd=sum(vals.values())))
        for flow in ["X","M"]:
            total=old.loc[geo,"export_world" if flow=="X" else "import_world"] if year==2024 and geo in old.index else trade(geo,0,flow,year,"TOTAL")
            for row in rows:
                if row["country"]==geo and row["year"]==year and row["flow"]==flow:
                    row["total_goods_usd"]=total
                    row["share_goods_pct"]=100*row["semiconductor_usd"]/total if pd.notna(total) and total>0 and row["semiconductor_usd"]<=total else np.nan
        pd.DataFrame(rows).to_csv(out/"semiconductor_exposure.csv",index=False)
        pd.DataFrame(errors,columns=["query","error"]).to_csv(out/"missing_queries.csv",index=False)
print(pd.DataFrame(rows).groupby(["year","partner","flow"]).semiconductor_usd.count())

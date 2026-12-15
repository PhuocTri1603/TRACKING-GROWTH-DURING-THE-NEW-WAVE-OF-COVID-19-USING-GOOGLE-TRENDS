from pathlib import Path
import json,time
import pandas as pd
import requests
import numpy as np

out=Path("china-exposure-results")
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
def trade(geo,partner,flow):
    code=codes[geo]
    name=f"{geo}-{partner}-{flow}"
    j=get("https://comtradeapi.un.org/public/v1/preview/C/A/HS",dict(period="2024",reporterCode=code,partnerCode=partner,cmdCode="TOTAL",flowCode=flow,partner2Code=0,customsCode="C00",motCode=0,maxRecords=500),name)
    time.sleep(1.5)
    rows=[x for x in (j or {}).get("data",[]) if int(x["reporterCode"])==code and int(x["partnerCode"])==partner and x["flowCode"]==flow and str(x["cmdCode"])=="TOTAL" and str(x.get("period"))=="2024"]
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
for geo in codes:
    if geo in old.index:
        d=old.loc[geo].to_dict()
    else:
        d=dict(export_us=trade(geo,842,"X"),import_us=trade(geo,842,"M"),export_world=trade(geo,0,"X"),import_world=trade(geo,0,"M"),gdp_usd=gdp(geo),source="UN_Comtrade_reporter_2024")
    d.update(country=geo,export_cn=trade(geo,156,"X") if geo!="CN" else np.nan,import_cn=trade(geo,156,"M") if geo!="CN" else np.nan,china_source="UN_Comtrade_reporter_2024" if geo!="CN" else "not_applicable_self")
    for partner in ["us","cn"]:
        for flow in ["export","import"]:
            v=d[f"{flow}_{partner}"]; total=d[f"{flow}_world"]
            if pd.notna(v) and pd.notna(total) and not 0<=v<=total:
                errors.append(dict(query=f"{geo}-{partner}-{flow}",error="Bilateral exceeds total"))
                d[f"{flow}_{partner}"]=np.nan
            d[f"{partner}_{flow}_share"]=100*d[f"{flow}_{partner}"]/total if pd.notna(total) and total>0 else np.nan
        d[f"{partner}_export_gdp"]=100*d[f"export_{partner}"]/d["gdp_usd"] if pd.notna(d["gdp_usd"]) and d["gdp_usd"]>0 else np.nan
    rows.append(d)
    pd.DataFrame(rows).to_csv(out/"trade_exposure_2024.csv",index=False)
    pd.DataFrame(errors,columns=["query","error"]).to_csv(out/"missing_queries.csv",index=False)
d=pd.DataFrame(rows)
assert len(d)==22 and d.country.is_unique
cols=["country","us_export_share","us_import_share","us_export_gdp","cn_export_share","cn_import_share","cn_export_gdp"]
print(d[cols].round(4).to_string(index=False))
print("Complete China exposure:",d[cols[-3:]].notna().all(axis=1).sum(),"/21 partners")
print("Missing queries:",len(errors))

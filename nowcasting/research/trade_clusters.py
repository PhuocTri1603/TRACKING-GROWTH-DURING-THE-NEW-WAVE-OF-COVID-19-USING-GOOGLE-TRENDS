from pathlib import Path
import requests,time,json
import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage,cut_tree,dendrogram
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out=Path("trade-cluster-results")
out.mkdir(exist_ok=True)
codes={"AM":51,"AU":36,"AZ":31,"BN":96,"CN":156,"GE":268,"HK":344,"KG":417,"VN":704}
session=requests.Session()
def get(url,params):
    for i in range(4):
        try:
            r=session.get(url,params=params,timeout=60)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException,ValueError):
            if i==3: raise
            time.sleep(5*(i+1))
def trade(code,partner,flow):
    p=dict(period="2024",reporterCode=code,partnerCode=partner,cmdCode="TOTAL",flowCode=flow,partner2Code=0,customsCode="C00",motCode=0,maxRecords=500)
    j=get("https://comtradeapi.un.org/public/v1/preview/C/A/HS",p)
    (out/f"comtrade-{code}-{partner}-{flow}.json").write_text(json.dumps(j))
    rows=[x for x in j.get("data",[]) if int(x["reporterCode"])==code and int(x["partnerCode"])==partner and x["flowCode"]==flow and str(x["cmdCode"])=="TOTAL"]
    if len(rows)!=1 or rows[0].get("primaryValue") is None:
        raise ValueError((code,partner,flow,rows))
    time.sleep(1)
    return float(rows[0]["primaryValue"])
g=get("https://api.worldbank.org/v2/country/"+";".join(codes)+"/indicator/NY.GDP.MKTP.CD",dict(date=2024,format="json",per_page=100))
(out/"worldbank-gdp.json").write_text(json.dumps(g))
gdp={x["country"]["id"]:x["value"] for x in g[1]}
n=pd.read_csv("nowcasting/data/model/nowcasts.csv")
n["date"]=pd.to_datetime(n.date)
rows=[]
for geo,code in codes.items():
    if geo=="VN":
        # UN Comtrade 2024 VN preview absent. NSO official yearbook bilateral data:
        # https://www.nso.gov.vn/wp-content/uploads/2026/01/NG-TONG-CUC-2024_OKIN_Final.pdf
        # US exports 119523.0 million USD, US imports 15102.0 million USD.
        # NSO 2024 official: https://www.nso.gov.vn/en/highlight/2025/02/socio-economic-situation-in-the-fourth-quarter-and-2024/
        x,m,xt,mt=119.523e9,15.102e9,405.53e9,380.76e9
        source="VN_NSO_official_2024_bilateral_and_totals"
    else:
        x,m,xt,mt=trade(code,842,"X"),trade(code,842,"M"),trade(code,0,"X"),trade(code,0,"M")
        source="UN_Comtrade_reporter_2024"
    assert 0<=x<=xt and 0<=m<=mt and gdp[geo]>0
    def mean(freq,start,end,count):
        a=n[(n.countries==geo)&(n.frequency==freq)&n.date.between(start,end)]
        assert len(a)==count and a.date.nunique()==count and a.nowcast.notna().all(),(geo,freq,start,len(a))
        return a.nowcast.mean()
    pre=mean("weekly","2025-01-05","2025-03-23",12)
    rows.append(dict(country=geo,source=source,export_us=x,import_us=m,export_world=xt,import_world=mt,gdp_usd=gdp[geo],export_share=100*x/xt,import_share=100*m/mt,export_gdp=100*x/gdp[geo],delta4=mean("weekly","2025-04-06","2025-04-27",4)-pre,delta12=mean("weekly","2025-04-06","2025-06-22",12)-pre,delta_month=mean("monthly","2025-04-01","2025-06-01",3)-mean("monthly","2025-01-01","2025-03-01",3)))
d=pd.DataFrame(rows).set_index("country")
d.to_csv(out/"exposure_response.csv")
print(d.round(4).to_string())
ex=["export_share","import_share","export_gdp"]
response=["delta4","delta12","delta_month"]
scores=[]
for sample in ["all9","higher_coverage6"]:
    t=d if sample=="all9" else d.drop(["GE","HK","KG"])
    for model,cols in [("A",ex),("B",ex+response)]:
        z=StandardScaler().fit_transform(t[cols])
        tree=linkage(z,method="ward")
        fig,ax=plt.subplots(figsize=(8,5))
        dendrogram(tree,labels=t.index.tolist(),ax=ax)
        ax.set_title(sample+" Model "+model)
        fig.tight_layout()
        fig.savefig(out/f"{sample}-{model}-dendrogram.png",dpi=150)
        plt.close(fig)
        for k in (2,3,4):
            labels=cut_tree(tree,n_clusters=k).ravel()+1
            a=t.assign(cluster=labels)
            score=silhouette_score(z,labels)
            scores.append(dict(sample=sample,model=model,k=k,silhouette=score))
            a.to_csv(out/f"{sample}-{model}-k{k}.csv")
            print(sample,model,k,"silhouette",round(score,4))
            print(a.groupby("cluster").apply(lambda q:",".join(q.index),include_groups=False).to_string())
            print(a.groupby("cluster")[ex+response].mean().round(4).to_string())
pd.DataFrame(scores).to_csv(out/"silhouette.csv",index=False)
fig,ax=plt.subplots(figsize=(8,5))
ax.scatter(d.export_gdp,d.delta12)
for geo,row in d.iterrows(): ax.annotate(geo,(row.export_gdp,row.delta12))
ax.axhline(0,color="grey",linestyle="--")
ax.set(xlabel="2024 goods exports to US / GDP (%)",ylabel="12-week tracker change (pp)")
fig.tight_layout()
fig.savefig(out/"exposure-response.png",dpi=150)

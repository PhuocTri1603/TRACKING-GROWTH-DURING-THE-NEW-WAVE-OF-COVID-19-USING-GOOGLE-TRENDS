from pathlib import Path
import os,time,json,hashlib
import pandas as pd
import requests
import yfinance as yf
import pycountry
P=Path('jim-audit-results');P.mkdir(exist_ok=True)
errors=[]
def error(stage,key,e):
    errors.append(dict(stage=stage,key=key,error=str(e)))
    print(stage,key,str(e),flush=True)
def get(url,headers=None):
    r=requests.get(url,headers=headers,timeout=60);r.raise_for_status();return r
def iso(x):
    try:return pycountry.countries.lookup(str(x)).alpha_3
    except LookupError:return {'South Korea':'KOR','Taiwan':'TWN','Hong Kong':'HKG','Vietnam':'VNM'}.get(str(x))
def audit():
    frames=[]; summaries=[]
    for name in ['weekly_tracker','weekly_tracker_yoy','weekly_tracker_level']:
        try:
            url=f'https://raw.githubusercontent.com/NicolasWoloszko/OECD-Weekly-Tracker/main/Data/{name}.csv'
            raw=get(url).content;(P/f'{name}_raw.csv').write_bytes(raw)
            d=pd.read_csv(P/f'{name}_raw.csv');d.date=pd.to_datetime(d.date,errors='raise')
            # Combined source may omit ISO3 on some rows; map only unambiguous region labels.
            mapping=d.dropna(subset=['ISO3']).groupby('region').ISO3.agg(lambda x: x.iloc[0] if x.nunique()==1 else None)
            d.ISO3=d.ISO3.fillna(d.region.map(mapping)).fillna(d.region.map(iso))
            for col in [c for c in d if c.startswith('Tracker (')]:
                q=d[['ISO3','region','date',col]].rename(columns={col:'tracker','ISO3':'iso3'}).dropna(subset=['tracker'])
                q['source']=name;q['measure']=col;q['source_sha256']=hashlib.sha256(raw).hexdigest()
                for prefix in ['Low','High']:
                    c=col.replace('Tracker',prefix)
                    q[prefix.lower()]=d.loc[q.index,c] if c in d else float('nan')
                assert not q.duplicated(['iso3','date']).any(),(name,col)
                frames.append(q)
                a=q.groupby(['iso3','region'],dropna=False).date.agg(first='min',last='max',n='size').reset_index()
                a['source']=name;a['measure']=col;a['covers_nov2026']=a['last']>=pd.Timestamp('2026-11-01');summaries.append(a)
        except Exception as e:error('oecd',name,e)
    if not frames:return
    o=pd.concat(frames,ignore_index=True);o.to_csv(P/'oecd_tracker_clean.csv',index=False)
    a=pd.concat(summaries);a.to_csv(P/'oecd_audit_summary.csv',index=False);print(a.to_string(index=False),flush=True)
    n=pd.read_csv('nowcasting/data/model/nowcasts.csv');n=n[n.frequency.eq('weekly')].copy();n['iso3']=n.countries.map(iso);n.date=pd.to_datetime(n.date)
    q=o[(o.source=='weekly_tracker_yoy') & (o.measure=='Tracker (yoy)')].dropna(subset=['iso3'])
    m=q.merge(n,on=['iso3','date'],validate='one_to_one').sort_values(['iso3','date']);m.to_csv(P/'matched_ann_oecd.csv',index=False)
    rows=[]
    for (c,s),g in m.groupby(['iso3','source_y'] if 'source_y' in m else ['iso3','source']):
        z=g[['tracker','nowcast']];delta=z.diff().where(g.date.diff().dt.days.eq(7),axis=0)
        rows.append(dict(iso3=c,ann_source=s,n=len(g),first=g.date.min(),last=g.date.max(),pearson=z.corr().iloc[0,1],spearman=z.corr(method='spearman').iloc[0,1],delta_pearson=delta.corr().iloc[0,1],n_delta=delta.dropna().shape[0],rmse=((z.tracker-z.nowcast)**2).mean()**.5))
    pd.DataFrame(rows,columns=['iso3','ann_source','n','first','last','pearson','spearman','delta_pearson','n_delta','rmse']).to_csv(P/'oecd_ann_comparison.csv',index=False);print(rows,flush=True)
def registry():
    s=pd.read_csv('nowcasting/research/jim/mne_sample.csv');assert len(s)==82 and s.ticker.is_unique
    identity=os.getenv('SEC_IDENTITY','').strip()
    headers={'User-Agent':identity} if identity else None
    sec=None
    if identity:
        try:
            sec=pd.DataFrame(get('https://www.sec.gov/files/company_tickers.json',headers).json().values());sec.to_csv(P/'sec_tickers_snapshot.csv',index=False)
        except Exception as e:error('sec','registry',e)
    else:error('sec','registry','SEC_IDENTITY repository variable missing; SEC requests skipped')
    rows=[]
    for x in s.itertuples():
        z=dict(ticker=x.ticker,yf_ticker=x.ticker,hq_iso3_candidate=x.hq_iso3,sample_group=x.sample_group,filing_source='UNRESOLVED')
        try:
            t=yf.Ticker(x.ticker);i=t.get_info()
            z.update(yf_symbol=i.get('symbol'),exchange=i.get('exchange'),currency=i.get('currency'),company_name=i.get('longName'),hq_country=i.get('country'),hq_iso3=iso(i.get('country')),yf_verified=bool(i.get('symbol')==x.ticker and i.get('exchange') and i.get('currency')),hq_match=iso(i.get('country'))==x.hq_iso3)
        except Exception as e:error('yahoo',x.ticker,e)
        if sec is not None:
            try:
                match=sec[sec.ticker.str.upper().eq(x.ticker.upper())]
                if len(match)==1:
                    k=match.iloc[0];cik=str(k.cik_str).zfill(10);z.update(cik=cik,sec_name=k.title,sec_match='exact_ticker')
                    j=get(f'https://data.sec.gov/submissions/CIK{cik}.json',headers).json()
                    f=pd.DataFrame(j['filings']['recent']);f=f[f.form.isin(['10-K','20-F','40-F'])].sort_values('filingDate',ascending=False)
                    if len(f):
                        v=f.iloc[0];z.update(filing_source='SEC_'+v.form.replace('-',''),filing_date=v.filingDate,accession=v.accessionNumber)
                    time.sleep(.25)
                elif len(match)==0:
                    z.update(sec_match='no_exact_ticker',filing_source='NON_SEC_ANNUAL_REPORT',filing_source_status='candidate_only_ADR_alias_not_checked')
                else:z['sec_match']='ambiguous'
            except Exception as e:error('sec',x.ticker,e)
        rows.append(z);pd.DataFrame(rows).to_csv(P/'mne_registry_verified.csv',index=False)
        print(x.ticker,z.get('yf_verified'),z.get('hq_iso3'),z.get('filing_source'),flush=True);time.sleep(.5)
    d=pd.DataFrame(rows);print(d.filing_source.value_counts(dropna=False).to_string(),flush=True)
    pd.DataFrame([{'n':len(d),'yf_verified':int(d.get('yf_verified',pd.Series(dtype=bool)).eq(True).sum()),'hq_match':int(d.get('hq_match',pd.Series(dtype=bool)).eq(True).sum()),'sec_exact':int(d.get('sec_match',pd.Series(dtype=str)).eq('exact_ticker').sum()),'sec_form_verified':int(d.filing_source.str.startswith('SEC_').sum())}]).to_csv(P/'registry_summary.csv',index=False)
import sys
try:
    if sys.argv[1]=='oecd':audit()
    else:registry()
finally:
    pd.DataFrame(errors,columns=['stage','key','error']).to_csv(P/'errors.csv',index=False)

import os,re,time
from pathlib import Path
import pandas as pd
import numpy as np
import requests,yfinance as yf,pycountry
import statsmodels.formula.api as smf
P=Path('jim-panel-results');P.mkdir(exist_ok=True)
A=Path('jim-audit-results')
s=pd.read_csv(A/'mne_registry_verified.csv')
o=pd.read_csv(A/'oecd_tracker_clean.csv')
o=o[o.source.eq('weekly_tracker_yoy') & o.measure.eq('Tracker (yoy)')].copy()
o.date=pd.to_datetime(o.date);o=o.sort_values(['iso3','date'])
o['delta']=o.groupby('iso3').tracker.diff().where(o.groupby('iso3').date.diff().dt.days.eq(7))
start=o.date.min();end=o.date.max()
errors=[]
def prices(ticker):
    d=yf.Ticker(ticker).history(start=(start-pd.Timedelta(days=14)).date(),end=(end+pd.Timedelta(days=1)).date(),auto_adjust=True)
    if d.empty:raise ValueError('no price data')
    p=d.Close.dropna();p.index=p.index.tz_localize(None)
    w=p.resample('W-SUN').last()
    return pd.DataFrame({'return':w.pct_change(fill_method=None),'volatility':p.pct_change(fill_method=None).resample('W-SUN').std(),'close':w})
try: benchmark=prices('ACWI')['return']
except Exception as e:benchmark=pd.Series(dtype=float);errors.append(('ACWI',str(e)))
rows=[]
for x in s.itertuples():
    try:
        d=prices(x.yf_ticker);d['ticker']=x.ticker;d['market_adjusted_return']=d['return']-benchmark
        # ACWI USD benchmark only for USD quoted securities
        if getattr(x,'currency',None)!='USD':d['market_adjusted_return']=np.nan
        d.index.name='date';rows.append(d.reset_index())
    except Exception as e:errors.append((x.ticker,str(e)))
    time.sleep(.3)
p=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=['date','ticker','return','volatility','close','market_adjusted_return'])
p.date=pd.to_datetime(p.date);p=p[p.date.between(start,end)];p.to_csv(P/'mne_weekly_market.csv',index=False)
# Exposure must precede first observation. No post-period filing substitution.
ex=[]
identity=os.getenv('SEC_IDENTITY','').strip()
if identity:
    from edgar import set_identity,Company
    set_identity(identity)
for x in s.itertuples():
    z={'ticker':x.ticker,'china_per_1000':np.nan,'supply_per_1000':np.nan,'chip_ai_per_1000':np.nan,'china_risk_attention':np.nan,'china_revenue_share':np.nan,'exposure_status':'unresolved'}
    try:
        if identity and str(getattr(x,'filing_source','')).startswith('SEC_') and pd.notna(getattr(x,'cik',None)):
            form={'SEC_10K':'10-K','SEC_20F':'20-F','SEC_40F':'40-F'}[x.filing_source]
            fs=Company(int(x.cik)).get_filings(form=form,filing_date=f':{(start-pd.Timedelta(days=1)).date()}')
            f=fs.latest()
            if f is None:raise ValueError('no pre-period filing')
            obj=f.obj()
            if form!='10-K':raise ValueError('non-10K section parser not validated')
            business=str(obj['Item 1'] or '');risk=str(obj['Item 1A'] or '')
            if not business.strip() or not risk.strip():raise ValueError('missing sections')
            def rate(t,pat):return 1000*len(re.findall(pat,t,re.I))/max(1,len(re.findall(r'\b\w+\b',t)))
            t=business+' '+risk;china=r'\b(?:China|Chinese|PRC)\b'
            z.update(china_per_1000=rate(t,china),supply_per_1000=rate(t,r'\bsupply chains?\b'),chip_ai_per_1000=rate(t,r'\b(?:semiconductors?|AI|artificial intelligence)\b'),china_risk_attention=rate(risk,china),filing_date=str(f.filing_date),accession=str(f.accession_number),exposure_status='section_counts')
    except Exception as e:errors.append((x.ticker,str(e)))
    ex.append(z)
e=pd.DataFrame(ex);e.to_csv(P/'mne_exposure.csv',index=False)
grid=s.assign(key=1).merge(pd.DataFrame({'date':sorted(o.date.unique()),'key':1}),on='key').drop(columns='key')
m=grid.merge(p,on=['ticker','date'],how='left',validate='one_to_one').merge(e,on='ticker',how='left',validate='many_to_one')
m=m.merge(o[['iso3','date','tracker','delta']],left_on=['hq_iso3','date'],right_on=['iso3','date'],how='left',validate='many_to_one')
cn=o[o.iso3.eq('CHN')][['date','delta']].rename(columns={'delta':'china_delta'})
m=m.merge(cn,on='date',how='left',validate='many_to_one')
m.to_csv(P/'panel_oecd46_mne.csv',index=False)
m.isna().mean().rename('missing_share').to_csv(P/'missingness.csv')
m.select_dtypes('number').describe().to_csv(P/'descriptive.csv')
m.select_dtypes('number').corr().to_csv(P/'correlations.csv')
results=[]
for signal in ['delta','china_delta']:
    for y in ['return','volatility','market_adjusted_return']:
        q=m.dropna(subset=[signal,y,'china_per_1000']).copy()
        if q.ticker.nunique()<10 or q.date.nunique()<20:results.append(dict(signal=signal,outcome=y,status='insufficient_data',n=len(q)));continue
        q['interaction']=q[signal]*q.china_per_1000
        try:
            fit=smf.ols(f'{y} ~ interaction + {signal} + C(ticker) + C(date)',q).fit(cov_type='cluster',cov_kwds={'groups':q.ticker})
            results.append(dict(signal=signal,outcome=y,status='descriptive',n=len(q),beta=fit.params['interaction'],se=fit.bse['interaction']))
        except Exception as err:errors.append((signal,str(err)))
pd.DataFrame(results).to_csv(P/'fixed_effects.csv',index=False)
pd.DataFrame(errors,columns=['key','error']).to_csv(P/'errors.csv',index=False)
pd.DataFrame(columns=['ticker','announcement_date','event_type','host_iso3','description','source_url','evidence_quote','verification_status']).to_csv(P/'mne_strategic_events.csv',index=False)
print('market rows',len(p),'panel rows',len(m),'exposure',e.china_per_1000.notna().sum(),flush=True)

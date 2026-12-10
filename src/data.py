import pandas as pd
import numpy as np
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor,as_completed

METRICS={"Operating profitability":("op_profit",True),"Earnings vs cash flow":("accruals",False),"Profit on beginning assets":("roa",True),"Cash generation":("cashgen",True),"Gross margin":("gross_margin",True),"Liabilities / assets":("lev",False),"Asset growth":("asset_growth",False),"F-score":("f_score",True),"SNOA":("snoa",False),"Altman Z-score":("z_score",True),"Book / market":("btm",True)}
def val(frame,names,d):
 if frame is None or frame.empty or d not in frame.columns:return np.nan
 ix={str(x).lower():x for x in frame.index}
 for n in names:
  if n.lower() in ix:
   try:return float(frame.loc[ix[n.lower()],d])
   except:pass
 return np.nan
def calc(info,inc,bal,cash):
 if bal is None or bal.empty:return {}
 dates=sorted(bal.columns,reverse=True)
 if not dates:return {}
 d,p=dates[0],dates[1] if len(dates)>1 else None
 b=lambda ns,dt=d:val(bal,ns,dt) if dt is not None else np.nan
 i=lambda ns:val(inc,ns,d)
 c=lambda ns:val(cash,ns,d)
 rev=i(["Total Revenue"]);cost=i(["Cost Of Revenue"]);op=i(["Operating Income"]);ni=i(["Net Income","Net Income Common Stockholders"])
 assets=b(["Total Assets"]);old=b(["Total Assets"],p);liab=b(["Total Liabilities Net Minority Interest","Total Liabilities"])
 eq=b(["Stockholders Equity","Common Stock Equity"]);ca=b(["Current Assets"]);cl=b(["Current Liabilities"])
 cashv=b(["Cash And Cash Equivalents"]);debt=b(["Total Debt"]);cfo=c(["Operating Cash Flow"]);cap=info.get("marketCap",np.nan)
 def div(x,y):return x/y if np.isfinite(x) and np.isfinite(y) and y else np.nan
 roa=div(ni,old);gm=div(rev-cost,rev) if np.isfinite(rev) and np.isfinite(cost) else np.nan
 lev=div(liab,assets);accr=div(ni-cfo,assets) if np.isfinite(ni) and np.isfinite(cfo) else np.nan
 snoa=div(assets-cashv-(liab-debt),assets) if all(np.isfinite(x) for x in [assets,cashv,liab,debt]) else np.nan
 growth=div(assets,old)-1 if np.isfinite(old) else np.nan
 wc=ca-cl if np.isfinite(ca) and np.isfinite(cl) else np.nan;ret=b(["Retained Earnings"]);z=np.nan
 if all(np.isfinite(x) for x in [wc,ret,op,rev,assets,cap,liab]) and assets and liab:z=1.2*wc/assets+1.4*ret/assets+3.3*op/assets+.6*cap/liab+rev/assets
 tests=[roa>0 if np.isfinite(roa) else None,cfo>0 if np.isfinite(cfo) else None,div(cfo,assets)>roa if np.isfinite(roa) else None,div(liab,assets)<div(liab,old) if np.isfinite(old) else None,div(ca,cl)>1 if np.isfinite(ca) and cl else None,eq>0 if np.isfinite(eq) else None,gm>0 if np.isfinite(gm) else None,div(rev,assets)>div(rev,old) if np.isfinite(old) else None]
 f=sum(int(x) for x in tests if x is not None) if any(x is not None for x in tests) else np.nan
 return dict(op_profit=div(op,eq),accruals=accr,roa=roa,cashgen=div(cfo,assets),gross_margin=gm,lev=lev,asset_growth=growth,f_score=f,snoa=snoa,z_score=z,btm=div(eq,cap),market_cap=cap)
def one(row):
 t=yf.Ticker(row["ticker"]);issues=[]
 try:info=t.get_info() or {}
 except Exception as exc:
  info={}
  issues.append("profile "+str(exc)[:100])
 try:cap=float(info.get("marketCap",np.nan))
 except (TypeError,ValueError):cap=np.nan
 info["marketCap"]=cap
 if not np.isfinite(cap):
  try:
   fast=t.fast_info
   cap=float(fast.get("market_cap",np.nan))
   info["marketCap"]=cap
  except Exception as exc:issues.append("market cap "+str(exc)[:100])
 def statement(name):
  try:return getattr(t,name)
  except Exception as exc:
   issues.append(name+" "+str(exc)[:100])
   return None
 income=statement("income_stmt")
 balance=statement("balance_sheet")
 cashflow=statement("cashflow")
 result=calc(info,income,balance,cashflow)
 result.setdefault("market_cap",cap)
 if not any(pd.notna(result.get(k,np.nan)) for k in ["op_profit","accruals","roa","cashgen","gross_margin","lev","asset_growth","f_score","snoa","z_score","btm"]):
  issues.append("no annual financial statement values returned")
 row_out={**row,**result}
 row_out["company"]=info.get("shortName") or row["company"]
 row_out["sector"]=info.get("sector") or row["sector"]
 if issues:row_out["data_error"]=" | ".join(issues)
 return row_out
def fetch_universe():
 url="https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
 try:
  tables=pd.read_html(url,storage_options={"User-Agent":"CompoundScreener/1.0 (https://github.com/DixonGrimes/compound-sp500-screener)"})
 except Exception as exc:
  raise RuntimeError("Could not retrieve the S&P 500 constituent list from Wikipedia: "+str(exc)) from exc
 m=tables[0]
 m=m.rename(columns={"Symbol":"ticker","Security":"company","GICS Sector":"sector"})
 m["ticker"]=m.ticker.str.replace(".","-",regex=False);rows=m[["ticker","company","sector"]].to_dict("records");out=[]
 with ThreadPoolExecutor(max_workers=4) as pool:
  fs=[pool.submit(one,x) for x in rows]
  for f in as_completed(fs):out.append(f.result())
 return pd.DataFrame(out).sort_values("ticker").reset_index(drop=True)
def get_prices(tickers,period):
 tickers=list(dict.fromkeys(tickers))
 spans={"1D":("1d","5m"),"1W":("5d","1d"),"1M":("1mo","1d"),"YTD":("ytd","1d"),"1Y":("1y","1d"),"2Y":("2y","1d"),"5Y":("5y","1d"),"10Y":("10y","1d")}
 span,interval=spans[period];raw=yf.download(tickers,period=span,interval=interval,auto_adjust=True,progress=False,group_by="ticker")
 out={}
 for t in tickers:
  try:
   s=raw[t]["Close"] if isinstance(raw.columns,pd.MultiIndex) else raw["Close"]
   if isinstance(s,pd.DataFrame):s=s.iloc[:,0]
   s=s.dropna()
   if len(s):out[t]=s/s.iloc[0]*100
  except:pass
 return pd.DataFrame(out)



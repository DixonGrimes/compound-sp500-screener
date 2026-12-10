from datetime import date
import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf

METRICS={"Operating profitability":("op_profit",True),"Earnings vs cash flow":("accruals",False),"Profit on beginning assets":("roa",True),"Cash generation":("cashgen",True),"Gross margin":("gross_margin",True),"Liabilities / assets":("lev",False),"Asset growth":("asset_growth",False),"F-score":("f_score",True),"SNOA":("snoa",False),"Altman Z-score":("z_score",True),"Book / market":("btm",True)}
SEC_HEADERS={"User-Agent":"Compound S&P 500 Screener (https://github.com/DixonGrimes/compound-sp500-screener)","Accept-Encoding":"gzip, deflate"}

def val(frame,names,d):
 if frame is None or frame.empty or d not in frame.columns:return np.nan
 ix={str(x).lower():x for x in frame.index}
 for n in names:
  if n.lower() in ix:
   try:return float(frame.loc[ix[n.lower()],d])
   except (TypeError,ValueError):pass
 return np.nan

def calc(info,inc,bal,cash):
 if bal is None or bal.empty:return {}
 dates=sorted(bal.columns,reverse=True)
 if not dates:return {}
 d,p=dates[0],dates[1] if len(dates)>1 else None
 b=lambda ns,dt=d:val(bal,ns,dt) if dt is not None else np.nan
 i=lambda ns:val(inc,ns,d)
 c=lambda ns:val(cash,ns,d)
 rev=i(["Total Revenue"]);cost=i(["Cost Of Revenue"]);op=i(["Operating Income"]);ni=i(["Net Income"])
 assets=b(["Total Assets"]);old=b(["Total Assets"],p);liab=b(["Total Liabilities"])
 eq=b(["Stockholders Equity"]);ca=b(["Current Assets"]);cl=b(["Current Liabilities"])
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

def _frame(taxonomy,tag,unit,period):
 url="https://data.sec.gov/api/xbrl/frames/"+taxonomy+"/"+tag+"/"+unit+"/"+period+".json"
 response=requests.get(url,headers=SEC_HEADERS,timeout=30)
 if response.status_code==404:return []
 response.raise_for_status()
 payload=response.json()
 root=payload.get("data",payload)
 facts=root.get("facts")
 if facts is None:facts=root.get("units",{}).get(unit,[])
 if isinstance(facts,dict):facts=facts.get(unit,[])
 return facts or []

def _gather(specs,periods):
 result={name:{} for name,_,_,_ in specs}
 for name,taxonomy,tags,unit in specs:
  for period in periods:
   for tag in tags:
    time.sleep(.13)
    try:facts=_frame(taxonomy,tag,unit,period)
    except Exception:continue
    for fact in facts:
     try:
      cik=int(fact["cik"]);end=pd.Timestamp(fact["end"]);v=float(fact["val"])
     except (KeyError,TypeError,ValueError):continue
     result[name].setdefault(cik,[]).append({"end":end,"start":pd.Timestamp(fact["start"]) if fact.get("start") else None,"value":v,"tag":tag})
    if facts:break
 return result

def _annual_pair(rows):
 rows=sorted(rows or [],key=lambda x:x["end"],reverse=True)
 distinct=[]
 for row in rows:
  if not any(old["end"]==row["end"] for old in distinct):distinct.append(row)
 return (distinct[0]["value"],distinct[1]["value"]) if len(distinct)>1 else ((distinct[0]["value"],np.nan) if distinct else (np.nan,np.nan))

def _instant_pair(rows):
 rows=sorted(rows or [],key=lambda x:x["end"],reverse=True)
 if not rows:return (np.nan,np.nan)
 latest=rows[0]
 target=latest["end"]-pd.Timedelta(days=330)
 previous=next((r for r in rows[1:] if r["end"]<=target),None)
 return latest["value"],previous["value"] if previous else np.nan

def _latest_prices(tickers):
 out={}
 if not tickers:return out
 for start in range(0,len(tickers),80):
  batch=tickers[start:start+80]
  try:
   raw=yf.download(batch,period="5d",interval="1d",auto_adjust=False,progress=False,group_by="ticker",threads=True)
  except Exception:continue
  for ticker in batch:
   try:
    series=raw[ticker]["Close"] if isinstance(raw.columns,pd.MultiIndex) else raw["Close"]
    if isinstance(series,pd.DataFrame):series=series.iloc[:,0]
    series=series.dropna()
    if len(series):out[ticker]=float(series.iloc[-1])
   except Exception:pass
 return out

def fetch_universe():
 url="https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
 try:
  tables=pd.read_html(url,storage_options={"User-Agent":"CompoundScreener/1.1 (https://github.com/DixonGrimes/compound-sp500-screener)"})
 except Exception as exc:raise RuntimeError("Could not retrieve S&P 500 constituents: "+str(exc)) from exc
 members=tables[0].rename(columns={"Symbol":"ticker","Security":"company","GICS Sector":"sector","CIK":"cik"})
 if "cik" not in members:raise RuntimeError("The S&P 500 constituents source did not include CIK identifiers required for SEC facts.")
 members["ticker"]=members["ticker"].astype(str).str.replace(".","-",regex=False)
 members["cik"]=pd.to_numeric(members["cik"],errors="coerce")
 members=members.dropna(subset=["cik"]);members["cik"]=members["cik"].astype(int)
 year=date.today().year
 annual_periods=["CY"+str(y) for y in [year,year-1,year-2]]
 complete_quarter=(date.today().month-1)//3
 instant_periods=[]
 for y in [year-1,year]:
  last=4 if y<year else complete_quarter
  instant_periods.extend(["CY"+str(y)+"Q"+str(q)+"I" for q in range(1,last+1)])
 annual_specs=[
  ("revenue","us-gaap",["RevenueFromContractWithCustomerExcludingAssessedTax","Revenues","SalesRevenueNet"],"USD"),
  ("cost","us-gaap",["CostOfRevenue","CostOfGoodsAndServicesSold"],"USD"),
  ("op","us-gaap",["OperatingIncomeLoss"],"USD"),
  ("net","us-gaap",["NetIncomeLoss","ProfitLoss"],"USD"),
  ("cfo","us-gaap",["NetCashProvidedByUsedInOperatingActivities"],"USD")]
 instant_specs=[
  ("assets","us-gaap",["Assets"],"USD"),
  ("liabilities","us-gaap",["Liabilities"],"USD"),
  ("current_assets","us-gaap",["AssetsCurrent"],"USD"),
  ("current_liabilities","us-gaap",["LiabilitiesCurrent"],"USD"),
  ("equity","us-gaap",["StockholdersEquity"],"USD"),
  ("cash","us-gaap",["CashAndCashEquivalentsAtCarryingValue","CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],"USD"),
  ("debt_current","us-gaap",["LongTermDebtCurrent","LongTermDebtAndFinanceLeaseObligationsCurrent"],"USD"),
  ("debt_noncurrent","us-gaap",["LongTermDebtNoncurrent","LongTermDebtAndFinanceLeaseObligationsNoncurrent"],"USD"),
  ("retained","us-gaap",["RetainedEarningsAccumulatedDeficit"],"USD"),
  ("shares","dei",["EntityCommonStockSharesOutstanding"],"shares")]
 annual=_gather(annual_specs,annual_periods)
 instant=_gather(instant_specs,instant_periods)
 prices=_latest_prices(members["ticker"].tolist())
 rows=[]
 for member in members.to_dict("records"):
  cik=member["cik"]
  ann={name:_annual_pair(facts.get(cik,[])) for name,facts in annual.items()}
  ins={name:_instant_pair(facts.get(cik,[])) for name,facts in instant.items()}
  dates=sorted([r["end"] for r in instant["assets"].get(cik,[])],reverse=True)
  current=dates[0] if dates else pd.Timestamp(str(year)+"-12-31")
  prior=dates[-1] if len(dates)>1 else current-pd.Timedelta(days=365)
  shares=ins["shares"][0]
  price=prices.get(member["ticker"],np.nan)
  market_cap=shares*price if np.isfinite(shares) and np.isfinite(price) else np.nan
  info={"marketCap":market_cap,"sharesOutstanding":shares}
  balance=pd.DataFrame({
   current:[ins["assets"][0],ins["liabilities"][0],ins["current_assets"][0],ins["current_liabilities"][0],ins["equity"][0],ins["cash"][0],ins["debt_current"][0]+ins["debt_noncurrent"][0],ins["retained"][0]],
   prior:[ins["assets"][1],ins["liabilities"][1],ins["current_assets"][1],ins["current_liabilities"][1],ins["equity"][1],ins["cash"][1],ins["debt_current"][1]+ins["debt_noncurrent"][1],ins["retained"][1]]
  },index=["Total Assets","Total Liabilities","Current Assets","Current Liabilities","Stockholders Equity","Cash And Cash Equivalents","Total Debt","Retained Earnings"])
  income=pd.DataFrame({current:[ann["revenue"][0],ann["cost"][0],ann["op"][0],ann["net"][0]],prior:[ann["revenue"][1],ann["cost"][1],ann["op"][1],ann["net"][1]]},index=["Total Revenue","Cost Of Revenue","Operating Income","Net Income"])
  cash=pd.DataFrame({current:[ann["cfo"][0]],prior:[ann["cfo"][1]]},index=["Operating Cash Flow"])
  record={**member,**calc(info,income,balance,cash),"company":member["company"],"sector":member["sector"]}
  usable=sum(pd.notna(record.get(k)) for k in ["op_profit","accruals","roa","cashgen","gross_margin","lev","asset_growth","f_score","snoa","z_score","btm"])
  if not usable:record["data_error"]="No matching SEC XBRL facts found for this CIK."
  rows.append(record)
 return pd.DataFrame(rows).sort_values("ticker").reset_index(drop=True)

def get_prices(tickers,period):
 tickers=list(dict.fromkeys(tickers))
 spans={"1D":("1d","5m"),"1W":("5d","1d"),"1M":("1mo","1d"),"YTD":("ytd","1d"),"1Y":("1y","1d"),"2Y":("2y","1d"),"5Y":("5y","1d"),"10Y":("10y","1d")}
 span,interval=spans[period]
 raw=yf.download(tickers,period=span,interval=interval,auto_adjust=True,progress=False,group_by="ticker")
 out={}
 for ticker in tickers:
  try:
   series=raw[ticker]["Close"] if isinstance(raw.columns,pd.MultiIndex) else raw["Close"]
   if isinstance(series,pd.DataFrame):series=series.iloc[:,0]
   series=series.dropna()
   if len(series):out[ticker]=series/series.iloc[0]*100
  except Exception:pass
 return pd.DataFrame(out)

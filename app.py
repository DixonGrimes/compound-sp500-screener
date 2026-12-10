import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.data import METRICS,fetch_universe,get_prices

st.set_page_config(page_title="Compound | S&P 500",page_icon="C",layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
:root{--forest:#12372e;--green:#16846b;--ink:#1c3028;--muted:#718178}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:#f3f6f3;color:var(--ink)}.block-container{max-width:1480px;padding-top:1.4rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#fbfdfb;border-right:1px solid #dfe8e2}h1,h2,h3{font-family:'Manrope',sans-serif;letter-spacing:-.035em;color:var(--forest)}
.hero{background:radial-gradient(circle at 85% 15%,#3e9770 0,transparent 28%),linear-gradient(115deg,#102b24,#164c3c 64%,#226a50);padding:34px 38px;border-radius:24px;color:#f5fff8;margin:0 0 22px;box-shadow:0 14px 34px #12372e18;position:relative;overflow:hidden}
.hero:after{content:'◒';position:absolute;right:6%;top:-75px;font-size:260px;line-height:1;color:#fff;opacity:.07}
.hero h1{font-size:2.35rem;color:white;margin:.35rem 0}.hero p{color:#d0e6d9;margin:0}.hero small{color:#a8dec0;text-transform:uppercase;letter-spacing:.16em;font-weight:700}
.card{background:linear-gradient(145deg,#fff,#fafffc);padding:18px 20px;border-radius:17px;border:1px solid #e1eae4;box-shadow:0 5px 18px #153c2c09;min-height:112px}
.card b{font-size:.78rem;text-transform:uppercase;letter-spacing:.08em;color:#73837a}.card h2{font-size:1.65rem;margin:.55rem 0 0;color:#143c30}
.head{font-size:1.25rem;font-weight:800;color:#173b30;margin:22px 0 4px}
.stTabs [data-baseweb="tab-list"]{gap:8px}.stTabs [data-baseweb="tab"]{background:#edf3ef;border-radius:11px 11px 0 0;padding:10px 18px;color:#52655b;font-weight:700}.stTabs [aria-selected="true"]{background:white;color:#147457}
div[data-testid="stDataFrame"]{border:1px solid #dfe8e2;border-radius:14px;overflow:hidden}div[data-testid="stExpander"]{background:white;border:1px solid #e1e9e3;border-radius:12px}
</style>""",unsafe_allow_html=True)

@st.cache_data(ttl=28800,show_spinner=False)
def load_fundamentals(data_source_version="sec-xbrl-v1"):return fetch_universe()
@st.cache_data(ttl=1200,show_spinner=False)
def load_prices(ts,period):return get_prices(list(ts),period)

with st.sidebar:
 st.title("Compound")
 st.caption("SEC filings · Yahoo prices")
 if st.button("Refresh S&P 500 data",type="primary",use_container_width=True):
  load_fundamentals.clear()
  try:st.session_state.universe=fetch_universe()
  except Exception as e:st.error(str(e))
if "universe" not in st.session_state:
 with st.spinner("Loading SEC annual fundamentals and Yahoo price data..."):
  try:st.session_state.universe=load_fundamentals()
  except Exception as e:st.error("Could not load the universe: "+str(e))
if "universe" not in st.session_state:st.stop()
df=st.session_state.universe.copy()
for _,(key,_) in METRICS.items():
 if key not in df:df[key]=np.nan
if "market_cap" not in df:df["market_cap"]=np.nan
if not pd.to_numeric(df["market_cap"],errors="coerce").notna().any():
 st.warning("Market capitalization could not be calculated from SEC share counts and Yahoo prices. The market-cap filter is disabled for now.")
def display_value(x):return "—" if pd.isna(x) else format(x,".1%") if abs(x)<2 else format(x,".1f")
with st.sidebar:
 st.markdown("---")
 sectors=st.multiselect("Sector",sorted(df.sector.dropna().unique()))
 caps=pd.to_numeric(df["market_cap"],errors="coerce").dropna()/1e9
 if len(caps):
  maxcap=max(1,int(caps.max()))
  caprange=st.slider("Market cap (USD bn)",0,maxcap,(0,maxcap),step=max(1,maxcap//200))
 else:
  caprange=None
  st.caption("Market cap filter unavailable")
 demean=st.toggle("Demean metrics within sector")
 selected=st.multiselect("Rank using",list(METRICS),default=list(METRICS)[:6])
 st.markdown("Metric range filters")
 filters=[]
 for label,(key,_) in METRICS.items():
  vals=pd.to_numeric(df[key],errors="coerce").dropna()
  if len(vals)>1 and vals.min()<vals.max():
   lo,hi=float(vals.quantile(.01)),float(vals.quantile(.99))
   with st.expander(label):
    bounds=st.slider("Allowed range",lo,hi,(lo,hi),key="filter_"+key,format="%.2f")
    filters.append((key,*bounds))
base=df[df.sector.isin(sectors)] if sectors else df.copy()
if caprange is not None:base=base[pd.to_numeric(base.market_cap,errors="coerce").div(1e9).between(*caprange)]
for key,lo,hi in filters:base=base[pd.to_numeric(base[key],errors="coerce").between(lo,hi)]
ranked=base.copy();rank_cols=[]
for label in selected:
 key,higher=METRICS[label];col=key+"_rank"
 if demean:
  ranked[col]=ranked.groupby("sector")[key].transform(lambda s:(s-s.mean())/s.std(ddof=0) if s.std(ddof=0) else 0)
  if not higher:ranked[col]*=-1
 else:ranked[col]=ranked[key].rank(pct=True,ascending=higher)
 rank_cols.append(col)
ranked["rank_score"]=ranked[rank_cols].mean(axis=1) if rank_cols else np.nan
ranked=ranked.sort_values("rank_score",ascending=False,na_position="last")
metric_keys=[item[0] for item in METRICS.values()]
data_coverage=int(ranked[metric_keys].notna().any(axis=1).sum()) if len(ranked) else 0
if len(ranked) and data_coverage==0:st.warning("The company list loaded, but SEC XBRL returned no usable fundamentals. Open Data diagnostics below.")
st.markdown("<div class='hero'><small>SEC EDGAR FUNDAMENTALS · S&P 500</small><h1>Quality, cash flow & value — in one view.</h1><p>Compare the financial strength of the companies shaping the market.</p></div>",unsafe_allow_html=True)
top=ranked.iloc[0] if len(ranked) and data_coverage>0 else None
cards=st.columns(4)
summary=[("Companies in view",str(len(ranked))),("Top-ranked",str(top.ticker) if top is not None else "—"),("Median F-score",display_value(ranked.f_score.median()) if len(ranked) else "—"),("Median cash generation",display_value(ranked.cashgen.median()) if len(ranked) else "—")]
for col,(label,val) in zip(cards,summary):col.markdown("<div class='card'><b>"+label+"</b><h2>"+val+"</h2></div>",unsafe_allow_html=True)
st.markdown("<div class='head'>The screen</div>",unsafe_allow_html=True)
cols=["ticker","company","sector","market_cap","rank_score"]+[v[0] for v in METRICS.values()]
table=ranked[cols].copy().rename(columns={"ticker":"Ticker","company":"Company","sector":"Sector","market_cap":"Market cap","rank_score":"Rank score"}|{v[0]:k for k,v in METRICS.items()})
for label,(key,_) in METRICS.items():
 if key in {"op_profit","accruals","roa","cashgen","gross_margin","lev","asset_growth","snoa","btm"}:
  table[label]=ranked[key].map(lambda x:"—" if pd.isna(x) else format(x,".1%")).values
 elif key=="f_score":
  table[label]=ranked[key].map(lambda x:"—" if pd.isna(x) else format(x,".0f")).values
 else:
  table[label]=ranked[key].map(lambda x:"—" if pd.isna(x) else format(x,".1f")).values
table["Market cap"]=ranked.market_cap.map(lambda x:"$"+format(x/1e9,",.0f")+"B" if pd.notna(x) else "—").values
table["Rank score"]=ranked.rank_score.map(lambda x:"—" if pd.isna(x) else format(x,".2f")).values
st.dataframe(table,use_container_width=True,hide_index=True,height=420)
with st.expander("Data diagnostics"):
 if "data_error" in ranked and ranked.data_error.notna().any():
  st.caption("Sample SEC XBRL coverage issues. Some nonstandard company tags may not map to standard US-GAAP facts.")
  st.dataframe(ranked.loc[ranked.data_error.notna(),["ticker","data_error"]].head(12),use_container_width=True,hide_index=True)
 else:st.caption("No request errors were recorded for the visible companies.")
st.markdown("<div class='head'>Performance comparison</div>",unsafe_allow_html=True)
a,b,c=st.columns([1.4,1,1]);default=str(top.ticker) if top is not None else str(df.ticker.iloc[0])
with a:stocks=st.multiselect("Companies",df.ticker.tolist(),[default],max_selections=8)
with b:period=st.selectbox("Period",["1D","1W","1M","YTD","1Y","2Y","5Y","10Y"],index=4)
with c:benchmark=st.toggle("Include S&P 500",True)
tickers=stocks+(["^GSPC"] if benchmark else [])
if tickers:
 prices=load_prices(tuple(tickers),period)
 if len(prices.columns):
  fig=go.Figure()
  for ticker in prices.columns:fig.add_trace(go.Scatter(x=prices.index,y=prices[ticker],name="S&P 500" if ticker=="^GSPC" else ticker))
  fig.update_layout(height=420,hovermode="x unified",yaxis_title="Growth of $100",paper_bgcolor="white",plot_bgcolor="white")
  st.plotly_chart(fig,use_container_width=True)
st.markdown("<div class='head'>Explore the universe</div>",unsafe_allow_html=True)
left,right=st.columns(2)
with left:
 v=ranked.dropna(subset=["btm","roa"])
 if len(v):st.plotly_chart(px.scatter(v,x="btm",y="roa",size="market_cap",color="sector",hover_name="company",title="Value and profitability"),use_container_width=True)
with right:
 v=ranked.groupby("sector",as_index=False).agg(roa=("roa","median"),fscore=("f_score","median"))
 if len(v):st.plotly_chart(px.bar(v.sort_values("roa"),x="roa",y="sector",color="fscore",orientation="h",title="Sector quality"),use_container_width=True)
with st.expander("Metric guide and caveats"):
 st.write("Operating profitability = operating income / equity. Earnings vs cash flow = (net income - operating cash flow) / assets. Profit on beginning assets = net income / prior assets. Cash generation = operating cash flow / assets. Gross margin = (revenue - cost of revenue) / revenue. Liabilities/assets = total liabilities / total assets. Asset growth = annual change in assets. F-score is simplified Piotroski-style. SNOA = (assets - cash - operating liabilities) / assets. Altman Z is most relevant to industrial firms. Book/market = equity / market cap. Yahoo values can be missing or revised. Research use only.")


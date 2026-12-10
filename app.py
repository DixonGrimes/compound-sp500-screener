import math
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import METRICS, fetch_universe, get_prices

st.set_page_config(page_title="Compound | S&P 500", page_icon="◒", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
    :root {
        --forest: #12372e;
        --green: #16846b;
        --ink: #1c3028;
        --muted: #718178;
        --line: #dfe8e2;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f2f6f3; color: var(--ink); }
    .block-container { max-width: 1500px; padding: 1.25rem 2rem 3rem; }
    [data-testid="stSidebar"] { background: #fbfdfb; border-right: 1px solid var(--line); }
    h1, h2, h3 { font-family: 'Manrope', sans-serif; letter-spacing: -.035em; color: var(--forest); }
    .hero {
        background: radial-gradient(circle at 88% 8%, #50a77c 0, transparent 27%),
                    linear-gradient(116deg, #102b24, #164c3c 62%, #276c50);
        padding: 34px 40px; border-radius: 24px; color: #f4fff7; margin: 0 0 20px;
        box-shadow: 0 16px 38px #12372e19; position: relative; overflow: hidden;
    }
    .hero:after { content: '◒'; position: absolute; right: 6%; top: -78px; font-size: 270px; line-height: 1; color: white; opacity: .07; }
    .hero-kicker { color: #b4e2c4; text-transform: uppercase; letter-spacing: .17em; font-size: .76rem; font-weight: 800; }
    .hero h1 { color: white; font-size: clamp(2rem, 3vw, 2.7rem); margin: .5rem 0 .3rem; line-height: 1.12; }
    .hero p { color: #d5eadb; margin: 0; font-size: 1.03rem; }
    .source-line { color: #64766c; font-size: .83rem; padding: 0 2px 12px; }
    [data-testid="stMetric"] { background: linear-gradient(145deg, #fff, #fafffc); padding: 16px 18px; border: 1px solid var(--line); border-radius: 16px; box-shadow: 0 5px 18px #153c2c09; }
    [data-testid="stMetricLabel"] { color: #65776d; }
    .section-note { color: #718178; font-size: .9rem; margin-top: -.35rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid #dfe8e2; }
    .stTabs [data-baseweb="tab"] { background: #eaf1ec; border-radius: 11px 11px 0 0; padding: 10px 18px; color: #52655b; font-weight: 700; }
    .stTabs [aria-selected="true"] { background: white; color: #147457; }
    div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
    div[data-testid="stExpander"] { background: white; border: 1px solid #e1e9e3; border-radius: 12px; }
    div.stButton > button[kind="primary"] { background: var(--forest); border: 0; }
    @media (max-width: 800px) {
        .block-container { padding: 1rem 1rem 2rem; }
        .hero { padding: 26px 24px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_sec_contact_email():
    try:
        return str(st.secrets.get("SEC_CONTACT_EMAIL", "") or os.getenv("SEC_CONTACT_EMAIL", "")).strip()
    except Exception:
        return os.getenv("SEC_CONTACT_EMAIL", "").strip()


sec_contact_email = get_sec_contact_email()


@st.cache_data(ttl=28800, show_spinner=False)
def load_fundamentals(data_source_version='sec-xbrl-v3', contact_email=''):
    return fetch_universe(contact_email)


@st.cache_data(ttl=1200, show_spinner=False)
def load_prices(tickers, period):
    return get_prices(list(tickers), period)


with st.sidebar:
    st.title("Compound")
    st.caption("SEC filings · Yahoo prices")
    st.markdown("### Build your screen")
    if st.button("Refresh S&P 500 data", type="primary", use_container_width=True):
        load_fundamentals.clear()
        try:
            st.session_state.universe = fetch_universe(sec_contact_email)
        except Exception as exc:
            st.error(str(exc))

if "universe" not in st.session_state:
    with st.spinner("Loading SEC annual fundamentals and current share prices…"):
        try:
            st.session_state.universe = load_fundamentals(contact_email=sec_contact_email)
        except Exception as exc:
            st.error("Could not load the universe: " + str(exc))
if "universe" not in st.session_state:
    st.stop()

# Streamlit keeps session_state when the source code updates. Clear the old Yahoo-only
# table once so the new SEC fundamentals are fetched in this session.
if st.session_state.get("universe_version") != "sec-xbrl-v2":
    st.session_state.pop("universe", None)
    st.session_state["universe_version"] = "sec-xbrl-v2"

df = st.session_state.universe.copy()
for _, (key, _) in METRICS.items():
    if key not in df:
        df[key] = np.nan
if "market_cap" not in df:
    df["market_cap"] = np.nan

with st.sidebar:
    st.markdown("---")
    sector_options = sorted(df["sector"].dropna().unique()) if "sector" in df else []
    sectors = st.multiselect("Sector", sector_options, help="Leave empty to include every sector.")
    cap_values = pd.to_numeric(df["market_cap"], errors="coerce").dropna() / 1e9
    if len(cap_values):
        cap_max = max(1, int(math.ceil(cap_values.max())))
        cap_range = st.slider("Market cap (USD billions)", 0, cap_max, (0, cap_max), step=max(1, cap_max // 250))
    else:
        cap_range = None
        st.caption("Market cap filter unavailable until share counts and prices load.")
    demean = st.toggle("Compare within each sector", help="Convert selected metrics to sector-relative z-scores before ranking.")
    selected_metrics = st.multiselect(
        "Rank using metrics",
        list(METRICS),
        default=list(METRICS),
        help="A high rating rewards stronger profitability, cash generation, and value signals; inverse metrics are ranked in the favorable direction.",
    )
    coverage_choice = st.selectbox("Minimum selected data", ["Any selected metric", "At least half", "All selected metrics"], index=1)
    minimum_coverage = 1
    if selected_metrics:
        if coverage_choice == "At least half":
            minimum_coverage = math.ceil(len(selected_metrics) / 2)
        elif coverage_choice == "All selected metrics":
            minimum_coverage = len(selected_metrics)
        st.caption(f"Company must have {minimum_coverage} of {len(selected_metrics)} selected metrics to receive a rank.")

    st.markdown("### Metric range filters")
    metric_filters = []
    for label, (key, _) in METRICS.items():
        values = pd.to_numeric(df[key], errors="coerce").dropna()
        if not len(values):
            with st.expander(label):
                st.caption("No reported values in the current data set.")
            continue
        low, high = float(values.min()), float(values.max())
        step = 1.0 if key == "f_score" else max((high - low) / 200, 0.001)
        with st.expander(label):
            low_col, high_col = st.columns(2)
            minimum = low_col.number_input("Minimum", value=low, step=step, format="%.3f", key="low_" + key)
            maximum = high_col.number_input("Maximum", value=high, step=step, format="%.3f", key="high_" + key)
            if minimum > maximum:
                st.caption("Minimum is above maximum; this range will be skipped.")
            else:
                metric_filters.append((key, minimum, maximum))

filtered = df.copy()
if sectors:
    filtered = filtered[filtered["sector"].isin(sectors)]
if cap_range is not None:
    filtered = filtered[pd.to_numeric(filtered["market_cap"], errors="coerce").div(1e9).between(*cap_range)]
for key, minimum, maximum in metric_filters:
    filtered = filtered[pd.to_numeric(filtered[key], errors="coerce").between(minimum, maximum)]

ranked = filtered.copy()
rank_columns = []
for label in selected_metrics:
    key, higher_is_better = METRICS[label]
    rank_column = key + "_rank"
    if demean:
        ranked[rank_column] = ranked.groupby("sector")[key].transform(
            lambda series: (series - series.mean()) / series.std(ddof=0) if series.std(ddof=0) else 0
        )
        if not higher_is_better:
            ranked[rank_column] *= -1
    else:
        ranked[rank_column] = ranked[key].rank(pct=True, ascending=True if higher_is_better else False)
    rank_columns.append(rank_column)

ranked["metrics_present"] = ranked[rank_columns].notna().sum(axis=1) if rank_columns else 0
ranked["rank_score"] = ranked[rank_columns].mean(axis=1) if rank_columns else np.nan
if rank_columns:
    ranked.loc[ranked["metrics_present"] < minimum_coverage, "rank_score"] = np.nan
ranked = ranked.sort_values("rank_score", ascending=False, na_position="last")
metric_keys = [value[0] for value in METRICS.values()]
rankable = ranked[ranked["rank_score"].notna()]
data_coverage = int(ranked[metric_keys].notna().any(axis=1).sum()) if len(ranked) else 0
top = rankable.iloc[0] if len(rankable) else None

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">SEC EDGAR fundamentals · S&P 500</div>
      <h1>Quality, cash flow & value — in one view.</h1>
      <p>Screen the companies shaping the market, then compare their long-term performance.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='source-line'>Annual financials from SEC XBRL · Historical prices and latest share prices from Yahoo Finance · "
    + str(data_coverage)
    + " companies in the current screen have at least one usable fundamental metric.</div>",
    unsafe_allow_html=True,
)

kpis = st.columns(4)
kpis[0].metric("Companies in screen", f"{len(ranked):,}")
kpis[1].metric("Companies with fundamentals", f"{data_coverage:,}", help="At least one of the eleven metrics has a reported value.")
kpis[2].metric("Highest rated", str(top["ticker"]) if top is not None else "—")
kpis[3].metric("Median F-score", f"{ranked['f_score'].median():.0f} / 9" if ranked["f_score"].notna().any() else "—")

overview_tab, rankings_tab, performance_tab, explore_tab = st.tabs(
    ["Overview", "Rankings", "Performance", "Explore"]
)

with overview_tab:
    st.subheader("At a glance")
    st.markdown("<div class='section-note'>Your filters and ranking choices apply across every section.</div>", unsafe_allow_html=True)
    if top is not None:
        st.markdown("#### Leading companies")
        leaders = rankable.head(3)
        leader_columns = st.columns(max(1, len(leaders)))
        for column, (_, leader) in zip(leader_columns, leaders.iterrows()):
            with column:
                st.metric(str(leader["ticker"]), f"{leader['rank_score']:.2f}", help="Composite percentile or sector-relative score.")
                st.write(str(leader["company"]))
                st.caption(str(leader["sector"]))
    elif len(ranked):
        st.info("No company meets the selected metric-coverage requirement. Choose fewer metrics or lower the requirement in the sidebar.")
    else:
        st.info("No companies match the current filters.")

    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### Highest composite ratings")
        if len(rankable):
            leaders_plot = rankable.head(12).sort_values("rank_score", ascending=True)
            fig = px.bar(
                leaders_plot,
                x="rank_score",
                y="ticker",
                color="sector",
                hover_name="company",
                orientation="h",
                labels={"rank_score": "Composite score", "ticker": ""},
            )
            fig.update_layout(template="plotly_white", height=440, margin=dict(l=10, r=10, t=20, b=20), legend_title_text="Sector")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("Composite ratings will appear when selected metrics have enough data.")
    with right:
        st.markdown("#### Metric coverage")
        coverage = ranked[metric_keys].notna().sum().sort_values()
        if len(coverage):
            coverage_frame = coverage.rename_axis("metric").reset_index(name="companies")
            coverage_frame["metric"] = coverage_frame["metric"].map(
                {key: label for label, (key, _) in METRICS.items()}
            )
            coverage_fig = px.bar(
                coverage_frame,
                x="companies",
                y="metric",
                orientation="h",
                color="companies",
                color_continuous_scale=["#d7e8dd", "#16846b"],
                labels={"companies": "Companies", "metric": ""},
            )
            coverage_fig.update_layout(template="plotly_white", height=440, margin=dict(l=10, r=10, t=20, b=20), coloraxis_showscale=False)
            st.plotly_chart(coverage_fig, use_container_width=True)

with rankings_tab:
    st.subheader("Company rankings")
    st.markdown(
        "<div class='section-note'>All eleven raw metrics are shown. The composite score averages each selected metric’s favorable-direction rank, or its sector-relative z-score.</div>",
        unsafe_allow_html=True,
    )
    display_columns = ["ticker", "company", "sector", "market_cap", "rank_score", "metrics_present"] + metric_keys
    table = ranked[display_columns].copy()
    table = table.rename(
        columns={
            "ticker": "Ticker",
            "company": "Company",
            "sector": "Sector",
            "market_cap": "Market cap",
            "rank_score": "Composite score",
            "metrics_present": "Metrics used",
            **{key: label for label, (key, _) in METRICS.items()},
        }
    )
    percent_keys = {"op_profit", "accruals", "roa", "cashgen", "gross_margin", "lev", "asset_growth", "snoa", "btm"}
    for label, (key, _) in METRICS.items():
        if key in percent_keys:
            table[label] = ranked[key].map(lambda value: "—" if pd.isna(value) else f"{value:.1%}").values
        elif key == "f_score":
            table[label] = ranked[key].map(lambda value: "—" if pd.isna(value) else f"{value:.0f} / 9").values
        else:
            table[label] = ranked[key].map(lambda value: "—" if pd.isna(value) else f"{value:.2f}").values
    table["Market cap"] = ranked["market_cap"].map(lambda value: "—" if pd.isna(value) else "$" + format(value / 1e9, ",.0f") + "B").values
    table["Composite score"] = ranked["rank_score"].map(lambda value: "—" if pd.isna(value) else f"{value:.3f}").values
    st.dataframe(table, use_container_width=True, hide_index=True, height=530)
    csv = ranked.to_csv(index=False).encode("utf-8")
    st.download_button("Download filtered companies as CSV", csv, "compound-sp500-screen.csv", "text/csv")
    with st.expander("Data diagnostics"):
        if "data_error" in ranked and ranked["data_error"].notna().any():
            st.caption("Some companies have partial filings, unusual tags, or missing current prices.")
            st.dataframe(
                ranked.loc[ranked["data_error"].notna(), ["ticker", "company", "data_error"]].head(20),
                use_container_width=True,
                hide_index=True,
            )
        request_errors = df.attrs.get("sec_request_errors", [])
        if request_errors:
            st.caption(f"{df.attrs.get('sec_requests_failed', len(request_errors))} SEC frame requests failed. Sample:")
            st.code("\n".join(request_errors))
        if not ranked[metric_keys].notna().any().any():
            st.warning("No usable fundamentals are in this result. Check whether SEC XBRL requests succeeded and loosen the filters.")

with performance_tab:
    st.subheader("Performance comparison")
    st.markdown("<div class='section-note'>Compare any S&P 500 companies with each other and the S&P 500 index. Returns are rebased to 100 at the start of the selected period.</div>", unsafe_allow_html=True)
    automatic = str(top["ticker"]) if top is not None else (str(df["ticker"].iloc[0]) if len(df) else None)
    if automatic:
        controls = st.columns([1.5, 0.75, 0.8])
        with controls[0]:
            choices = st.multiselect(
                "Companies",
                sorted(df["ticker"].dropna().unique().tolist()),
                default=[automatic],
                max_selections=8,
                help="Choose up to eight individual companies.",
            )
        with controls[1]:
            period = st.selectbox("Period", ["1D", "1W", "1M", "YTD", "1Y", "2Y", "5Y", "10Y"], index=4)
        with controls[2]:
            include_index = st.toggle("Include S&P 500", value=True)
        tickers = choices + (["^GSPC"] if include_index else [])
        if tickers:
            with st.spinner("Loading price history…"):
                prices = load_prices(tuple(tickers), period)
            if len(prices.columns):
                figure = go.Figure()
                for ticker in prices.columns:
                    figure.add_trace(
                        go.Scatter(
                            x=prices.index,
                            y=prices[ticker],
                            name="S&P 500" if ticker == "^GSPC" else ticker,
                            mode="lines",
                            line={"width": 2.5 if ticker == "^GSPC" else 1.8},
                        )
                    )
                figure.update_layout(
                    template="plotly_white",
                    height=500,
                    hovermode="x unified",
                    yaxis_title="Growth of $100",
                    xaxis_title="",
                    margin=dict(l=10, r=20, t=20, b=10),
                    legend_title_text="",
                )
                st.plotly_chart(figure, use_container_width=True)
            else:
                st.warning("Yahoo Finance returned no prices for this selection and period.")
        else:
            st.info("Choose at least one company to show the comparison.")
    else:
        st.info("The S&P 500 constituent list is empty.")

with explore_tab:
    st.subheader("Explore the universe")
    st.markdown("<div class='section-note'>Use these views to compare valuation, profitability, and sector-level metric profiles.</div>", unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        scatter = ranked.dropna(subset=["btm", "roa"])
        st.markdown("#### Value and profitability")
        if len(scatter):
            scatter = scatter[scatter["market_cap"].fillna(0) > 0]
            if len(scatter):
                scatter_figure = px.scatter(
                    scatter,
                    x="btm",
                    y="roa",
                    size="market_cap",
                    color="sector",
                    hover_name="company",
                    hover_data={"ticker": True, "market_cap": ":,.0f"},
                    labels={"btm": "Book / market", "roa": "Profit on beginning assets", "market_cap": "Market cap"},
                    size_max=42,
                )
                scatter_figure.update_layout(template="plotly_white", height=470, margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(scatter_figure, use_container_width=True)
            else:
                st.caption("Market cap is needed to size this chart.")
        else:
            st.caption("The current screen does not have enough value and profitability data for this chart.")

    with right:
        st.markdown("#### Median profitability by sector")
        sector_quality = ranked.groupby("sector", as_index=False).agg(
            roa=("roa", "median"), fscore=("f_score", "median")
        ).dropna(subset=["roa"])
        if len(sector_quality):
            quality_figure = px.bar(
                sector_quality.sort_values("roa"),
                x="roa",
                y="sector",
                color="fscore",
                orientation="h",
                color_continuous_scale="YlGn",
                labels={"roa": "Median profit on beginning assets", "sector": "", "fscore": "Median F-score"},
            )
            quality_figure.update_layout(template="plotly_white", height=470, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(quality_figure, use_container_width=True)
        else:
            st.caption("Sector profitability will appear when filing data is available.")

    st.markdown("#### Sector metric profile")
    if len(ranked):
        profile_source = ranked.copy()
        profile_columns = {}
        for label, (key, higher_is_better) in METRICS.items():
            column = "profile_" + key
            profile_source[column] = profile_source[key].rank(pct=True, ascending=not higher_is_better)
            profile_columns[column] = label
        profile = profile_source.groupby("sector")[list(profile_columns)].median()
        profile = profile.rename(columns=profile_columns)
        if profile.notna().any().any():
            heatmap = px.imshow(
                profile,
                aspect="auto",
                color_continuous_scale="RdYlGn",
                range_color=(0, 1),
                labels={"x": "Metric", "y": "Sector", "color": "Favorable percentile"},
            )
            heatmap.update_layout(template="plotly_white", height=520, margin=dict(l=10, r=10, t=20, b=20))
            st.plotly_chart(heatmap, use_container_width=True)
            st.caption("Green means a stronger median favorable-direction percentile within the currently filtered universe.")
    else:
        st.caption("Apply a wider screen to compare sectors.")

with st.expander("Metric guide and data notes"):
    st.write(
        "Operating profitability = operating income / equity. Earnings vs cash flow = (net income − operating cash flow) / assets, with lower values preferred. "
        "Profit on beginning assets = annual net income / prior-year assets. Cash generation = operating cash flow / assets. "
        "Gross margin = (revenue − cost of revenue) / revenue. Liabilities/assets = total liabilities / total assets. "
        "Asset growth = annual change in assets, with lower growth ranked favorably. The 0–9 F-score is a Piotroski-style score built from available profitability, "
        "accrual, leverage, liquidity, share-count, margin, and turnover signals; missing signals are omitted. SNOA = (assets − cash − operating liabilities) / assets. "
        "Altman Z uses the original public-company formula and is less meaningful for financial companies. Book/market = shareholder equity / market capitalization. "
        "Fundamentals use standard SEC XBRL tags; company extensions may be missing. Historical price charts use Yahoo Finance. Research tool only."
    )

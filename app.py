import html
import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import METRICS, fetch_universe, get_prices

# Transparent screening heuristics for the optional Buy / Hold / Sell view.
# These do not change the app's existing composite ranking calculations.
SIGNAL_RULES = {
    "op_profit": ("≥ 15%", "< 0%", lambda value: value >= 0.15, lambda value: value < 0),
    "accruals": ("≤ 0%", "≥ 5%", lambda value: value <= 0, lambda value: value >= 0.05),
    "roa": ("≥ 5%", "< 0%", lambda value: value >= 0.05, lambda value: value < 0),
    "cashgen": ("≥ 8%", "< 0%", lambda value: value >= 0.08, lambda value: value < 0),
    "gross_margin": ("≥ 40%", "< 20%", lambda value: value >= 0.40, lambda value: value < 0.20),
    "lev": ("≤ 50%", "≥ 80%", lambda value: value <= 0.50, lambda value: value >= 0.80),
    "asset_growth": ("0% to 20%", "< -20% or > 30%", lambda value: 0 <= value <= 0.20, lambda value: value < -0.20 or value > 0.30),
    "f_score": ("≥ 7 / 9", "≤ 2 / 9", lambda value: value >= 7, lambda value: value <= 2),
    "snoa": ("≤ 20%", "≥ 50%", lambda value: value <= 0.20, lambda value: value >= 0.50),
    "z_score": ("≥ 3.0", "< 1.8", lambda value: value >= 3.0, lambda value: value < 1.8),
    "btm": ("≥ 10%", "< 2%", lambda value: value >= 0.10, lambda value: value < 0.02),
}


def metric_signal(metric_key, value):
    if pd.isna(value) or not np.isfinite(value):
        return "Missing"
    _, _, is_buy, is_sell = SIGNAL_RULES[metric_key]
    if is_buy(value):
        return "Buy"
    if is_sell(value):
        return "Sell"
    return "Hold"


SIGNAL_CUTOFFS = [
    ("Operating profitability", "≥ 15%", "< 0%", "0% to <15%"),
    ("Earnings vs cash flow", "≤ 0%", "≥ 5%", ">0% to <5%"),
    ("Profit on beginning assets", "≥ 5%", "< 0%", "0% to <5%"),
    ("Cash generation", "≥ 8%", "< 0%", "0% to <8%"),
    ("Gross margin", "≥ 40%", "< 20%", "20% to <40%"),
    ("Liabilities / assets", "≤ 50%", "≥ 80%", ">50% to <80%"),
    ("Asset growth", "0% to 20%", "< -20% or > 30%", "Decline of 20% to 0%, or >20% to 30% growth"),
    ("F-score", "≥ 7 / 9", "≤ 2 / 9", "3 / 9 to 6 / 9"),
    ("SNOA", "≤ 20%", "≥ 50%", ">20% to <50%"),
    ("Altman Z-score", "≥ 3.0", "< 1.8", "1.8 to <3.0"),
    ("Book / market", "≥ 10%", "< 2%", "2% to <10%"),
]

st.set_page_config(page_title="Compound | S&P 500", page_icon="◒", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
    :root {
        --forest: #12372e;
        --forest-soft: #1b5745;
        --green: #16846b;
        --ink: #1c3028;
        --muted: #718178;
        --line: #dfe8e2;
        --surface: rgba(255,255,255,.88);
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        color: var(--ink);
        background:
          radial-gradient(ellipse at 92% 2%, rgba(91,163,123,.10), transparent 25rem),
          radial-gradient(ellipse at 4% 58%, rgba(86,139,116,.06), transparent 28rem),
          #f3f7f4;
    }
    .block-container { max-width: 1540px; padding: 1.55rem 2.25rem 3.5rem; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #fbfdfb 0%, #f6faf7 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.25rem; }
    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif;
        letter-spacing: -.035em;
        color: var(--forest);
    }
    h2 { margin-top: .35rem; }
    .hero {
        background:
          radial-gradient(circle at 88% 0%, rgba(110,190,143,.56), transparent 24%),
          linear-gradient(116deg, #102b24 0%, #164c3c 60%, #276c50 100%);
        padding: 38px 42px;
        border: 1px solid rgba(255,255,255,.12);
        border-radius: 24px;
        color: #f4fff7;
        margin: 0 0 18px;
        box-shadow: 0 18px 46px rgba(18,55,46,.12);
        position: relative;
        overflow: hidden;
    }
    .hero:after {
        content: '◒';
        position: absolute;
        right: 7%;
        top: -72px;
        font-size: 260px;
        line-height: 1;
        color: white;
        opacity: .055;
        pointer-events: none;
    }
    .hero-kicker {
        color: #b4e2c4;
        text-transform: uppercase;
        letter-spacing: .16em;
        font-size: .72rem;
        font-weight: 800;
    }
    .hero h1 {
        color: white;
        font-size: clamp(2rem, 3vw, 2.65rem);
        margin: .55rem 0 .45rem;
        line-height: 1.12;
    }
    .hero p { color: #d5eadb; margin: 0; font-size: 1.02rem; max-width: 46rem; }
    .source-line {
        display: inline-block;
        color: #60736a;
        font-size: .82rem;
        padding: 8px 12px;
        margin: 0 0 14px 2px;
        border: 1px solid #e2ebe5;
        border-radius: 999px;
        background: rgba(255,255,255,.62);
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #fff, #f9fcfa);
        padding: 17px 19px;
        border: 1px solid var(--line);
        border-radius: 17px;
        box-shadow: 0 7px 22px rgba(21,60,44,.045);
        min-height: 100px;
    }
    [data-testid="stMetricLabel"] { color: #65776d; font-size: .82rem; }
    [data-testid="stMetricValue"] { color: var(--forest); font-family: 'Manrope', sans-serif; }
    .section-note { color: var(--muted); font-size: .91rem; margin: -.35rem 0 1rem; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 7px;
        border-bottom: 1px solid var(--line);
        padding: 0 0 2px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 10px 10px 0 0;
        padding: 11px 17px;
        color: #607168;
        font-weight: 700;
    }
    .stTabs [aria-selected="true"] {
        background: white;
        color: #147457;
        box-shadow: inset 0 -2px 0 #16846b;
    }
    [data-testid="stPlotlyChart"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 8px;
        box-shadow: 0 6px 20px rgba(21,60,44,.035);
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 5px 18px rgba(21,60,44,.035);
    }
    div[data-testid="stExpander"] {
        background: rgba(255,255,255,.88);
        border: 1px solid #e1e9e3;
        border-radius: 13px;
        box-shadow: 0 4px 14px rgba(21,60,44,.025);
    }
    div.stButton > button[kind="primary"] {
        background: var(--forest);
        border: 0;
        border-radius: 10px;
        min-height: 2.7rem;
        box-shadow: 0 5px 14px rgba(18,55,46,.13);
    }
    div.stButton > button[kind="primary"]:hover { background: var(--forest-soft); border: 0; }
    [data-testid="stSidebar"] [data-testid="stExpander"] { background: #fff; }
    .guide-lede {
        color: #63766c;
        font-size: .92rem;
        line-height: 1.6;
        padding: 12px 15px;
        background: #f3f8f4;
        border: 1px solid #e1ebe4;
        border-radius: 12px;
        margin: 0 0 16px;
    }
    .guide-heading {
        color: var(--forest);
        font-family: 'Manrope', sans-serif;
        font-size: 1.08rem;
        font-weight: 800;
        margin: 8px 0 10px;
    }
    .guide-note {
        color: #63766c;
        font-size: .89rem;
        line-height: 1.65;
        padding: 14px 16px;
        background: #fff;
        border: 1px solid #e1ebe4;
        border-radius: 13px;
        height: 100%;
    }
    .guide-note strong { color: var(--forest); }
    .guide-table-wrap {
        width: 100%;
        overflow: hidden;
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 14px;
        box-shadow: 0 5px 18px rgba(21,60,44,.035);
    }
    .guide-table { width: 100%; border-collapse: collapse; font-size: .88rem; }
    .guide-table th {
        text-align: left;
        color: #52665c;
        background: #f3f8f4;
        font-size: .76rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: .06em;
        padding: 12px 15px;
        border-bottom: 1px solid var(--line);
    }
    .guide-table td {
        text-align: left;
        vertical-align: top;
        color: #53665c;
        line-height: 1.5;
        padding: 12px 15px;
        border-bottom: 1px solid #edf2ee;
        white-space: normal;
        overflow-wrap: anywhere;
    }
    .guide-table tr:last-child td { border-bottom: 0; }
    .guide-table td:first-child {
        width: 25%;
        min-width: 155px;
        color: var(--forest);
        font-weight: 700;
    }
    .guide-direction {
        display: inline-block;
        margin-top: 6px;
        padding: 2px 8px;
        color: #24634e;
        background: #edf7f0;
        border-radius: 999px;
        font-size: .74rem;
        font-weight: 700;
    }
    @media (max-width: 800px) {
        .block-container { padding: 1rem 1rem 2rem; }
        .hero { padding: 27px 24px; border-radius: 19px; }
        .hero:after { right: 0; top: -36px; font-size: 190px; }
        .source-line { border-radius: 12px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=28800, show_spinner=False)
def load_fundamentals(data_source_version="yahoo-v3"):
    return fetch_universe()

@st.cache_data(ttl=1200, show_spinner=False)
def load_prices(tickers, period):
    return get_prices(list(tickers), period)


if st.session_state.get("universe_version") != "yahoo-v3":
    st.session_state.pop("universe", None)
    st.session_state["universe_version"] = "yahoo-v3"


with st.sidebar:
    st.title("Compound")
    st.caption("Yahoo Finance fundamentals and prices")
    st.markdown("### Build your screen")
    if st.button("Refresh S&P 500 data", type="primary", use_container_width=True):
        load_fundamentals.clear()
        try:
            st.session_state.universe = fetch_universe()
        except Exception as exc:
            st.error(str(exc))

if "universe" not in st.session_state:
    with st.spinner("Loading Yahoo Finance annual statements…"):
        try:
            st.session_state.universe = load_fundamentals()
        except Exception as exc:
            st.error("Could not load the universe: " + str(exc))
if "universe" not in st.session_state:
    st.stop()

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

signal_votes = pd.DataFrame(index=ranked.index)
for label in selected_metrics:
    metric_key = METRICS[label][0]
    signal_votes[label] = ranked[metric_key].map(lambda value: metric_signal(metric_key, value))
ranked["signal_metrics_present"] = signal_votes.ne("Missing").sum(axis=1) if len(selected_metrics) else 0
ranked["signal_buy_votes"] = signal_votes.eq("Buy").sum(axis=1) if len(selected_metrics) else 0
ranked["signal_sell_votes"] = signal_votes.eq("Sell").sum(axis=1) if len(selected_metrics) else 0


def overall_signal(row):
    available = int(row["signal_metrics_present"])
    if available < minimum_coverage or available == 0:
        return "Insufficient data"
    votes_needed = math.ceil(0.60 * available)
    if row["signal_buy_votes"] >= votes_needed and row["signal_buy_votes"] > row["signal_sell_votes"]:
        return "Buy"
    if row["signal_sell_votes"] >= votes_needed and row["signal_sell_votes"] > row["signal_buy_votes"]:
        return "Sell"
    return "Hold"


ranked["signal_status"] = ranked.apply(overall_signal, axis=1)
metric_keys = [value[0] for value in METRICS.values()]
rankable = ranked[ranked["rank_score"].notna()]
data_coverage = int(ranked[metric_keys].notna().any(axis=1).sum()) if len(ranked) else 0
top = rankable.iloc[0] if len(rankable) else None

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Yahoo Finance fundamentals · S&P 500</div>
      <h1>Quality, cash flow & value — in one view.</h1>
      <p>Screen the companies shaping the market, then compare their long-term performance.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='source-line'>Annual financials and historical prices from Yahoo Finance · "
    + str(data_coverage)
    + " companies in the current screen have at least one usable fundamental metric.</div>",
    unsafe_allow_html=True,
)

kpis = st.columns(4)
kpis[0].metric("Companies in screen", f"{len(ranked):,}")
kpis[1].metric("Companies with fundamentals", f"{data_coverage:,}", help="At least one of the eleven metrics has a reported value.")
kpis[2].metric("Highest rated", str(top["ticker"]) if top is not None else "—")
kpis[3].metric("Median F-score", f"{ranked['f_score'].median():.0f} / 9" if ranked["f_score"].notna().any() else "—")

overview_tab, rankings_tab, signals_tab, performance_tab, explore_tab = st.tabs(
    ["Overview", "Rankings", "Buy / Sell signals", "Performance", "Explore"]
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
    display_columns = ["ticker", "company", "sector", "market_cap", "signal_status", "signal_buy_votes", "signal_sell_votes", "rank_score", "metrics_present"] + metric_keys
    table = ranked[display_columns].copy()
    table = table.rename(
        columns={
            "ticker": "Ticker",
            "company": "Company",
            "sector": "Sector",
            "market_cap": "Market cap",
            "rank_score": "Composite score",
            "signal_status": "Buy / Sell status",
            "signal_buy_votes": "Buy votes",
            "signal_sell_votes": "Sell votes",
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
            st.caption("Some companies have missing Yahoo statements or profile fields.")
            st.dataframe(
                ranked.loc[ranked["data_error"].notna(), ["ticker", "company", "data_error"]].head(20),
                use_container_width=True,
                hide_index=True,
            )
        if not ranked[metric_keys].notna().any().any():
            st.warning("Yahoo Finance returned no usable fundamentals for this result. See diagnostics.")

with signals_tab:
    st.subheader("Buy / Hold / Sell signals")
    st.markdown(
        "<div class='section-note'>A screening label based on your selected metrics and the companies passing the sidebar filters.</div>",
        unsafe_allow_html=True,
    )
    st.info(
        "Each available selected metric votes Buy, Hold, or Sell using the cutoffs below. "
        "An overall Buy or Sell requires at least 60% of available selected metrics to vote that way. "
        "A company must also meet your minimum selected-data setting; otherwise it is marked Insufficient data. "
        "Sector comparison changes composite ranking only; these absolute cutoffs stay the same."
    )
    status_counts = ranked["signal_status"].value_counts()
    signal_cards = st.columns(4)
    for column, label in zip(signal_cards, ["Buy", "Hold", "Sell", "Insufficient data"]):
        column.metric(label, f"{int(status_counts.get(label, 0)):,}")

    signal_left, signal_right = st.columns([1, 1.7])
    with signal_left:
        st.markdown("#### Signal mix")
        mix = status_counts.reindex(["Buy", "Hold", "Sell", "Insufficient data"], fill_value=0)
        mix_frame = mix.rename_axis("Signal").reset_index(name="Companies")
        mix_figure = px.bar(
            mix_frame,
            x="Signal",
            y="Companies",
            color="Signal",
            color_discrete_map={"Buy": "#16846b", "Hold": "#d4a72c", "Sell": "#c65353", "Insufficient data": "#9aa7a0"},
        )
        mix_figure.update_layout(template="plotly_white", height=330, showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(mix_figure, use_container_width=True)
    with signal_right:
        st.markdown("#### Companies in the current screen")
        signal_table = ranked[["ticker", "company", "sector", "market_cap", "signal_status", "signal_buy_votes", "signal_sell_votes", "signal_metrics_present", "rank_score"]].copy()
        signal_table = signal_table.rename(columns={
            "ticker": "Ticker", "company": "Company", "sector": "Sector", "market_cap": "Market cap",
            "signal_status": "Status", "signal_buy_votes": "Buy votes", "signal_sell_votes": "Sell votes",
            "signal_metrics_present": "Metrics available", "rank_score": "Composite score",
        })
        signal_table["Market cap"] = ranked["market_cap"].map(lambda value: "—" if pd.isna(value) else "$" + format(value / 1e9, ",.0f") + "B").values
        signal_table["Composite score"] = ranked["rank_score"].map(lambda value: "—" if pd.isna(value) else f"{value:.3f}").values
        signal_table["_score_sort"] = ranked["rank_score"].values
        status_order = {"Buy": 0, "Hold": 1, "Sell": 2, "Insufficient data": 3}
        signal_table["_order"] = signal_table["Status"].map(status_order)
        signal_table = signal_table.sort_values(["_order", "Buy votes", "_score_sort"], ascending=[True, False, False], na_position="last").drop(columns=["_order", "_score_sort"])
        st.dataframe(signal_table, use_container_width=True, hide_index=True, height=380)

    st.markdown("#### Metric cutoffs")
    st.markdown(
        "<div class='section-note'>These are simple fixed screening heuristics for this project, not universal investment standards. "
        "They can produce different results across industries; use the sector filter and review underlying values before drawing conclusions.</div>",
        unsafe_allow_html=True,
    )
    cutoff_table = pd.DataFrame(SIGNAL_CUTOFFS, columns=["Metric", "Buy", "Sell", "Hold"])
    st.dataframe(cutoff_table, use_container_width=True, hide_index=True)
    st.caption("A dash means Yahoo Finance did not provide enough information for that metric. Missing metrics do not cast a vote. Screening labels are not personalized investment advice.")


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
    st.markdown(
        "<div class='guide-lede'>A quick reference to what each score measures, how it is calculated, and which direction the ranking favors. "
        "Figures use Yahoo Finance annual statement data and may be unavailable when an input is missing.</div>",
        unsafe_allow_html=True,
    )
    guide_rows = [
        ("Operating profitability", "Operating income ÷ equity", "Higher"),
        ("Earnings vs cash flow", "(Net income − operating cash flow) ÷ assets", "Lower"),
        ("Profit on beginning assets", "Annual net income ÷ prior-year assets", "Higher"),
        ("Cash generation", "Operating cash flow ÷ assets", "Higher"),
        ("Gross margin", "Gross profit ÷ revenue; otherwise (revenue − cost of revenue) ÷ revenue", "Higher"),
        ("Liabilities / assets", "Total liabilities ÷ total assets", "Lower"),
        ("Asset growth", "(Current total assets ÷ prior-year total assets) − 1", "Lower"),
        ("F-score", "Piotroski nine-signal score: profitability, cash flow, leverage, liquidity, share issuance, gross margin, and asset turnover", "Higher"),
        ("SNOA", "(Assets − cash − operating liabilities) ÷ assets", "Lower"),
        ("Altman Z-score", "1.2 × working capital/assets + 1.4 × retained earnings/assets + 3.3 × operating income/assets + 0.6 × market cap/total liabilities + revenue/assets", "Higher"),
        ("Book / market", "Shareholder equity ÷ market capitalization", "Higher"),
    ]
    st.markdown("<div class='guide-heading'>Metric definitions</div>", unsafe_allow_html=True)
    guide_rows_html = "".join(
        "<tr><td>" + html.escape(metric) + "</td><td>" + html.escape(calculation)
        + "<br><span class='guide-direction'>Preferred: " + html.escape(direction) + "</span></td></tr>"
        for metric, calculation, direction in guide_rows
    )
    st.markdown(
        "<div class='guide-table-wrap'><table class='guide-table'><thead><tr>"
        "<th>Metric</th><th>Calculation and ranking direction</th></tr></thead><tbody>"
        + guide_rows_html
        + "</tbody></table></div>",
        unsafe_allow_html=True,
    )
    guide_left, guide_right = st.columns(2)
    with guide_left:
        st.markdown(
            "<div class='guide-note'><strong>Composite rating.</strong> The app averages the favorable-direction percentile ranks of the selected metrics. "
            "With sector comparison enabled, metrics are standardized relative to each company’s sector before ranking.<br><br>"
            "<strong>F-score.</strong> All nine inputs must be available for a comparable Piotroski score; otherwise it is shown as missing.</div>",
            unsafe_allow_html=True,
        )
    with guide_right:
        st.markdown(
            "<div class='guide-note'><strong>Coverage.</strong> A dash means Yahoo Finance did not provide enough annual statement inputs to calculate that value. "
            "The original Altman Z model is less meaningful for financial companies.<br><br>"
            "<strong>Prices.</strong> Historical performance charts use Yahoo Finance adjusted prices. This app is a research tool.</div>",
            unsafe_allow_html=True,
        )

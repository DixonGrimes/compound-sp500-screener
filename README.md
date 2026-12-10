# Compound S&P 500 Screener

A Streamlit dashboard for screening S&P 500 companies by profitability, cash flow, balance-sheet strength, growth, and valuation.

## Data sources

- Yahoo Finance, accessed with yfinance, for annual income statements, balance sheets, cash flow statements, market capitalization, and historical prices.
- Wikipedia for the current S&P 500 constituent list and sector classifications.

The app calculates its financial metrics from Yahoo Finance statement fields. A metric is left blank when the required inputs are unavailable. The Piotroski F-score uses nine binary signals and is shown only when all nine signals can be calculated. Altman Z is less meaningful for financial companies. Ratios that combine annual statements with market capitalization use Yahoo's current market-cap data. Historical prices may be delayed or unavailable.

## Run locally

Install dependencies and start Streamlit:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

Connect this GitHub repository and select `app.py` as the entry point. The app caches fundamentals for eight hours and price comparisons for twenty minutes.

Research tool only; it is not investment advice.

# Compound S&P 500 Screener

A Streamlit dashboard for screening S&P 500 companies by profitability, cash flow, balance-sheet strength, growth, and valuation.

## Data sources

- Yahoo Finance, accessed with yfinance, for annual income statements, balance sheets, cash flow statements, market capitalization, and historical prices.
- S&P 500 constituents and GICS sectors come from the [S&P 500 companies dataset](https://github.com/datasets/s-and-p-500-companies), with a bundled snapshot as a fallback. The dataset is derived from [Wikipedia’s company list](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies) and is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The bundled CSV contains the symbol, company and sector columns and uses the same license.

The app calculates its financial metrics from Yahoo Finance statement fields. A metric is left blank when the required inputs are unavailable. The Piotroski F-score uses nine binary signals and is shown only when all nine signals can be calculated. Altman Z is less meaningful for financial companies. The app estimates market cap from the latest unadjusted Yahoo closing price and latest annual share count when available. Otherwise, it tries Yahoo profile data. Estimates may differ from current market capitalization, especially after share changes. Book-to-market and Altman Z-score use the available market cap. Historical prices may be delayed or unavailable.

## Run locally

Install dependencies and start Streamlit:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

Connect this GitHub repository and select `app.py` as the entry point. The app loads fundamentals in the background and updates the screen as companies become available. Yahoo requests are paced, with pauses and retries when data is repeatedly unavailable. Retry missing data resumes with companies that still lack usable inputs, retaining previously loaded values when possible. Refresh S&P 500 data requests a full refresh. The shared data cache lasts up to eight hours. Price comparisons are cached for twenty minutes.

Research tool only; it is not investment advice.

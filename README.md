# Compound S&P 500 Screener

A Streamlit dashboard for ranking S&P 500 companies on profitability, cash flow, balance-sheet strength, growth, and valuation.

## Data sources

- SEC EDGAR XBRL Frames API for annual fundamentals and SEC share counts.
- Yahoo Finance for historical price charts and current closing prices used in estimated market capitalization.
- Wikipedia for the current S&P 500 constituent list and sector classifications.

SEC statements are mapped from standard XBRL tags, so company-specific extensions can leave individual fields blank. Streamlit Cloud must send a declared SEC User-Agent; set SEC_CONTACT_EMAIL in the app's Secrets before loading the data. Financial facts align to annual calendar frames; market capitalization is an estimate using reported shares and the latest available close. F-score is a Piotroski-style score based on available signals. Historical prices may be delayed or unavailable.

## Run locally

Install dependencies and start Streamlit:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

Connect this GitHub repository and select `app.py` as the entry point. The app caches fundamentals for eight hours and price comparisons for twenty minutes.

Research tool only; it is not investment advice.

# Compound S&P 500 Screener

A Streamlit dashboard for screening S&P 500 companies by profitability, cash flow, balance-sheet strength, growth, and valuation.

## How the data loads

The dashboard reads `data/fundamentals_snapshot.csv` immediately. Opening the app does not download hundreds of annual statements. The snapshot contains calculated screening metrics, estimated market caps, and the last successful update time for each company. Missing values remain blank.

The **Refresh Yahoo fundamentals** GitHub Actions workflow runs daily at 04:23 UTC and can also be started from the repository's Actions tab. It refreshes companies older than seven days and prioritizes missing or incomplete rows. Yahoo requests are paced. If Yahoo becomes unavailable, the workflow keeps the previous usable data. The workflow uploads a snapshot artifact and exports the calculated rows in its job log.

The device's **Sync screener snapshot** scheduled Codex automation runs daily at 5 a.m. local time. It validates the latest successful workflow output and updates the snapshot through the connected GitHub integration. This sync requires the device and Codex automation to be available. If it is missed, the next sync can pick up the latest successful run. Check the dashboard's coverage count and the workflow log for partial results.

The app reads the saved snapshot from the repository. **Reload saved data** clears the app's short local cache. Price comparison charts fetch Yahoo price history on demand when you select **Load price comparison**. Price results are cached for twenty minutes.

## Data sources and calculations

- Yahoo Finance, accessed with yfinance, supplies annual statements and price history. The refresh job saves calculated metrics and estimated market caps, not raw statements or price histories. Market cap is estimated from the latest unadjusted closing price and annual share count when available, and may differ from current market capitalization. The job can fall back to Yahoo profile data.
- S&P 500 constituents and GICS sectors come from the [S&P 500 companies dataset](https://github.com/datasets/s-and-p-500-companies), derived from [Wikipedia's company list](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies). The bundled constituent CSV uses [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- Metrics are calculated from Yahoo statement fields. The Piotroski F-score requires all nine signals. Altman Z is less meaningful for financial companies.

Yahoo data can be delayed or unavailable. Review [Yahoo's data-use terms](https://help.yahoo.com/kb/SLN2310.html) before publishing or redistributing data. This project is intended for classroom research.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To refresh the local snapshot manually, run `python scripts/refresh_fundamentals.py`. The command may take a while because Yahoo limits requests.

## Deploy on Streamlit Community Cloud

Select this repository, the `main` branch, and `app.py` as the entry point. The scheduled Codex sync updates the saved snapshot in the repository after the GitHub workflow finishes. Streamlit redeploys when the repository changes.

Research tool only. This is not investment advice.

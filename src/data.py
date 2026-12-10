import numpy as np
import pandas as pd
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed

METRICS = {
    "Operating profitability": ("op_profit", True),
    "Earnings vs cash flow": ("accruals", False),
    "Profit on beginning assets": ("roa", True),
    "Cash generation": ("cashgen", True),
    "Gross margin": ("gross_margin", True),
    "Liabilities / assets": ("lev", False),
    "Asset growth": ("asset_growth", False),
    "F-score": ("f_score", True),
    "SNOA": ("snoa", False),
    "Altman Z-score": ("z_score", True),
    "Book / market": ("btm", True),
}


def val(frame, names, period):
    if frame is None or frame.empty or period not in frame.columns:
        return np.nan
    rows = {str(label).lower(): label for label in frame.index}
    for name in names:
        label = rows.get(name.lower())
        if label is not None:
            try:
                return float(frame.loc[label, period])
            except (TypeError, ValueError):
                pass
    return np.nan


def calc(info, inc, bal, cash):
    if bal is None or bal.empty:
        return {}
    dates = sorted(bal.columns, reverse=True)
    current = dates[0]
    previous = dates[1] if len(dates) > 1 else None
    b = lambda names, period=current: val(bal, names, period) if period is not None else np.nan
    i = lambda names, period=current: val(inc, names, period) if period is not None else np.nan
    c = lambda names, period=current: val(cash, names, period) if period is not None else np.nan

    revenue = i(["Total Revenue", "Operating Revenue", "Revenue"])
    cost = i(["Cost Of Revenue", "Reconciled Cost Of Revenue", "Cost Of Goods Sold", "Cost Of Goods And Services Sold"])
    gross_profit = i(["Gross Profit"])
    operating = i(["Operating Income", "EBIT"])
    income = i(["Net Income", "Net Income Common Stockholders"])
    cfo = c(["Operating Cash Flow"])
    assets = b(["Total Assets", "Total Assets Net Minority Interest"])
    old_assets = b(["Total Assets", "Total Assets Net Minority Interest"], previous)
    liabilities = b(["Total Liabilities Net Minority Interest", "Total Liabilities"])
    old_liabilities = b(["Total Liabilities Net Minority Interest", "Total Liabilities"], previous)
    equity = b(["Stockholders Equity", "Common Stock Equity"])
    current_assets = b(["Current Assets", "Total Current Assets"])
    current_liabilities = b(["Current Liabilities", "Total Current Liabilities"])
    cash_balance = b(["Cash And Cash Equivalents", "Cash And Cash Equivalents And Short Term Investments"])
    debt = b(["Total Debt"])
    retained = b(["Retained Earnings", "Retained Earnings (Accumulated Deficit)", "Accumulated Retained Earnings"])
    market_cap = info.get("marketCap", np.nan)

    def div(x, y):
        return x / y if np.isfinite(x) and np.isfinite(y) and y != 0 else np.nan

    if not np.isfinite(revenue) and np.isfinite(gross_profit) and np.isfinite(cost):
        revenue = gross_profit + cost
    if np.isfinite(revenue) and revenue != 0:
        gross_margin = div(gross_profit, revenue) if np.isfinite(gross_profit) else div(revenue - cost, revenue) if np.isfinite(cost) else np.nan
    else:
        gross_margin = np.nan
    roa = div(income, old_assets)
    leverage = div(liabilities, assets)
    accruals = div(income - cfo, assets) if np.isfinite(income) and np.isfinite(cfo) else np.nan
    cashgen = div(cfo, assets)
    asset_growth = div(assets, old_assets) - 1 if np.isfinite(old_assets) else np.nan
    snoa = div(assets - cash_balance - (liabilities - debt), assets) if all(
        np.isfinite(x) for x in [assets, cash_balance, liabilities, debt]
    ) else np.nan

    working_capital = current_assets - current_liabilities if np.isfinite(current_assets) and np.isfinite(current_liabilities) else b(["Working Capital"])
    z_score = np.nan
    if all(np.isfinite(x) for x in [working_capital, retained, operating, revenue, assets, market_cap, liabilities]) and assets and liabilities:
        z_score = 1.2 * working_capital / assets + 1.4 * retained / assets + 3.3 * operating / assets + 0.6 * market_cap / liabilities + revenue / assets

    signals = [
        roa > 0 if np.isfinite(roa) else None,
        cfo > 0 if np.isfinite(cfo) else None,
        div(cfo, assets) > roa if np.isfinite(roa) else None,
        leverage < div(old_liabilities, old_assets) if np.isfinite(old_liabilities) and np.isfinite(old_assets) else None,
        div(current_assets, current_liabilities) > 1 if np.isfinite(current_assets) and np.isfinite(current_liabilities) else None,
        equity > 0 if np.isfinite(equity) else None,
        gross_margin > 0 if np.isfinite(gross_margin) else None,
        div(revenue, assets) > 0 if np.isfinite(revenue) and np.isfinite(assets) else None,
    ]
    f_score = sum(bool(signal) for signal in signals if signal is not None) if any(signal is not None for signal in signals) else np.nan

    return {
        "op_profit": div(operating, equity),
        "accruals": accruals,
        "roa": roa,
        "cashgen": cashgen,
        "gross_margin": gross_margin,
        "lev": leverage,
        "asset_growth": asset_growth,
        "f_score": f_score,
        "snoa": snoa,
        "z_score": z_score,
        "btm": div(equity, market_cap),
        "market_cap": market_cap,
    }


def _safe_statement(ticker, attribute, errors):
    try:
        return getattr(ticker, attribute)
    except Exception as exc:
        errors.append(f"{attribute}: {str(exc)[:120]}")
        return None


def _one(member):
    ticker = yf.Ticker(member["ticker"])
    errors = []
    try:
        info = ticker.get_info() or {}
    except Exception as exc:
        info = {}
        errors.append(f"profile: {str(exc)[:120]}")
    try:
        market_cap = float(info.get("marketCap", np.nan))
    except (TypeError, ValueError):
        market_cap = np.nan
    if not np.isfinite(market_cap):
        try:
            market_cap = float(ticker.fast_info.get("market_cap", np.nan))
        except Exception as exc:
            errors.append(f"market cap: {str(exc)[:120]}")
    info["marketCap"] = market_cap

    income = _safe_statement(ticker, "income_stmt", errors)
    balance = _safe_statement(ticker, "balance_sheet", errors)
    cash = _safe_statement(ticker, "cashflow", errors)
    result = calc(info, income, balance, cash)
    row = {**member, **result}
    row["company"] = info.get("shortName") or member["company"]
    row["sector"] = info.get("sector") or member["sector"]
    if not any(pd.notna(row.get(key, np.nan)) for key, _ in METRICS.values()):
        row["data_error"] = "Yahoo Finance returned no annual statements."
        if errors:
            row["data_error"] += " " + " | ".join(errors[:2])
    elif errors:
        row["data_error"] = " | ".join(errors[:2])
    return row


def fetch_universe():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        tables = pd.read_html(
            url,
            storage_options={"User-Agent": "CompoundScreener/1.0 (https://github.com/DixonGrimes/compound-sp500-screener)"},
        )
    except Exception as exc:
        raise RuntimeError("Could not load the S&P 500 list: " + str(exc)) from exc

    table = tables[0].rename(columns={"Symbol": "ticker", "Security": "company", "GICS Sector": "sector"})
    table["ticker"] = table["ticker"].astype(str).str.replace(".", "-", regex=False)
    members = table[["ticker", "company", "sector"]].to_dict("records")
    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_one, member) for member in members]
        for future in as_completed(futures):
            try:
                rows.append(future.result())
            except Exception as exc:
                rows.append({"ticker": "Unknown", "company": "Yahoo Finance request failed", "sector": "Unknown", "data_error": str(exc)[:160]})
    return pd.DataFrame(rows).sort_values("ticker").reset_index(drop=True)


def get_prices(tickers, period):
    tickers = list(dict.fromkeys(tickers))
    spans = {
        "1D": ("1d", "5m"), "1W": ("5d", "1d"), "1M": ("1mo", "1d"),
        "YTD": ("ytd", "1d"), "1Y": ("1y", "1d"), "2Y": ("2y", "1d"),
        "5Y": ("5y", "1d"), "10Y": ("10y", "1d"),
    }
    span, interval = spans[period]
    try:
        raw = yf.download(tickers, period=span, interval=interval, auto_adjust=True, progress=False, group_by="ticker", threads=True)
    except Exception:
        return pd.DataFrame()
    output = {}
    for symbol in tickers:
        try:
            series = raw[symbol]["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw["Close"]
            if isinstance(series, pd.DataFrame):
                series = series.iloc[:, 0]
            series = series.dropna()
            if len(series):
                output[symbol] = series / series.iloc[0] * 100
        except Exception:
            continue
    return pd.DataFrame(output)

from datetime import date
import os
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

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
SEC_HEADERS = {"Accept-Encoding": "gzip, deflate"}


def val(frame, names, period):
    if frame is None or frame.empty or period not in frame.columns:
        return np.nan
    index = {str(name).lower(): name for name in frame.index}
    for name in names:
        if name.lower() in index:
            try:
                return float(frame.loc[index[name.lower()], period])
            except (TypeError, ValueError):
                pass
    return np.nan


def calc(info, inc, bal, cash):
    """Calculate the screener's ratios from three aligned annual periods."""
    if bal is None or bal.empty:
        return {}
    periods = sorted(bal.columns, reverse=True)
    if not periods:
        return {}
    current = periods[0]
    previous = periods[1] if len(periods) > 1 else None
    older = periods[2] if len(periods) > 2 else None

    b = lambda names, period=current: val(bal, names, period) if period is not None else np.nan
    i = lambda names, period=current: val(inc, names, period) if period is not None else np.nan
    c = lambda names, period=current: val(cash, names, period) if period is not None else np.nan
    revenue = i(["Total Revenue"])
    revenue_previous = i(["Total Revenue"], previous)
    cost = i(["Cost Of Revenue"])
    cost_previous = i(["Cost Of Revenue"], previous)
    operating_income = i(["Operating Income"])
    net_income = i(["Net Income"])
    net_income_previous = i(["Net Income"], previous)
    cfo = c(["Operating Cash Flow"])
    cfo_previous = c(["Operating Cash Flow"], previous)

    assets = b(["Total Assets"])
    assets_previous = b(["Total Assets"], previous)
    assets_older = b(["Total Assets"], older)
    liabilities = b(["Total Liabilities"])
    liabilities_previous = b(["Total Liabilities"], previous)
    equity = b(["Stockholders Equity"])
    current_assets = b(["Current Assets"])
    current_liabilities = b(["Current Liabilities"])
    current_assets_previous = b(["Current Assets"], previous)
    current_liabilities_previous = b(["Current Liabilities"], previous)
    cash_balance = b(["Cash And Cash Equivalents"])
    debt = b(["Total Debt"])
    retained_earnings = b(["Retained Earnings"])
    shares = b(["Shares Outstanding"])
    shares_previous = b(["Shares Outstanding"], previous)
    market_cap = info.get("marketCap", np.nan)

    def div(numerator, denominator):
        if np.isfinite(numerator) and np.isfinite(denominator) and denominator != 0:
            return numerator / denominator
        return np.nan

    roa = div(net_income, assets_previous)
    roa_previous = div(net_income_previous, assets_older)
    gross_margin = div(revenue - cost, revenue) if np.isfinite(revenue) and np.isfinite(cost) else np.nan
    gross_margin_previous = div(revenue_previous - cost_previous, revenue_previous) if np.isfinite(revenue_previous) and np.isfinite(cost_previous) else np.nan
    leverage = div(liabilities, assets)
    leverage_previous = div(liabilities_previous, assets_previous)
    accruals = div(net_income - cfo, assets) if np.isfinite(net_income) and np.isfinite(cfo) else np.nan
    cash_generation = div(cfo, assets)
    snoa = div(assets - cash_balance - (liabilities - debt), assets) if all(
        np.isfinite(value) for value in [assets, cash_balance, liabilities, debt]
    ) else np.nan
    asset_growth = div(assets, assets_previous) - 1 if np.isfinite(assets_previous) else np.nan
    working_capital = current_assets - current_liabilities if np.isfinite(current_assets) and np.isfinite(current_liabilities) else np.nan
    z_score = np.nan
    if all(np.isfinite(value) for value in [working_capital, retained_earnings, operating_income, revenue, assets, market_cap, liabilities]) and assets and liabilities:
        z_score = 1.2 * working_capital / assets + 1.4 * retained_earnings / assets + 3.3 * operating_income / assets + 0.6 * market_cap / liabilities + revenue / assets

    current_ratio = div(current_assets, current_liabilities)
    previous_ratio = div(current_assets_previous, current_liabilities_previous)
    turnover = div(revenue, assets)
    turnover_previous = div(revenue_previous, assets_previous)
    f_signals = [
        roa > 0 if np.isfinite(roa) else None,
        cfo > 0 if np.isfinite(cfo) else None,
        roa > roa_previous if np.isfinite(roa) and np.isfinite(roa_previous) else None,
        cfo > net_income if np.isfinite(cfo) and np.isfinite(net_income) else None,
        leverage < leverage_previous if np.isfinite(leverage) and np.isfinite(leverage_previous) else None,
        current_ratio > previous_ratio if np.isfinite(current_ratio) and np.isfinite(previous_ratio) else None,
        shares <= shares_previous if np.isfinite(shares) and np.isfinite(shares_previous) else None,
        gross_margin > gross_margin_previous if np.isfinite(gross_margin) and np.isfinite(gross_margin_previous) else None,
        turnover > turnover_previous if np.isfinite(turnover) and np.isfinite(turnover_previous) else None,
    ]
    known_signals = [signal for signal in f_signals if signal is not None]
    f_score = sum(known_signals) if known_signals else np.nan

    return {
        "op_profit": div(operating_income, equity),
        "accruals": accruals,
        "roa": roa,
        "cashgen": cash_generation,
        "gross_margin": gross_margin,
        "lev": leverage,
        "asset_growth": asset_growth,
        "f_score": f_score,
        "f_score_signals": len(known_signals),
        "snoa": snoa,
        "z_score": z_score,
        "btm": div(equity, market_cap),
        "market_cap": market_cap,
    }


def _frame(taxonomy, tag, unit, period, headers):
    url = f"https://data.sec.gov/api/xbrl/frames/{taxonomy}/{tag}/{unit}/{period}.json"
    response = requests.get(url, headers=headers, timeout=30)
    if response.status_code == 404:
        return []
    response.raise_for_status()
    payload = response.json()

    # The SEC Frames API returns facts in a top-level "data" list.
    facts = payload.get("data", []) if isinstance(payload, dict) else payload
    if isinstance(facts, list):
        return facts
    if isinstance(facts, dict):
        for key in ("data", "facts"):
            if isinstance(facts.get(key), list):
                return facts[key]
        units = facts.get("units", {})
        if isinstance(units, dict):
            for unit_facts in units.values():
                if isinstance(unit_facts, list):
                    return unit_facts
    return []


def _gather(specs, periods, headers):
    result = {name: {} for name, _, _, _ in specs}
    failures = []
    request_count = 0
    for name, taxonomy, tags, unit in specs:
        for period in periods:
            for tag in tags:
                time.sleep(0.13)  # Keep automated requests below the SEC's 10-per-second limit.
                request_count += 1
                try:
                    facts = _frame(taxonomy, tag, unit, period, headers)
                except Exception as exc:
                    failures.append(f"{taxonomy}/{tag}/{period}: {str(exc)[:140]}")
                    continue
                for fact in facts:
                    try:
                        cik = int(fact["cik"])
                        end = pd.Timestamp(fact["end"])
                        value = float(fact["val"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    result[name].setdefault(cik, []).append(
                        {
                            "cik": cik,
                            "end": end,
                            "filed": str(fact.get("filed", "")),
                            "frame": period,
                            "value": value,
                            "tag": tag,
                        }
                    )
    return result, failures, request_count


def _fact_for_period(rows, period, preferred_tags=()):
    matches = [row for row in (rows or []) if row["frame"] == period]
    for tag in preferred_tags:
        tagged = [row for row in matches if row["tag"] == tag]
        if tagged:
            return max(tagged, key=lambda row: (row["filed"], row["end"]))
    return max(matches, key=lambda row: (row["filed"], row["end"])) if matches else None


def _value(facts, cik, period, tags=()):
    fact = _fact_for_period(facts.get(cik, []), period, tags)
    return fact["value"] if fact else np.nan


def _sum_present(values):
    present = [value for value in values if np.isfinite(value)]
    return sum(present) if present else np.nan


def _latest_prices(tickers):
    prices = {}
    for start in range(0, len(tickers), 50):
        batch = tickers[start : start + 50]
        try:
            raw = yf.download(
                batch,
                period="5d",
                interval="1d",
                auto_adjust=False,
                progress=False,
                group_by="ticker",
                threads=True,
            )
        except Exception:
            continue
        if raw is None or raw.empty:
            continue
        for ticker in batch:
            try:
                series = raw[ticker]["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw["Close"]
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                series = series.dropna()
                if len(series):
                    prices[ticker] = float(series.iloc[-1])
            except Exception:
                continue
    return prices


def fetch_universe(sec_contact_email=None):
    contact_email = str(sec_contact_email or os.getenv("SEC_CONTACT_EMAIL", "")).strip()
    if not contact_email:
        raise RuntimeError(
            "SEC EDGAR is returning HTTP 403 for this Streamlit Cloud server. "
            "Add SEC_CONTACT_EMAIL under Manage app → Settings → Secrets; it is sent only to data.sec.gov "
            "in the declared SEC User-Agent. If 403 continues, the hosting server IP may need SEC support."
        )
    headers = {
        **SEC_HEADERS,
        "User-Agent": f"Compound S&P 500 Screener contact: {contact_email} (https://github.com/DixonGrimes/compound-sp500-screener)",
    }
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        tables = pd.read_html(
            url,
            storage_options={
                "User-Agent": "CompoundScreener/2.0 (https://github.com/DixonGrimes/compound-sp500-screener)"
            },
        )
    except Exception as exc:
        raise RuntimeError("Could not retrieve S&P 500 constituents from Wikipedia: " + str(exc)) from exc

    members = tables[0].rename(
        columns={"Symbol": "ticker", "Security": "company", "GICS Sector": "sector", "CIK": "cik"}
    )
    if "cik" not in members:
        raise RuntimeError("The S&P 500 list did not include the SEC CIK identifiers needed to load filings.")
    members["ticker"] = members["ticker"].astype(str).str.replace(".", "-", regex=False)
    members["cik"] = pd.to_numeric(members["cik"], errors="coerce")
    members = members.dropna(subset=["cik"]).copy()
    members["cik"] = members["cik"].astype(int)

    year = date.today().year
    annual_periods = [f"CY{year - offset}" for offset in (1, 2, 3)]
    instant_periods = [f"CY{year - offset}Q4I" for offset in (1, 2, 3)]
    completed_quarter = (date.today().month - 1) // 3
    latest_share_period = (
        f"CY{year}Q{completed_quarter}I" if completed_quarter else f"CY{year - 1}Q4I"
    )
    share_periods = list(dict.fromkeys([latest_share_period, *instant_periods]))

    annual_specs = [
        ("revenue", "us-gaap", ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"], "USD"),
        ("cost", "us-gaap", ["CostOfRevenue", "CostOfGoodsAndServicesSold"], "USD"),
        ("op", "us-gaap", ["OperatingIncomeLoss"], "USD"),
        ("net", "us-gaap", ["NetIncomeLoss", "ProfitLoss"], "USD"),
        ("cfo", "us-gaap", ["NetCashProvidedByUsedInOperatingActivities"], "USD"),
    ]
    balance_specs = [
        ("assets", "us-gaap", ["Assets"], "USD"),
        ("liabilities", "us-gaap", ["Liabilities"], "USD"),
        ("current_assets", "us-gaap", ["AssetsCurrent"], "USD"),
        ("current_liabilities", "us-gaap", ["LiabilitiesCurrent"], "USD"),
        ("equity", "us-gaap", ["StockholdersEquity"], "USD"),
        ("cash", "us-gaap", ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"], "USD"),
        ("debt_current", "us-gaap", ["LongTermDebtCurrent", "LongTermDebtAndFinanceLeaseObligationsCurrent"], "USD"),
        ("debt_noncurrent", "us-gaap", ["LongTermDebtNoncurrent", "LongTermDebtAndFinanceLeaseObligationsNoncurrent"], "USD"),
        ("retained", "us-gaap", ["RetainedEarningsAccumulatedDeficit"], "USD"),
    ]
    share_specs = [("shares", "dei", ["EntityCommonStockSharesOutstanding"], "shares")]

    annual, annual_errors, annual_requests = _gather(annual_specs, annual_periods, headers)
    balances, balance_errors, balance_requests = _gather(balance_specs, instant_periods, headers)
    shares, share_errors, share_requests = _gather(share_specs, share_periods, headers)
    failures = annual_errors + balance_errors + share_errors
    request_count = annual_requests + balance_requests + share_requests
    if request_count and len(failures) / request_count >= 0.35:
        sample = failures[0] if failures else "unknown SEC response error"
        raise RuntimeError(
            f"SEC EDGAR could not answer {len(failures)} of {request_count} XBRL requests. "
            f"First error: {sample}"
        )

    prices = _latest_prices(members["ticker"].tolist())
    rows = []
    for member in members.to_dict("records"):
        cik = member["cik"]
        # Use December-quarter snapshots so annual ratios line up with annual income and cash flow.
        columns = [pd.Timestamp(year - offset, 12, 31) for offset in (1, 2, 3)]
        balance_rows = {
            "Total Assets": [_value(balances["assets"], cik, period, ["Assets"]) for period in instant_periods],
            "Total Liabilities": [_value(balances["liabilities"], cik, period, ["Liabilities"]) for period in instant_periods],
            "Current Assets": [_value(balances["current_assets"], cik, period, ["AssetsCurrent"]) for period in instant_periods],
            "Current Liabilities": [_value(balances["current_liabilities"], cik, period, ["LiabilitiesCurrent"]) for period in instant_periods],
            "Stockholders Equity": [_value(balances["equity"], cik, period, ["StockholdersEquity"]) for period in instant_periods],
            "Cash And Cash Equivalents": [_value(balances["cash"], cik, period, ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"]) for period in instant_periods],
            "Total Debt": [
                _sum_present(
                    [
                        _value(balances["debt_current"], cik, period, ["LongTermDebtCurrent", "LongTermDebtAndFinanceLeaseObligationsCurrent"]),
                        _value(balances["debt_noncurrent"], cik, period, ["LongTermDebtNoncurrent", "LongTermDebtAndFinanceLeaseObligationsNoncurrent"]),
                    ]
                )
                for period in instant_periods
            ],
            "Retained Earnings": [_value(balances["retained"], cik, period, ["RetainedEarningsAccumulatedDeficit"]) for period in instant_periods],
            "Shares Outstanding": [_value(shares["shares"], cik, period, ["EntityCommonStockSharesOutstanding"]) for period in instant_periods],
        }
        balance = pd.DataFrame(balance_rows, index=columns).T
        income_rows = {
            "Total Revenue": [_value(annual["revenue"], cik, period, annual_specs[0][2]) for period in annual_periods],
            "Cost Of Revenue": [_value(annual["cost"], cik, period, annual_specs[1][2]) for period in annual_periods],
            "Operating Income": [_value(annual["op"], cik, period, annual_specs[2][2]) for period in annual_periods],
            "Net Income": [_value(annual["net"], cik, period, annual_specs[3][2]) for period in annual_periods],
        }
        income = pd.DataFrame(income_rows, index=columns).T
        cash = pd.DataFrame(
            {"Operating Cash Flow": [_value(annual["cfo"], cik, period, annual_specs[4][2]) for period in annual_periods]},
            index=columns,
        ).T

        share_rows = shares["shares"].get(cik, [])
        latest_share = _fact_for_period(share_rows, latest_share_period, ["EntityCommonStockSharesOutstanding"])
        if latest_share is None:
            for period in instant_periods:
                latest_share = _fact_for_period(share_rows, period, ["EntityCommonStockSharesOutstanding"])
                if latest_share is not None:
                    break
        price = prices.get(member["ticker"], np.nan)
        market_cap = latest_share["value"] * price if latest_share is not None and np.isfinite(price) else np.nan
        result = calc({"marketCap": market_cap}, income, balance, cash)
        row = {**member, **result, "company": member["company"], "sector": member["sector"]}
        metric_count = sum(pd.notna(row.get(key, np.nan)) for key, _ in METRICS.values())
        if metric_count == 0:
            row["data_error"] = "No matching annual SEC XBRL facts were found for this company."
        elif not np.isfinite(market_cap):
            row["data_error"] = "Fundamentals loaded; current market cap is unavailable because a price or share count is missing."
        rows.append(row)

    result = pd.DataFrame(rows).sort_values("ticker").reset_index(drop=True)
    result.attrs["sec_request_errors"] = failures[:8]
    result.attrs["sec_requests_failed"] = len(failures)
    return result


def get_prices(tickers, period):
    tickers = list(dict.fromkeys(tickers))
    spans = {
        "1D": ("1d", "5m"),
        "1W": ("5d", "1d"),
        "1M": ("1mo", "1d"),
        "YTD": ("ytd", "1d"),
        "1Y": ("1y", "1d"),
        "2Y": ("2y", "1d"),
        "5Y": ("5y", "1d"),
        "10Y": ("10y", "1d"),
    }
    span, interval = spans[period]
    try:
        raw = yf.download(
            tickers,
            period=span,
            interval=interval,
            auto_adjust=True,
            progress=False,
            group_by="ticker",
            threads=True,
        )
    except Exception:
        return pd.DataFrame()
    out = {}
    for ticker in tickers:
        try:
            series = raw[ticker]["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw["Close"]
            if isinstance(series, pd.DataFrame):
                series = series.iloc[:, 0]
            series = series.dropna()
            if len(series):
                out[ticker] = series / series.iloc[0] * 100
        except Exception:
            continue
    return pd.DataFrame(out)

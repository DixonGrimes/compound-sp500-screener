import numpy as np
import pandas as pd
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
from pathlib import Path
from threading import Lock, Thread

import requests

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
                value = float(frame.loc[label, period])
                if np.isfinite(value):
                    return value
            except (TypeError, ValueError, OverflowError):
                pass
    return np.nan


def calc(info, inc, bal, cash):
    if bal is None or bal.empty:
        return {}
    dates = sorted(bal.columns, reverse=True)
    current = dates[0]
    previous = dates[1] if len(dates) > 1 else None
    two_years_ago = dates[2] if len(dates) > 2 else None
    b = lambda names, period=current: val(bal, names, period) if period is not None else np.nan
    i = lambda names, period=current: val(inc, names, period) if period is not None else np.nan
    c = lambda names, period=current: val(cash, names, period) if period is not None else np.nan

    revenue_names = ["Total Revenue", "Operating Revenue", "Revenue"]
    cost_names = ["Cost Of Revenue", "Reconciled Cost Of Revenue", "Cost Of Goods Sold", "Cost Of Goods And Services Sold"]
    income_names = ["Net Income", "Net Income Common Stockholders"]
    asset_names = ["Total Assets", "Total Assets Net Minority Interest"]

    revenue = i(revenue_names)
    cost = i(cost_names)
    gross_profit = i(["Gross Profit"])
    previous_revenue = i(revenue_names, previous)
    previous_cost = i(cost_names, previous)
    previous_gross_profit = i(["Gross Profit"], previous)
    operating = i(["Operating Income", "EBIT"])
    income = i(income_names)
    previous_income = i(income_names, previous)
    cfo = c(["Operating Cash Flow"])
    assets = b(asset_names)
    old_assets = b(asset_names, previous)
    two_years_ago_assets = b(asset_names, two_years_ago)
    liabilities = b(["Total Liabilities Net Minority Interest", "Total Liabilities"])
    equity = b(["Stockholders Equity", "Common Stock Equity"])
    current_assets = b(["Current Assets", "Total Current Assets"])
    current_liabilities = b(["Current Liabilities", "Total Current Liabilities"])
    previous_current_assets = b(["Current Assets", "Total Current Assets"], previous)
    previous_current_liabilities = b(["Current Liabilities", "Total Current Liabilities"], previous)
    cash_balance = b(["Cash And Cash Equivalents", "Cash And Cash Equivalents And Short Term Investments"])
    debt = b(["Total Debt"])
    long_term_debt = b(["Long Term Debt", "Long Term Debt And Capital Lease Obligation"])
    previous_long_term_debt = b(["Long Term Debt", "Long Term Debt And Capital Lease Obligation"], previous)
    shares_issued = b(["Share Issued", "Ordinary Shares Number"])
    previous_shares_issued = b(["Share Issued", "Ordinary Shares Number"], previous)
    retained = b(["Retained Earnings", "Retained Earnings (Accumulated Deficit)", "Accumulated Retained Earnings"])
    market_cap = info.get("marketCap", np.nan)

    def div(x, y):
        return x / y if np.isfinite(x) and np.isfinite(y) and y != 0 else np.nan

    if not np.isfinite(revenue) and np.isfinite(gross_profit) and np.isfinite(cost):
        revenue = gross_profit + cost
    if not np.isfinite(previous_revenue) and np.isfinite(previous_gross_profit) and np.isfinite(previous_cost):
        previous_revenue = previous_gross_profit + previous_cost

    def margin_for(revenue_value, cost_value, gross_profit_value):
        if not np.isfinite(revenue_value) and np.isfinite(gross_profit_value) and np.isfinite(cost_value):
            revenue_value = gross_profit_value + cost_value
        if not np.isfinite(revenue_value) or revenue_value == 0:
            return np.nan
        if np.isfinite(gross_profit_value):
            return div(gross_profit_value, revenue_value)
        if np.isfinite(cost_value):
            return div(revenue_value - cost_value, revenue_value)
        return np.nan

    gross_margin = margin_for(revenue, cost, gross_profit)
    previous_gross_margin = margin_for(previous_revenue, previous_cost, previous_gross_profit)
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

    previous_roa = div(previous_income, two_years_ago_assets)
    current_ratio = div(current_assets, current_liabilities)
    previous_current_ratio = div(previous_current_assets, previous_current_liabilities)
    current_long_term_leverage = div(long_term_debt, assets)
    previous_long_term_leverage = div(previous_long_term_debt, old_assets)
    current_asset_turnover = div(revenue, assets)
    previous_asset_turnover = div(previous_revenue, old_assets)

    # Piotroski's nine binary signals: four profitability, three leverage/liquidity/source-of-funds,
    # and two operating-efficiency measures. Require all nine to keep scores comparable.
    signals = [
        roa > 0 if np.isfinite(roa) else None,
        cfo > 0 if np.isfinite(cfo) else None,
        roa > previous_roa if np.isfinite(roa) and np.isfinite(previous_roa) else None,
        cfo > income if np.isfinite(cfo) and np.isfinite(income) else None,
        current_long_term_leverage < previous_long_term_leverage if np.isfinite(current_long_term_leverage) and np.isfinite(previous_long_term_leverage) else None,
        current_ratio > previous_current_ratio if np.isfinite(current_ratio) and np.isfinite(previous_current_ratio) else None,
        shares_issued <= previous_shares_issued if np.isfinite(shares_issued) and np.isfinite(previous_shares_issued) else None,
        gross_margin > previous_gross_margin if np.isfinite(gross_margin) and np.isfinite(previous_gross_margin) else None,
        current_asset_turnover > previous_asset_turnover if np.isfinite(current_asset_turnover) and np.isfinite(previous_asset_turnover) else None,
    ]
    f_score = sum(signals) if all(signal is not None for signal in signals) else np.nan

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


def _latest_closes(symbols, on_batch=None):
    """Fetch unadjusted Yahoo closing prices in small batches for market-cap fallback."""
    closes = {}
    for offset in range(0, len(symbols), 50):
        if on_batch:
            on_batch(offset, len(symbols))
        batch = symbols[offset:offset + 50]
        try:
            raw = yf.download(
                batch, period="5d", interval="1d", auto_adjust=False,
                group_by="ticker", threads=3, progress=False, timeout=12,
            )
        except Exception:
            continue
        if raw is None or raw.empty:
            continue
        for symbol in batch:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if symbol in raw.columns.get_level_values(0):
                        close = raw.xs(symbol, axis=1, level=0)["Close"]
                    else:
                        close = raw.xs(symbol, axis=1, level=1)["Close"]
                else:
                    close = raw["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                close = pd.to_numeric(close, errors="coerce").dropna()
                if len(close) and np.isfinite(close.iloc[-1]) and close.iloc[-1] > 0:
                    closes[symbol] = float(close.iloc[-1])
            except (KeyError, IndexError, TypeError, ValueError):
                continue
    if on_batch:
        on_batch(len(symbols), len(symbols))
    return closes


def _one(member, latest_close=np.nan):
    ticker = yf.Ticker(member["ticker"])
    errors = []
    income = _safe_statement(ticker, "income_stmt", errors)
    balance = _safe_statement(ticker, "balance_sheet", errors)
    cash = _safe_statement(ticker, "cashflow", errors)

    market_cap = np.nan
    cap_source = None
    if balance is not None and not balance.empty and np.isfinite(latest_close):
        current = max(balance.columns)
        shares = val(balance, ["Ordinary Shares Number", "Share Issued"], current)
        if np.isfinite(shares) and shares > 0:
            market_cap = shares * latest_close
            cap_source = "Yahoo close × latest annual share count"

    info = {}
    if not np.isfinite(market_cap):
        try:
            info = ticker.get_info() or {}
            market_cap = float(info.get("marketCap", np.nan))
            if np.isfinite(market_cap) and market_cap > 0:
                cap_source = "Yahoo profile"
        except Exception as exc:
            errors.append(f"profile: {str(exc)[:120]}")
        if not np.isfinite(market_cap) or market_cap <= 0:
            try:
                market_cap = float(ticker.fast_info.get("market_cap", np.nan))
                if np.isfinite(market_cap) and market_cap > 0:
                    cap_source = "Yahoo fast info"
            except Exception as exc:
                errors.append(f"market cap: {str(exc)[:120]}")
    if not np.isfinite(market_cap) or market_cap <= 0:
        market_cap = np.nan
    info["marketCap"] = market_cap
    result = calc(info, income, balance, cash)
    row = {**member, **result, "market_cap": market_cap, "market_cap_source": cap_source}
    # Keep GICS sectors consistent across the universe.
    if not any(pd.notna(row.get(key, np.nan)) for key, _ in METRICS.values()):
        row["data_error"] = "Yahoo Finance returned no usable annual statements."
        if errors:
            row["data_error"] += " " + " | ".join(errors[:2])
    elif errors:
        row["data_error"] = " | ".join(errors[:2])
    return row


def _load_members():
    url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
    try:
        response = requests.get(url, timeout=12)
        response.raise_for_status()
        table = pd.read_csv(StringIO(response.text), keep_default_na=False)
        source = "Live constituent list"
        required = ["Symbol", "Security", "GICS Sector"]
        if not set(required).issubset(table.columns) or len(table) < 400:
            raise ValueError("Unexpected constituent list")
    except Exception:
        snapshot = Path(__file__).resolve().parent.parent / "data" / "sp500_constituents.csv"
        table = pd.read_csv(snapshot, keep_default_na=False)
        source = "Bundled constituent snapshot"
    return _normalize_members(table), source


def _normalize_members(table):
    table = table.rename(columns={"Symbol": "ticker", "Security": "company", "GICS Sector": "sector"})
    table = table[["ticker", "company", "sector"]].copy()
    table["ticker"] = table["ticker"].astype(str).str.strip().str.replace(".", "-", regex=False)
    table = table[table["ticker"].ne("")].drop_duplicates("ticker")
    if table.empty:
        raise RuntimeError("The S&P 500 constituent list is empty.")
    return table.to_dict("records")


def _snapshot_members():
    snapshot = Path(__file__).resolve().parent.parent / "data" / "sp500_constituents.csv"
    return _normalize_members(pd.read_csv(snapshot, keep_default_na=False))


def fetch_universe(on_update=None):
    members, source = _load_members()
    if on_update:
        on_update("members", (members, source))
    closes = _latest_closes(
        [member["ticker"] for member in members],
        (lambda count, total: on_update("prices", (count, total))) if on_update else None,
    )
    if on_update:
        on_update("statements", len(members))
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            pool.submit(_one, member, closes.get(member["ticker"], np.nan)): member
            for member in members
        }
        for future in as_completed(futures):
            member = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {**member, "data_error": str(exc)[:160]}
            rows.append(row)
            if on_update:
                on_update("row", row)
    frame = pd.DataFrame(rows).sort_values("ticker").reset_index(drop=True)
    frame.attrs["constituent_source"] = source
    return frame


class UniverseLoader:
    """Share a progressively loaded universe without blocking the Streamlit page."""

    def __init__(self):
        members = _snapshot_members()
        self._lock = Lock()
        self._rows = {member["ticker"]: member for member in members}
        self._status = {
            "running": False, "phase": "Starting", "completed": 0,
            "total": len(members), "source": "Bundled constituent snapshot",
            "revision": 0, "error": None,
        }
        self.refresh()

    def refresh(self):
        with self._lock:
            if self._status["running"]:
                return
            self._status.update(
                running=True, phase="Starting", completed=0, error=None,
                revision=self._status["revision"] + 1,
            )
        Thread(target=self._run, daemon=True).start()

    def _update(self, event, value):
        with self._lock:
            if event == "members":
                members, source = value
                self._rows = {member["ticker"]: member for member in members}
                self._status.update(source=source, phase="Prices", completed=0, total=len(members))
            elif event == "prices":
                completed, total = value
                self._status.update(phase="Prices", completed=completed, total=total)
            elif event == "statements":
                self._status.update(phase="Statements", completed=0, total=value)
            elif event == "row":
                self._rows[value["ticker"]] = value
                self._status["completed"] += 1
            self._status["revision"] += 1

    def _run(self):
        try:
            fetch_universe(self._update)
        except Exception as exc:
            with self._lock:
                self._status["error"] = str(exc)[:200]
        finally:
            with self._lock:
                self._status["running"] = False
                self._status["revision"] += 1

    def status(self):
        with self._lock:
            return dict(self._status)

    def snapshot(self):
        with self._lock:
            frame = pd.DataFrame(list(self._rows.values())).sort_values("ticker").reset_index(drop=True)
            status = dict(self._status)
        frame.attrs["constituent_source"] = status["source"]
        return frame, status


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

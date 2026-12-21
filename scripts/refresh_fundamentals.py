"""Refresh the saved screening metrics from Yahoo Finance.

Only calculated metrics, estimated market cap and update metadata are saved.
Raw financial statements and price histories are never written to the snapshot.
"""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import METRICS, SNAPSHOT_COLUMNS, YahooPacer, _load_members, _one

SNAPSHOT = ROOT / "data" / "fundamentals_snapshot.csv"
COLUMNS = ["ticker", "market_cap", "market_cap_source"] + [
    key for key in SNAPSHOT_COLUMNS if key != "market_cap"
] + ["updated_at", "complete"]


def read_snapshot():
    if not SNAPSHOT.exists():
        return {}
    frame = pd.read_csv(SNAPSHOT, dtype={"ticker": str})
    if "ticker" not in frame:
        raise ValueError("Saved snapshot has no ticker column.")
    return {row["ticker"]: row for row in frame.drop_duplicates("ticker", keep="last").to_dict("records")}


def metric_count(row):
    return sum(pd.notna(row.get(key)) for key, _ in METRICS.values())


def is_due(row, cutoff):
    if not row or str(row.get("complete", "0")) not in ("1", "1.0", "True"):
        return True
    stamp = pd.to_datetime(row.get("updated_at"), utc=True, errors="coerce")
    return pd.isna(stamp) or stamp.to_pydatetime() < cutoff


def save_snapshot(rows, members):
    # Keep only current constituents and write atomically.
    records = [rows[m["ticker"]] for m in members if m["ticker"] in rows and metric_count(rows[m["ticker"]])]
    if not records:
        return
    frame = pd.DataFrame(records).reindex(columns=COLUMNS).sort_values("ticker")
    temporary = SNAPSHOT.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(SNAPSHOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-age-days", type=int, default=7)
    parser.add_argument("--max-minutes", type=int, default=95)
    args = parser.parse_args()
    if args.max_age_days < 0 or args.max_minutes <= 0:
        parser.error("Age must be nonnegative and runtime must be positive.")

    members, _ = _load_members()
    rows = read_snapshot()
    cutoff = datetime.now(timezone.utc) - timedelta(days=args.max_age_days)
    pending = [member for member in members if is_due(rows.get(member["ticker"]), cutoff)]
    pending.sort(key=lambda member: (member["ticker"] in rows, str(rows.get(member["ticker"], {}).get("updated_at") or "")))
    print(f"{len(pending)} of {len(members)} constituents are due for refresh.", flush=True)

    pacer, cache = YahooPacer(), {}
    deadline = time.monotonic() + args.max_minutes * 60
    updated = failures = consecutive = 0
    for member in pending:
        if time.monotonic() >= deadline:
            print("Time budget reached. Remaining companies will be retried next run.", flush=True)
            break
        ticker = member["ticker"]
        try:
            row, retry = _one(member, pacer, cache)
        except Exception as exc:
            row, retry = None, True
            print(f"{ticker}: {str(exc)[:120]}", flush=True)

        if row is not None and metric_count(row):
            previous = rows.get(ticker, {})
            # Keep the last good values if Yahoo returned an incomplete replacement.
            if not retry or not previous or metric_count(row) > metric_count(previous):
                row["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                row["complete"] = 0 if retry else 1
                rows[ticker] = row
                updated += 1
                if updated % 10 == 0:
                    save_snapshot(rows, members)
        if retry:
            failures += 1
            consecutive += 1
        else:
            consecutive = 0

        if consecutive >= 3:
            # Avoid exhausting Yahoo's request allowance during an outage.
            print("Repeated Yahoo failures. Pausing before one final probe.", flush=True)
            time.sleep(60)
            try:
                _, probe_retry = _one(member, pacer, cache)
            except Exception:
                probe_retry = True
            if probe_retry:
                print("Yahoo remains unavailable. Keeping the saved snapshot for the next run.", flush=True)
                break
            consecutive = 0

    save_snapshot(rows, members)
    print(f"Saved {len(rows)} rows. Updated {updated}; {failures} requests need retry.", flush=True)


if __name__ == "__main__":
    main()

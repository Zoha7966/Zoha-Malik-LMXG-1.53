"""
fetch_ohlcv.py  —  Download daily OHLCV for the tickers this project needs.
============================================================================
RUN THIS ON YOUR MACHINE (it has network + your Massive key), then hand the
output file `artifacts/ohlcv_data.parquet` back.

    python fetch_ohlcv.py

What it does
------------
* Reads the ticker universe + date range produced by the news-mapping step
  (artifacts/tickers_needed.csv + artifacts/fetch_plan.txt). Falls back to a
  built-in list if those are missing.
* Fetches DAILY bars for each ticker, normalises them to one schema, caches each
  ticker to market_cache/<TICKER>.csv (so re-runs / crashes resume instantly),
  and writes the combined result to artifacts/ohlcv_data.parquet (+ .csv).

Data source
-----------
Two providers are built in:

  • MASSIVE   — uses your MASSIVE_API_KEY from .env. Because Massive's exact
                OHLCV route isn't publicly documented here, the endpoint is
                CONFIGURABLE. Set MASSIVE_BASE_URL and MASSIVE_DAILY_PATH in
                .env (from your Massive dashboard/docs), or edit
                `fetch_massive()` below. See the ⚑ EDIT HERE marker.

  • YFINANCE  — free, no key, reliable for daily bars. Used automatically as a
                fallback whenever Massive isn't configured or a call fails.

For these liquid US large-caps the DAILY OHLCV is identical across providers,
so the downstream analysis is unaffected by which one supplies the numbers.

Set PROVIDER below: "auto" (try Massive, fall back to yfinance) | "massive" |
"yfinance".
"""
from __future__ import annotations

import os
import sys
import time
import traceback

import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# ── configuration ───────────────────────────────────────────────────────────
PROVIDER = "auto"          # "auto" | "massive" | "yfinance"
SLEEP_BETWEEN = 0.6        # polite delay between tickers (seconds)
MAX_RETRIES = 3

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
CACHE = os.path.join(HERE, "market_cache")
os.makedirs(ART, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)

MASSIVE_API_KEY = os.getenv("MASSIVE_API_KEY", "").strip()
MASSIVE_BASE_URL = os.getenv("MASSIVE_BASE_URL", "https://api.massive.app").strip()
MASSIVE_DAILY_PATH = os.getenv("MASSIVE_DAILY_PATH", "").strip()

# Canonical output schema
COLUMNS = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]

# Built-in fallback universe (used only if artifacts/ files are missing)
DEFAULT_TICKERS = ["SPY", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]
DEFAULT_START, DEFAULT_END = "2025-07-07", "2026-09-05"


# ── load the fetch plan produced by the news-mapping step ────────────────────
def load_plan():
    plan = os.path.join(ART, "fetch_plan.txt")
    if os.path.exists(plan):
        lines = [l.strip() for l in open(plan, encoding="utf-8") if l.strip()]
        start, end, tickers = lines[0], lines[1], lines[2:]
        return tickers, start, end
    tcsv = os.path.join(ART, "tickers_needed.csv")
    if os.path.exists(tcsv):
        tickers = pd.read_csv(tcsv)["ticker"].tolist()
        return tickers, DEFAULT_START, DEFAULT_END
    print("  ⚠️  No artifacts/fetch_plan.txt or tickers_needed.csv — using defaults.")
    return DEFAULT_TICKERS, DEFAULT_START, DEFAULT_END


# ── provider 1: Massive ──────────────────────────────────────────────────────
def massive_symbol(ticker: str) -> str:
    """Some APIs want BRK.B instead of BRK-B. Adjust if your Massive uses a
    different convention."""
    return ticker.replace("-", ".")


def fetch_massive(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fetch daily OHLCV from Massive. Raises on any problem so the caller can
    fall back to yfinance.

    ⚑ EDIT HERE ─────────────────────────────────────────────────────────────
    Set the request to match YOUR Massive docs. You typically only need to fix:
      (1) `path`         – the daily-bars endpoint (or set MASSIVE_DAILY_PATH in .env)
      (2) `params`       – query params for symbol + date range + interval
      (3) `auth headers` – how the key is sent
      (4) `rows = ...`   – where the OHLCV list lives in the JSON response
      (5) the field-name mapping in `rename`
    ──────────────────────────────────────────────────────────────────────────
    """
    import requests

    if not MASSIVE_API_KEY:
        raise RuntimeError("MASSIVE_API_KEY not set in .env")

    sym = massive_symbol(ticker)

    # (1) endpoint
    path = MASSIVE_DAILY_PATH or f"/stocks/{sym}/ohlc/daily"
    url = MASSIVE_BASE_URL.rstrip("/") + "/" + path.lstrip("/")

    # (2) query params  (rename keys to whatever Massive expects)
    params = {"symbol": sym, "from": start, "to": end, "interval": "1d"}

    # (3) auth — try Bearer header (most common). Swap to X-API-Key / api key
    #     query param if your account uses that instead.
    headers = {
        "Authorization": f"Bearer {MASSIVE_API_KEY}",
        "Accept": "application/json",
        "User-Agent": "news-impact-pipeline/1.0",
    }

    r = requests.get(url, params=params, headers=headers, timeout=30)
    r.raise_for_status()
    data = r.json()

    # (4) locate the list of bars in the payload
    rows = data.get("results") or data.get("data") or data.get("bars") or data
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Massive returned no rows")

    # (5) map Massive's field names -> canonical schema
    rename = {
        "t": "date", "timestamp": "date", "date": "date", "datetime": "date",
        "o": "open", "open": "open",
        "h": "high", "high": "high",
        "l": "low", "low": "low",
        "c": "close", "close": "close",
        "adjClose": "adj_close", "adj_close": "adj_close",
        "v": "volume", "volume": "volume",
    }
    df = df.rename(columns=rename)
    if "adj_close" not in df:
        df["adj_close"] = df["close"]
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["ticker"] = ticker
    return df[COLUMNS]


# ── provider 2: yfinance (reliable fallback) ─────────────────────────────────
def fetch_yfinance(ticker: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    h = yf.Ticker(ticker).history(
        start=start, end=end_excl, interval="1d", auto_adjust=True, raise_errors=False
    )
    if h is None or h.empty:
        raise RuntimeError("yfinance returned no rows")
    h = h.reset_index()
    date_col = "Date" if "Date" in h.columns else h.columns[0]
    df = pd.DataFrame({
        "ticker": ticker,
        "date": pd.to_datetime(h[date_col]).dt.date,
        "open": h["Open"].values,
        "high": h["High"].values,
        "low": h["Low"].values,
        "close": h["Close"].values,     # auto-adjusted
        "adj_close": h["Close"].values,
        "volume": h["Volume"].values,
    })
    return df[COLUMNS]


def provider_order() -> list[str]:
    """Which providers to try, in order. In 'auto' mode we only attempt Massive
    when a real endpoint is configured (MASSIVE_DAILY_PATH in .env) — otherwise
    the built-in path is just a guess that would 404 / hit the WAF, so we go
    straight to yfinance (which returns identical daily bars)."""
    if PROVIDER == "massive":
        return ["massive"]
    if PROVIDER == "yfinance":
        return ["yfinance"]
    # auto
    if MASSIVE_API_KEY and MASSIVE_DAILY_PATH:
        return ["massive", "yfinance"]
    return ["yfinance"]


def fetch_one(ticker: str, start: str, end: str) -> tuple[pd.DataFrame, str]:
    """Return (df, provider_used). Honours PROVIDER, with retries."""
    order = provider_order()
    last_err = None
    for prov in order:
        fn = fetch_massive if prov == "massive" else fetch_yfinance
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                df = fn(ticker, start, end)
                if not df.empty:
                    return df, prov
            except Exception as e:
                last_err = e
                if attempt < MAX_RETRIES:
                    time.sleep(1.2 * attempt)
        # move to next provider in "auto"
    raise RuntimeError(f"all providers failed for {ticker}: {last_err}")


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    tickers, start, end = load_plan()
    print(f"Fetching {len(tickers)} tickers  |  {start} -> {end}  |  PROVIDER={PROVIDER}")
    order = provider_order()
    print("providers (in order):", order)
    if PROVIDER in ("auto", "massive"):
        print("Massive key:", "present" if MASSIVE_API_KEY else "MISSING",
              "| base:", MASSIVE_BASE_URL,
              "| path:", MASSIVE_DAILY_PATH or "(not set)")
        if PROVIDER == "auto" and "massive" not in order:
            print("  ↳ Massive endpoint not configured (MASSIVE_DAILY_PATH empty)"
                  " → using yfinance. Set it in .env to use Massive.")

    frames, used, failed = [], {}, []
    for i, tk in enumerate(tickers, 1):
        cache_fp = os.path.join(CACHE, f"{tk}.csv")
        if os.path.exists(cache_fp):
            df = pd.read_csv(cache_fp, parse_dates=["date"])
            df["date"] = df["date"].dt.date
            frames.append(df)
            used[tk] = "cache"
            print(f"  [{i:>2}/{len(tickers)}] {tk:<6} cached ({len(df)} rows)")
            continue
        try:
            df, prov = fetch_one(tk, start, end)
            df.to_csv(cache_fp, index=False)
            frames.append(df)
            used[tk] = prov
            print(f"  [{i:>2}/{len(tickers)}] {tk:<6} {prov:<9} {len(df)} rows")
        except Exception as e:
            failed.append(tk)
            print(f"  [{i:>2}/{len(tickers)}] {tk:<6} FAILED: {e}")
        time.sleep(SLEEP_BETWEEN)

    if not frames:
        print("\n❌ No data fetched. Check network / Massive config.")
        sys.exit(1)

    alldf = pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"])
    alldf = alldf.drop_duplicates(["ticker", "date"]).reset_index(drop=True)
    out_pq = os.path.join(ART, "ohlcv_data.parquet")
    out_csv = os.path.join(ART, "ohlcv_data.csv")
    alldf.to_parquet(out_pq, index=False)
    alldf.to_csv(out_csv, index=False)

    print("\n── summary ─────────────────────────────────────────────")
    print(f"  rows: {len(alldf):,}  |  tickers: {alldf['ticker'].nunique()}")
    prov_counts = pd.Series(used).value_counts().to_dict()
    print(f"  providers used: {prov_counts}")
    if failed:
        print(f"  ⚠️ FAILED ({len(failed)}): {failed}")
    print(f"\n✅ Wrote {out_pq}")
    print(f"✅ Wrote {out_csv}")
    print("\nSend me artifacts/ohlcv_data.parquet (or .csv) and I'll continue.")


if __name__ == "__main__":
    main()

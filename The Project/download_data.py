"""
Step 1: Data Download (Massive.com API)
----------------------------------------
101 stocks (5 sectors, ~20 per sector) ka 2-saal daily OHLCV data Massive
API se download karta hai aur data/raw/<SECTOR>/<TICKER>.csv mein save
karta hai.

Pehle 50, phir 71 stocks the -- ab count aur badhaya hai taake total raw
data (stocks + SPY + sector ETFs) 50,000+ rows cross kare (maam ki
requirement), aur GroupKFold ke liye bhi zyada stability mile.

Setup (ek baar):
    pip install massive python-dotenv pandas

    .env file bana lo project folder mein (quotes/spaces nahi):
        MASSIVE_API_KEY=your_key_here

Run:
    python download_data.py
"""

import os
import time
from datetime import date, timedelta
import pandas as pd
from massive import RESTClient

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv optional hai, sirf env var already set ho toh chal jayega

# ----------------------------
# Config
# ----------------------------
SECTORS = {
    "Technology": ["AAPL", "MSFT", "GOOGL", "NVDA", "META", "AMD", "INTC", "CRM", "ADBE", "NFLX",
                   "ORCL", "IBM", "QCOM", "TXN", "CSCO", "AVGO", "NOW", "PANW", "SNPS", "CDNS"],
    "Healthcare": ["JNJ", "PFE", "UNH", "ABBV", "MRK", "LLY", "TMO", "ABT", "DHR", "BMY",
                   "CVS", "CI", "HUM", "MDT", "ELV", "ISRG", "ZTS", "REGN", "VRTX", "BSX"],
    "Finance":    ["JPM", "BAC", "WFC", "GS", "MS", "C", "BLK", "SPGI", "AXP", "CME",
                   "SCHW", "USB", "PNC", "COF", "TFC", "MMC", "AON", "ICE", "NDAQ", "MET"],
    "Energy":     ["XOM", "CVX", "COP", "EOG", "SLB", "OXY", "MPC", "VLO", "PSX", "KMI",
                   "WMB", "HES", "DVN", "FANG", "TRGP", "OKE", "BKR", "HAL", "CTRA", "EQT"],
    "Consumer":   ["AMZN", "TSLA", "HD", "MCD", "NKE", "LOW", "SBUX", "TJX", "BKNG", "MAR",
                   "KO", "PG", "WMT", "COST", "PEP", "TGT", "YUM", "DG", "ROST", "DPZ", "CMG"],
}

START_DATE = (date.today() - timedelta(days=730 - 15)).isoformat()  # ~2 years back, thoda buffer
END_DATE = (date.today() - timedelta(days=1)).isoformat()            # kal tak (free tier delayed data hai)
RAW_DIR = "data/raw"
SLEEP_BETWEEN_CALLS = 13   # free tier = 5 calls/min -> ek call har 12 sec se zyada gap chahiye (buffer ke liye 13)
MAX_RETRIES = 3

API_KEY = os.environ.get("MASSIVE_API_KEY")
if not API_KEY:
    raise EnvironmentError(
        "MASSIVE_API_KEY environment variable is not set. "
        "Please add it to your .env file: MASSIVE_API_KEY=your_key_here"
    )

client = RESTClient(API_KEY)


def verify_key():
    """Loop shuru karne se pehle ek chota test call karta hai key confirm karne ke liye."""
    try:
        list(client.list_aggs(ticker="AAPL", multiplier=1, timespan="day",
                               from_=START_DATE, to=START_DATE, limit=1))
        print(f"[key ok] API key verified (last 4 chars: ...{API_KEY[-4:]})\n")
    except Exception as e:
        print(f"[key FAIL] Test call failed: {e}")
        print("Regenerate your Massive API key and set it in the .env file or environment variable.")
        raise SystemExit(1)


def download_one(ticker: str, sector: str) -> bool:
    """Ek ticker ke daily aggregates (bars) fetch karta hai aur CSV save karta hai."""
    out_dir = os.path.join(RAW_DIR, sector)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{ticker}.csv")

    if os.path.exists(out_path):
        print(f"  [skip] {ticker} already downloaded")
        return True

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            aggs = list(
                client.list_aggs(
                    ticker=ticker,
                    multiplier=1,
                    timespan="day",
                    from_=START_DATE,
                    to=END_DATE,
                    limit=50000,
                )
            )
            if not aggs:
                raise ValueError("empty response")

            rows = [{
                "Date": pd.to_datetime(a.timestamp, unit="ms", utc=True).tz_convert("America/New_York"),
                "Open": a.open,
                "High": a.high,
                "Low": a.low,
                "Close": a.close,
                "Volume": a.volume,
            } for a in aggs]

            df = pd.DataFrame(rows).sort_values("Date").set_index("Date")
            df.to_csv(out_path)
            print(f"  [ok]   {ticker} -> {out_path}  ({len(df)} rows)")
            return True

        except Exception as e:
            print(f"  [retry {attempt}/{MAX_RETRIES}] {ticker} failed: {e}")
            time.sleep(3 * attempt)

    print(f"  [FAIL] {ticker} could not be downloaded after {MAX_RETRIES} tries")
    return False


def main():
    print(f"Date range: {START_DATE} to {END_DATE}\n")
    verify_key()
    failed = []
    total = sum(len(v) for v in SECTORS.values())
    done = 0

    for sector, tickers in SECTORS.items():
        print(f"\n=== Sector: {sector} ===")
        for ticker in tickers:
            done += 1
            print(f"[{done}/{total}] {ticker}")
            ok = download_one(ticker, sector)
            if not ok:
                failed.append(ticker)
            time.sleep(SLEEP_BETWEEN_CALLS)

    print("\n----------------------------------------")
    print(f"Done. {total - len(failed)}/{total} stocks downloaded successfully.")
    if failed:
        print(f"Failed tickers (re-run script to retry these): {failed}")
    else:
        print("Stocks have been successfully downloaded. No failures.")


if __name__ == "__main__":
    main()
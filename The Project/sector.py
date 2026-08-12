"""
Download Sector ETF Data (XLK, XLF, XLV, XLE, XLY)
-------------------------------------------------------
Har GICS sector ka benchmark ETF hai:
    Technology  -> XLK
    Finance     -> XLF
    Healthcare  -> XLV
    Energy      -> XLE
    Consumer    -> XLY   (Consumer Discretionary; agar tumne staples bhi
                          include kiye hain toh XLP alag se add kar sakte ho)

Ye ETFs ka daily data download karke data/raw/SECTOR_ETFS/<TICKER>.csv
mein save karta hai. Same date range jo stocks/SPY ke liye use hua tha.

Yeh features.py ko sector-relative correlation features banane ke liye
chahiye -- abhi tak model sirf generic technical indicators (RSI, MACD,
volatility) use kar raha tha jo kisi bhi stock pe similar dikhte hain.
ETF correlation ek direct "is stock ka behavior kis sector se sabse
zyada milta hai" signal deta hai.

Run:
    python download_sector_etfs.py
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
    pass

SECTOR_ETFS = {
    "Technology": "XLK",
    "Finance": "XLF",
    "Healthcare": "XLV",
    "Energy": "XLE",
    "Consumer": "XLY",
}

START_DATE = (date.today() - timedelta(days=730 - 15)).isoformat()
END_DATE = (date.today() - timedelta(days=1)).isoformat()
OUT_DIR = "data/raw/SECTOR_ETFS"
SLEEP_BETWEEN_CALLS = 13
MAX_RETRIES = 3

API_KEY = os.environ.get("MASSIVE_API_KEY")
if not API_KEY:
    raise EnvironmentError("MASSIVE_API_KEY set nahi hai .env mein")

client = RESTClient(API_KEY)


def download_one(ticker: str) -> bool:
    out_path = os.path.join(OUT_DIR, f"{ticker}.csv")
    if os.path.exists(out_path):
        print(f"  [skip] {ticker} already downloaded")
        return True

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            aggs = list(client.list_aggs(
                ticker=ticker, multiplier=1, timespan="day",
                from_=START_DATE, to=END_DATE, limit=50000,
            ))
            if not aggs:
                raise ValueError("empty response")

            rows = [{
                "Date": pd.to_datetime(a.timestamp, unit="ms", utc=True).tz_convert("America/New_York"),
                "Open": a.open, "High": a.high, "Low": a.low,
                "Close": a.close, "Volume": a.volume,
            } for a in aggs]

            df = pd.DataFrame(rows).sort_values("Date")
            os.makedirs(OUT_DIR, exist_ok=True)
            df.to_csv(out_path, index=False)
            print(f"  [ok]   {ticker} -> {out_path}  ({len(df)} rows)")
            return True

        except Exception as e:
            print(f"  [retry {attempt}/{MAX_RETRIES}] {ticker} failed: {e}")
            time.sleep(3 * attempt)

    print(f"  [FAIL] {ticker} could not be downloaded")
    return False


def main():
    print(f"Downloading sector ETFs: {START_DATE} to {END_DATE}\n")
    failed = []
    for sector, ticker in SECTOR_ETFS.items():
        print(f"[{sector}] {ticker}")
        ok = download_one(ticker)
        if not ok:
            failed.append(ticker)
        time.sleep(SLEEP_BETWEEN_CALLS)

    print("\n----------------------------------------")
    if failed:
        print(f"Failed: {failed} (re-run script to retry)")
    else:
        print("Sab sector ETFs download ho gaye. Ab features.py chalao.")


if __name__ == "__main__":
    main()
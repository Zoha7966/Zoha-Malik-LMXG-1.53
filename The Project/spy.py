"""
Download SPY (S&P 500 ETF) Data
-----------------------------------
Beta calculate karne ke liye market benchmark (SPY) ka data chahiye.
Same date range use karta hai jo tumhare stocks ke liye use hua tha.

Run:
    python download_spy.py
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

START_DATE = (date.today() - timedelta(days=730 - 15)).isoformat()
END_DATE = (date.today() - timedelta(days=1)).isoformat()
OUT_PATH = "data/raw/SPY.csv"

API_KEY = os.environ.get("MASSIVE_API_KEY")
if not API_KEY:
    raise EnvironmentError("MASSIVE_API_KEY set nahi hai .env mein")

client = RESTClient(API_KEY)


def main():
    print(f"Downloading SPY: {START_DATE} to {END_DATE}")
    for attempt in range(1, 4):
        try:
            aggs = list(client.list_aggs(
                ticker="SPY", multiplier=1, timespan="day",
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
            os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
            df.to_csv(OUT_PATH, index=False)
            print(f"Saved {len(df)} rows to {OUT_PATH}")
            return

        except Exception as e:
            print(f"[retry {attempt}/3] failed: {e}")
            time.sleep(3 * attempt)

    print("FAILED to download SPY after 3 tries")


if __name__ == "__main__":
    main()
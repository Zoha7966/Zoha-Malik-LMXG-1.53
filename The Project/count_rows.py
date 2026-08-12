"""
Utility: Count Total Raw Data Rows
--------------------------------------
Sab CSV files (stocks + SPY + sector ETFs) ke rows count karke total
deta hai -- taake pata chale abhi "total data" kitna hai, aur maam ke
50,000+ requirement ke against kahan khade ho.

Run:
    python count_raw_rows.py
"""

import os
import pandas as pd

RAW_DIR = "data/raw"


def main():
    total_rows = 0
    total_files = 0
    breakdown = {}

    for root, dirs, files in os.walk(RAW_DIR):
        for fname in files:
            if not fname.endswith(".csv"):
                continue
            path = os.path.join(root, fname)
            df = pd.read_csv(path)
            n = len(df)

            category = os.path.relpath(root, RAW_DIR)
            breakdown.setdefault(category, {"files": 0, "rows": 0})
            breakdown[category]["files"] += 1
            breakdown[category]["rows"] += n

            total_rows += n
            total_files += 1

    print("=" * 50)
    print("RAW DATA COUNT")
    print("=" * 50)
    for category, info in sorted(breakdown.items()):
        print(f"  {category:15s} {info['files']:3d} files   {info['rows']:>8,} rows")
    print("-" * 50)
    print(f"  {'TOTAL':15s} {total_files:3d} files   {total_rows:>8,} rows")
    print("=" * 50)

    if total_rows >= 50000:
        print(f"\n✅ 50,000+ requirement met ({total_rows:,} rows)")
    else:
        gap = 50000 - total_rows
        avg_rows_per_stock = total_rows / max(total_files, 1)
        extra_stocks_needed = int(gap / avg_rows_per_stock) + 1
        print(f"\n⚠️  {gap:,} rows short of 50,000.")
        print(f"   Roughly {extra_stocks_needed} more stocks chahiye (avg {avg_rows_per_stock:.0f} rows/ticker ke hisaab se).")


if __name__ == "__main__":
    main()
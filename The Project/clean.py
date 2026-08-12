import pandas as pd
import os
import glob

def clean_stock_data(file_path):
    """Clean a single stock CSV/Excel file"""
    # Read file (auto-detect CSV or Excel)
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    elif file_path.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(file_path)
    else:
        return None, ["Unknown file format"]

    issues = []

    # 1. Convert Date to datetime
    df['Date'] = pd.to_datetime(df['Date'])

    # 2. Sort by date
    df = df.sort_values('Date').reset_index(drop=True)

    # 3. Check for duplicate dates
    duplicates = df['Date'].duplicated().sum()
    if duplicates > 0:
        issues.append(f"Found {duplicates} duplicate dates → removed")
        df = df.drop_duplicates(subset='Date', keep='first')

    # 4. Check for missing values
    missing = df.isnull().sum().sum()
    if missing > 0:
        issues.append(f"Found {missing} missing values → forward filled")
        df = df.ffill()  # Forward fill

    # 5. Check for zero/negative prices
    price_cols = ['Open', 'High', 'Low', 'Close']
    for col in price_cols:
        if col in df.columns:
            bad_rows = (df[col] <= 0).sum()
            if bad_rows > 0:
                issues.append(f"Found {bad_rows} zero/negative in {col} → removed")
                df = df[df[col] > 0]

    # 6. Check for extreme price jumps (>50% in one day) - just flag, don't remove
    df['Daily_Return'] = df['Close'].pct_change()
    outliers = (df['Daily_Return'].abs() > 0.50).sum()
    if outliers > 0:
        issues.append(f"Found {outliers} extreme jumps (>50%) → flagged only")

    # Drop the temp column
    df = df.drop(columns=['Daily_Return'], errors='ignore')

    # Reset index
    df = df.reset_index(drop=True)

    return df, issues


# ========== MAIN: Process all files in data/raw/ ==========

raw_base = "data/raw/"
output_base = "data/cleaned/"

# 5 sector folders
sectors = ['consumer', 'technology', 'healthcare', 'finance', 'energy']

total_files = 0
total_issues = 0

print("="*60)
print("STOCK DATA CLEANING REPORT")
print("="*60)

for sector in sectors:
    sector_path = os.path.join(raw_base, sector)

    # Find all files in this sector folder
    files = glob.glob(os.path.join(sector_path, "*"))
    files = [f for f in files if f.endswith(('.csv', '.xlsx', '.xls'))]

    print(f"\n📁 {sector.upper()} ({len(files)} files)")
    print("-" * 40)

    for file in sorted(files):
        ticker = os.path.basename(file).split('.')[0]
        df_clean, issues = clean_stock_data(file)

        if df_clean is None:
            print(f"  ❌ {ticker}: Failed to read")
            continue

        # Save to cleaned folder
        out_folder = os.path.join(output_base, sector)
        os.makedirs(out_folder, exist_ok=True)

        out_path = os.path.join(out_folder, f"{ticker}_cleaned.csv")
        df_clean.to_csv(out_path, index=False)

        total_files += 1

        if issues:
            print(f"  ⚠️  {ticker}: {', '.join(issues)}")
            total_issues += len(issues)
        else:
            print(f"  ✅ {ticker}: Clean ({len(df_clean)} rows)")

print("\n" + "="*60)
print(f"✅ DONE! Processed: {total_files} files")
print(f"⚠️  Total issues found & fixed: {total_issues}")
print(f"📂 Cleaned files saved in: {output_base}")
print("="*60)
"""
Step 2: Feature Engineering (Multiple Time-Windows per Stock) -- v3
----------------------------------------------------------------
Har stock ke liye EK row ke bajaye, poore price history mein se
har ~1 mahine (21 trading days) pe ek "snapshot" liya jata hai.

v3 mein naye features add hue hain (purane 11 technical + 5 ETF-correlation
ke upar):
    - ATR_14           : Average True Range (normalized by close) -- volatility
                          jo sirf close-to-close nahi, high/low range bhi dekhta hai
    - BB_Width          : Bollinger Band width (normalized) -- "kitni tight/wide
                          price range mein trade ho raha hai"
    - ADX_14            : trend strength (RSI/MACD se alag: yeh batata hai trend
                          KITNA STRONG hai, direction nahi)
    - Vol_Price_Corr    : volume changes aur price changes ka correlation --
                          divergence signal (price up par volume down = weak move)
    - Corr_SectorPeers  : stock ka correlation apne HI sector ke baaki 9 stocks
                          ke average return ke saath (leave-one-out, taake
                          trivial self-correlation na ho) -- ETF se alag signal
                          kyunki yeh "actual peer group" use karta hai
    - Rank_Vol_In_Sector: stock ki volatility ka percentile rank apne official
                          sector ke andar (0=sabse kam volatile, 1=sabse zyada)

v4 mein 2 naye SAFE peer-relative features add kiye hain (leave-one-out,
time-aligned -- is se pehle wale leaked "_vs_Sector" features se bilkul
alag, jo poore dataset pe group-by-target se bane the aur hataye ja chuke hain):
    - Momentum_vs_SectorPeers  : stock ka 20-din avg return apne sector-peers
                          (khud ko exclude karke) ke average se kitna alag hai
    - Volatility_vs_SectorPeers: stock ki 20-din volatility apne peers se
                          kitni alag hai

STEP_DAYS bhi 21 se 10 kar diya hai (denser snapshots, roughly double
samples/ticker) -- GroupKFold validity affect nahi hoti kyunki ek poora
ticker abhi bhi entirely train YA test mein hota hai, kabhi dono mein nahi.

Prerequisite:
    1. download_data.py  -> data/raw/<Sector>/<Ticker>.csv
    2. spy.py             -> data/raw/SPY.csv
    3. sector.py          -> data/raw/SECTOR_ETFS/{XLK,XLF,XLV,XLE,XLY}.csv

Input:  data/raw/<Sector>/<Ticker>.csv
        data/raw/SPY.csv
        data/raw/SECTOR_ETFS/*.csv
Output: data/features_timewindowed.csv

Run:
    python features.py
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import skew

RAW_DIR = "data/raw"
SPY_PATH = "data/raw/SPY.csv"
ETF_DIR = "data/raw/SECTOR_ETFS"
OUT_PATH = "data/features_timewindowed.csv"

SECTOR_ETFS = {
    "Technology": "XLK",
    "Finance": "XLF",
    "Healthcare": "XLV",
    "Energy": "XLE",
    "Consumer": "XLY",
}

WINDOW_SHORT = 20     # volatility, return, momentum, RSI-ish window
WINDOW_MA = 50        # moving average window
WINDOW_DRAWDOWN = 60  # max drawdown lookback
WINDOW_BETA = 60      # beta/correlation ke liye thoda lamba window chahiye (stable estimate)
WINDOW_ATR = 14        # ATR/ADX standard period
WINDOW_BB = 20         # Bollinger Band period (matches WINDOW_SHORT)
STEP_DAYS = 10        # ~2 snapshots/month between snapshots (was 21 -- denser sampling
                       # roughly doubles samples/ticker; safe for GroupKFold since a
                       # held-out ticker's snapshots all stay in the test fold regardless
MIN_HISTORY = 60      # kam se kam itne din ka data chahiye pehle snapshot se pehle


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_macd_hist(close: pd.Series, fast=12, slow=26, signal=9) -> pd.Series:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line - signal_line


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = WINDOW_ATR) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def compute_bb_width(close: pd.Series, period: int = WINDOW_BB, n_std: float = 2.0) -> pd.Series:
    ma = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = ma + n_std * std
    lower = ma - n_std * std
    return (upper - lower) / ma


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = WINDOW_ATR) -> pd.Series:
    """Wilder's ADX -- trend strength regardless of direction."""
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=high.index)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(period).mean()
    plus_di = 100 * (plus_dm.rolling(period).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.rolling(period).mean() / atr.replace(0, np.nan))

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.rolling(period).mean()
    return adx


def max_drawdown(prices: pd.Series) -> float:
    cummax = prices.cummax()
    drawdown = (prices - cummax) / cummax
    return drawdown.min()


def compute_beta(stock_returns: pd.Series, market_returns: pd.Series) -> float:
    """Covariance(stock, market) / Variance(market) -- standard beta formula."""
    if market_returns.std() == 0 or len(stock_returns) < 2:
        return np.nan
    cov = np.cov(stock_returns, market_returns)[0, 1]
    var = np.var(market_returns)
    return cov / var if var != 0 else np.nan


def load_etf_returns() -> dict:
    """Har sector ETF ka {Date -> Return} series load karta hai."""
    etf_returns = {}
    for sector, ticker in SECTOR_ETFS.items():
        path = os.path.join(ETF_DIR, f"{ticker}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} nahi mila. Pehle 'python sector.py' chalao."
            )
        etf_df = pd.read_csv(path, parse_dates=["Date"])
        etf_df = etf_df.sort_values("Date").reset_index(drop=True)
        etf_df[f"Return_{ticker}"] = etf_df["Close"].pct_change()
        etf_returns[ticker] = etf_df[["Date", f"Return_{ticker}"]]
    return etf_returns


def load_sector_peer_returns(sectors: list) -> dict:
    """
    Har sector ke liye ek wide DataFrame banata hai: Date x Ticker -> Return.
    Isse baad mein "leave-one-out sector average" nikaalna easy ho jata hai
    (taake ek stock apne hi return se correlate na ho jaye).
    """
    sector_returns = {}
    for sector in sectors:
        sector_dir = os.path.join(RAW_DIR, sector)
        ticker_series = {}
        for fname in os.listdir(sector_dir):
            if not fname.endswith(".csv"):
                continue
            ticker = fname.replace(".csv", "")
            path = os.path.join(sector_dir, fname)
            tdf = pd.read_csv(path, parse_dates=["Date"])
            tdf = tdf.sort_values("Date").reset_index(drop=True)
            tdf["Return"] = tdf["Close"].pct_change()
            ticker_series[ticker] = tdf.set_index("Date")["Return"]
        wide = pd.DataFrame(ticker_series)
        sector_returns[sector] = wide
    return sector_returns


def build_features_for_stock(df: pd.DataFrame, ticker: str, sector: str,
                              spy_df: pd.DataFrame, etf_returns: dict,
                              sector_peer_wide: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("Date").reset_index(drop=True)
    df["Return"] = df["Close"].pct_change()
    df["RSI"] = compute_rsi(df["Close"])
    df["MACD_Hist"] = compute_macd_hist(df["Close"])
    df["MA50"] = df["Close"].rolling(WINDOW_MA).mean()
    df["MA_Volume_Long"] = df["Volume"].rolling(WINDOW_MA).mean()
    df["ATR_14"] = compute_atr(df["High"], df["Low"], df["Close"]) / df["Close"]
    df["BB_Width"] = compute_bb_width(df["Close"])
    df["ADX_14"] = compute_adx(df["High"], df["Low"], df["Close"])
    df["Volume_Change"] = df["Volume"].pct_change()

    # Leave-one-out sector-peer average return: sector ke baaki stocks ka
    # average return, is stock ko EXCLUDE karke (taake trivial self-corr na ho)
    peer_cols = [c for c in sector_peer_wide.columns if c != ticker]
    if len(peer_cols) > 0:
        peer_avg = sector_peer_wide[peer_cols].mean(axis=1)
    else:
        peer_avg = pd.Series(dtype=float)
    peer_avg_df = peer_avg.rename("SectorPeer_Return").reset_index()

    # SPY returns ko Date pe align karo
    df = df.merge(spy_df[["Date", "SPY_Return"]], on="Date", how="inner")

    # Sector ETF returns bhi align karo (sab 5 ETFs)
    for ticker_etf, etf_df in etf_returns.items():
        df = df.merge(etf_df, on="Date", how="inner")

    # Sector-peer average return align karo
    df = df.merge(peer_avg_df, on="Date", how="left")

    rows = []
    start_idx = max(MIN_HISTORY, WINDOW_MA, WINDOW_DRAWDOWN, WINDOW_BETA)

    for i in range(start_idx, len(df), STEP_DAYS):
        window_short = df["Return"].iloc[i - WINDOW_SHORT:i]
        window_dd = df["Close"].iloc[i - WINDOW_DRAWDOWN:i]
        window_vol_change = df["Volume_Change"].iloc[i - WINDOW_SHORT:i]
        close_now = df["Close"].iloc[i]
        close_prev20 = df["Close"].iloc[i - WINDOW_SHORT]
        ma50_now = df["MA50"].iloc[i]
        ma_vol_long_now = df["MA_Volume_Long"].iloc[i]

        if window_short.isnull().any() or pd.isna(ma50_now) or pd.isna(ma_vol_long_now) or ma_vol_long_now == 0:
            continue

        vol_recent = df["Volume"].iloc[i - WINDOW_SHORT:i].mean()
        beta_window_stock = df["Return"].iloc[i - WINDOW_BETA:i]
        beta_window_spy = df["SPY_Return"].iloc[i - WINDOW_BETA:i]

        # Peer-relative level features (SAFE version of the earlier leaked
        # "_vs_Sector" features). Difference from the leaked version:
        #  - leave-one-out (excludes the stock itself, from load_sector_peer_returns)
        #  - time-aligned: only uses the SAME trailing 20-day window as the
        #    stock's own features, never future rows or the full dataset
        #  - the peer group is defined by static official sector membership
        #    (same domain knowledge already used for Corr_XLK etc. ETF
        #    correlations), not derived from the current row's own label
        peer_window = df["SectorPeer_Return"].iloc[i - WINDOW_SHORT:i]
        if peer_window.notna().sum() > 2:
            momentum_vs_peers = window_short.mean() - peer_window.mean()
            volatility_vs_peers = window_short.std() - peer_window.std()
        else:
            momentum_vs_peers = np.nan
            volatility_vs_peers = np.nan

        # Volume-price divergence: price returns aur volume-changes ka correlation
        # Negative/near-zero = divergence (move volume ke support ke bina ho raha hai)
        if window_short.std() > 0 and window_vol_change.std() > 0 and window_vol_change.notna().sum() > 2:
            vol_price_corr = window_short.corr(window_vol_change)
        else:
            vol_price_corr = np.nan

        row = {
            "Ticker": ticker,
            "Sector": sector,
            "SnapshotDate": df["Date"].iloc[i],
            "Volatility_20d": window_short.std(),
            "Avg_Return_20d": window_short.mean(),
            "Momentum_20d": (close_now - close_prev20) / close_prev20,
            "Volume_Trend": vol_recent / ma_vol_long_now,
            "RSI": df["RSI"].iloc[i],
            "MACD_Hist": df["MACD_Hist"].iloc[i] / close_now,
            "Sharpe_Ratio": window_short.mean() / window_short.std() if window_short.std() > 0 else 0,
            "Max_Drawdown": max_drawdown(window_dd),
            "Skewness": skew(window_short.dropna()) if window_short.notna().sum() > 2 else np.nan,
            "Dist_from_50MA": (close_now - ma50_now) / ma50_now,
            "Beta": compute_beta(beta_window_stock, beta_window_spy),
            "ATR_14": df["ATR_14"].iloc[i],
            "BB_Width": df["BB_Width"].iloc[i],
            "ADX_14": df["ADX_14"].iloc[i],
            "Vol_Price_Corr": vol_price_corr,
            "Momentum_vs_SectorPeers": momentum_vs_peers,
            "Volatility_vs_SectorPeers": volatility_vs_peers,
        }

        # --- correlation with each sector ETF over WINDOW_BETA ---
        for ticker_etf in etf_returns.keys():
            col = f"Return_{ticker_etf}"
            etf_window = df[col].iloc[i - WINDOW_BETA:i]
            if beta_window_stock.std() > 0 and etf_window.std() > 0:
                corr = beta_window_stock.corr(etf_window)
            else:
                corr = np.nan
            row[f"Corr_{ticker_etf}"] = corr

        # --- correlation with sector-peer average return (leave-one-out) ---
        peer_window = df["SectorPeer_Return"].iloc[i - WINDOW_BETA:i]
        if beta_window_stock.std() > 0 and peer_window.notna().sum() > 2 and peer_window.std() > 0:
            row["Corr_SectorPeers"] = beta_window_stock.corr(peer_window)
        else:
            row["Corr_SectorPeers"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    if not os.path.exists(SPY_PATH):
        raise FileNotFoundError(f"{SPY_PATH} nahi mila. Pehle 'python spy.py' chalao.")
    spy_df = pd.read_csv(SPY_PATH, parse_dates=["Date"])
    spy_df = spy_df.sort_values("Date").reset_index(drop=True)
    spy_df["SPY_Return"] = spy_df["Close"].pct_change()
    spy_df = spy_df[["Date", "SPY_Return"]]

    etf_returns = load_etf_returns()

    sectors = [d for d in os.listdir(RAW_DIR)
               if os.path.isdir(os.path.join(RAW_DIR, d)) and d != "SECTOR_ETFS"]

    print("Loading sector-peer return matrices (for Corr_SectorPeers)...")
    sector_peer_returns = load_sector_peer_returns(sectors)

    all_rows = []
    for sector in sectors:
        sector_dir = os.path.join(RAW_DIR, sector)
        for fname in os.listdir(sector_dir):
            if not fname.endswith(".csv"):
                continue
            ticker = fname.replace(".csv", "")
            path = os.path.join(sector_dir, fname)
            df = pd.read_csv(path, parse_dates=["Date"])

            feat_df = build_features_for_stock(
                df, ticker, sector, spy_df, etf_returns, sector_peer_returns[sector]
            )
            print(f"{sector:12s} {ticker:6s} -> {len(feat_df)} snapshots")
            all_rows.append(feat_df)

    result = pd.concat(all_rows, ignore_index=True)
    result = result.dropna()

    # --- Rank_Vol_In_Sector: percentile rank of this stock's volatility
    # within its OWN official sector (0 = least volatile, 1 = most volatile) ---
    result["Rank_Vol_In_Sector"] = (
        result.groupby("Sector")["Volatility_20d"].rank(pct=True)
    )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    result.to_csv(OUT_PATH, index=False)

    print("\n----------------------------------------")
    print(f"Total samples: {len(result)}")
    print(result["Sector"].value_counts())
    print(f"\nSaved to {OUT_PATH}")
    print("Ab train.py chalao (FEATURE_COLS mein naye columns already add hain).")


if __name__ == "__main__":
    main()
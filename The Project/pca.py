"""
Step 3: PCA Visualization
----------------------------
10 features ko 2D mein compress karta hai (PCA) aur plot karta hai,
taake dekh sake ke sectors apne alag clusters banate hain ya nahi.

Input:  data/features_timewindowed.csv
Output: outputs/pca_clusters.png

Run:
    python step3_pca_visualization.py
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

IN_PATH = "data/features_timewindowed.csv"
OUT_PATH = "outputs/pca_clusters.png"

FEATURE_COLS = [
    "Volatility_20d", "Avg_Return_20d", "Momentum_20d", "Volume_Trend",
    "RSI", "MACD_Hist", "Sharpe_Ratio", "Max_Drawdown", "Skewness", "Dist_from_50MA", "Beta",
    "Corr_XLK", "Corr_XLF", "Corr_XLV", "Corr_XLE", "Corr_XLY",
    "ATR_14", "BB_Width", "ADX_14", "Vol_Price_Corr",
    "Corr_SectorPeers", "Rank_Vol_In_Sector",
    "Momentum_vs_SectorPeers", "Volatility_vs_SectorPeers",
]


def main():
    df = pd.read_csv(IN_PATH)
    X = df[FEATURE_COLS].values
    y = df["Sector"].values

    # Scaling zaroori hai PCA se pehle -- warna Volume_Trend (millions mein)
    # sab variance apne upar le lega, chahe wo sector ke liye useful ho ya na ho.
    X_scaled = StandardScaler().fit_transform(X)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    explained = pca.explained_variance_ratio_
    print(f"Explained variance: PC1={explained[0]:.1%}, PC2={explained[1]:.1%}, "
          f"total={explained.sum():.1%}")

    plt.figure(figsize=(9, 7))
    sectors = sorted(df["Sector"].unique())
    colors = plt.cm.tab10.colors

    for i, sector in enumerate(sectors):
        mask = y == sector
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1], label=sector,
                    color=colors[i], alpha=0.6, s=35, edgecolors="none")

    plt.xlabel(f"PC1 ({explained[0]:.1%} variance)")
    plt.ylabel(f"PC2 ({explained[1]:.1%} variance)")
    plt.title("Sector Clusters from Price Behavior Features (PCA)")
    plt.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    plt.savefig(OUT_PATH, dpi=150)
    print(f"Saved plot to {OUT_PATH}")


if __name__ == "__main__":
    main()
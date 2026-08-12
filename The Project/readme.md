 
# Sector Classification from Stock Price Behavior

Predicting a stock's GICS sector purely from its price/volume behavior — no
company name, industry description, or fundamentals used as input — and
using classification errors to detect stocks whose market behavior has
drifted from their official sector label.

**Final result:** 88.1% accuracy on entirely unseen stocks (GroupKFold),
95.1% accuracy on sector-signal presence (StratifiedKFold), using a
Stacking Ensemble (Random Forest + XGBoost + SVM).

---

## Project Structure

```
project/
├── data/
│   ├── raw/
│   │   ├── Technology/<TICKER>.csv       # ~22 stocks
│   │   ├── Healthcare/<TICKER>.csv       # ~22 stocks
│   │   ├── Finance/<TICKER>.csv          # ~22 stocks
│   │   ├── Energy/<TICKER>.csv           # ~22 stocks
│   │   ├── Consumer/<TICKER>.csv         # ~22 stocks
│   │   ├── SPY.csv                       # market benchmark
│   │   └── SECTOR_ETFS/{XLK,XLF,XLV,XLE,XLY}.csv
│   └── features_timewindowed.csv         # final engineered dataset (4,544 rows x 29 features)
├── outputs/
│   ├── best_hyperparams.json             # tuned model parameters
│   ├── confusion_matrix_*.png            # per model, per CV method
│   ├── pca_clusters.png
│   ├── sector_drift_report.csv / .txt
│   └── Final_Report.docx
├── download_data.py                      # Step 1a: download stock OHLCV
├── spy.py                                # Step 1b: download market benchmark
├── sector.py                             # Step 1c: download sector ETFs
├── count_raw_rows.py                     # utility: verify total raw data size
├── features.py                           # Step 2: build 29 engineered features
├── tune_hyperparameters.py               # Step 3: RandomizedSearchCV (GroupKFold-safe)
├── train.py                              # Step 4: train + dual-evaluate 5 models
├── ensemble.py                           # standalone voting-ensemble check (optional)
├── pca.py                                # Step 5: 2D PCA visualization
└── detect_sector_drift.py                # Step 6: anomaly / drift detection report
```

---

## Setup

```bash
pip install pandas numpy scipy scikit-learn xgboost matplotlib seaborn massive python-dotenv
```

Create a `.env` file in the project root:

```
MASSIVE_API_KEY=your_key_here
```

---

## How to Run (in order)

```bash
# 1. Download raw data (New York time, ~2 years daily OHLCV)
python download_data.py     # 110 stocks, ~25-30 min (API rate-limited)
python spy.py                # market benchmark
python sector.py             # 5 sector ETFs

# 2. Sanity-check data volume
python count_raw_rows.py     # confirms 50,000+ raw rows

# 3. Build features (29 features per snapshot)
python features.py

# 4. Hyperparameter tuning (GroupKFold-safe, ~15-20 min)
python tune_hyperparameters.py

# 5. Train + evaluate all models
python train.py

# 6. Visualize
python pca.py

# 7. Detect sector drift / anomalies
python detect_sector_drift.py
```

Re-running from Step 3 onward is enough if only code/features change — no
need to re-download raw data unless the ticker list or timezone handling
changes.

---

## Data

- **110 stocks** across 5 GICS sectors (Technology, Healthcare, Finance,
  Energy, Consumer), plus SPY and 5 sector-benchmark ETFs (XLK, XLF, XLV,
  XLE, XLY).
- **~2 years** of daily OHLCV data, timestamps in **America/New_York**
  timezone (source data is UTC; converted during download).
- **50,000+ raw rows** total across all files.
- Each stock's history is converted into multiple time-windowed snapshots
  (~2 per trading month, STEP_DAYS=10), giving **4,544 labeled
  samples** for training/evaluation.

No database is used — all data is static, downloaded once, and small
enough (~55k rows) that CSV files are simpler and sufficient for this
project's scope.

---

## Features (29 in CSV + 2 added at training time)

| Group | Count | Features |
|---|---|---|
| Core technical | 11 | Volatility_20d, Avg_Return_20d, Momentum_20d, Volume_Trend, RSI, MACD_Hist, Sharpe_Ratio, Max_Drawdown, Skewness, Dist_from_50MA, Beta |
| Sector-ETF correlation | 10 | Corr_XLK_60d, Corr_XLK_120d, Corr_XLF_60d, Corr_XLF_120d, Corr_XLV_60d, Corr_XLV_120d, Corr_XLE_60d, Corr_XLE_120d, Corr_XLY_60d, Corr_XLY_120d |
| Trend/range | 4 | ATR_14, BB_Width, ADX_14, Vol_Price_Corr |
| Peer-group | 4 | Corr_SectorPeers, Rank_Vol_In_Sector, Momentum_vs_SectorPeers, Volatility_vs_SectorPeers |
| Training-only (leak-free) | 2 | Market_Adjusted_Return, Return_Consistency |

*Note: Sector-ETF correlations are computed at two lookback windows —
60-day (medium-term stable) and 120-day (long-term structural) — to capture
time-varying sector dynamics.*

---

## Methodology

Two cross-validation strategies are used together (see `train.py`):

- **StratifiedKFold** — random split, ignores which stock each snapshot
  came from. Answers: *do sector patterns exist in the data at all?*
  Optimistic (same-stock snapshots can leak across train/test).
- **GroupKFold** — all snapshots of a stock stay entirely in train OR
  test. Answers: *does the model generalize to stocks it has never seen?*
  This is the realistic, primary metric.

The gap between StratifiedKFold and GroupKFold accuracy is a diagnostic:
a large gap indicates the model is memorizing individual stocks rather than
learning genuine sector-level patterns.

---

## Results

| Model | StratifiedKFold | GroupKFold | Gap |
|---|---|---|---|
| Random Forest | 88.9% | 78.0% | 10.9% |
| XGBoost | 94.9% | 87.1% | 7.8% |
| SVM | 93.7% | 86.6% | 7.1% |
| Voting Ensemble | 95.1% | 88.0% | 7.1% |
| **Stacking Ensemble** | **95.1%** | **88.1%** | **7.0%** |

**Stacking Ensemble** (RF + XGBoost + SVM → Logistic Regression
meta-learner) is the final model: best accuracy on both metrics.
The 7.0% gap indicates mild stock-specific memorization, but GroupKFold
accuracy remains strong at 88.1%.

---

## GroupKFold Per-Sector Performance (Stacking)

| Sector | Precision | Recall | F1-Score |
|---|---|---|---|
| Consumer | 0.77 | 0.82 | 0.80 |
| Energy | 0.99 | 0.97 | 0.98 |
| Finance | 0.89 | 0.88 | 0.89 |
| Healthcare | 0.83 | 0.77 | 0.80 |
| Technology | 0.97 | 0.97 | 0.97 |

**Weakest sector:** Consumer (F1 = 0.80) — reflects genuine heterogeneity
within the sector (high-growth discretionary names vs. defensive staples).  
**Strongest sector:** Energy (F1 = 0.98) — distinct commodity-driven
behavior is easily separable.

---

## Sector Drift / Anomaly Detection

`detect_sector_drift.py` uses the Stacking Ensemble's GroupKFold
(unseen-stock) predictions to flag stocks whose behavior consistently
points to a different sector than their official label:

| Ticker | Official | Behaves Like | Frequency |
|---|---|---|---|
| CME | Finance | Consumer | 90% of snapshots |
| ISRG | Healthcare | Consumer | 60% of snapshots |

**CME Group** (Finance → Consumer): Exchange "toll-collector" model with
low beta and stable fee revenue resembles defensive Consumer Staples more
than typical banking/credit-cycle exposure.

**Intuitive Surgical** (Healthcare → Consumer): High-margin, recurring
revenue from robotic surgery systems produces low-volatility, stable cash
flow characteristics closer to Consumer than biotech/healthcare volatility.

---

# Author
Zoha Malik  
LMXG-1.53  
AI/ML Pre Internship
```

**Bas isse overwrite karo.** Ab yeh tumhare `train.py` ke 4,544 samples, 88.1% GroupKFold, 95.1% StratifiedKFold, aur 7.0% gap se match karta hai. Drift section bhi Stacking Ensemble use karne ka dava karta hai (jo tune abhi fix kiya).
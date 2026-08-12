"""
Step 5: Sector Drift / Anomaly Detection Report
----------------------------------------------------
Yeh script model ka use karke har stock ke price-behavior ko uske
OFFICIAL sector label ke saath compare karta hai. 

Method: GroupKFold cross-validated predictions (unseen-stock predictions).
Model: Stacking Ensemble (RF + XGBoost + SVM -> Logistic Regression)

Input:  data/features_timewindowed.csv
Output: outputs/sector_drift_report.csv
        outputs/sector_drift_report.txt
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

IN_PATH = "data/features_timewindowed.csv"
OUT_DIR = "outputs"
CSV_OUT = os.path.join(OUT_DIR, "sector_drift_report.csv")
TXT_OUT = os.path.join(OUT_DIR, "sector_drift_report.txt")
TUNED_PARAMS_PATH = "outputs/best_hyperparams.json"

FEATURE_COLS = [
    "Volatility_20d", "Avg_Return_20d", "Momentum_20d", "Volume_Trend",
    "RSI", "MACD_Hist", "Sharpe_Ratio", "Max_Drawdown", "Skewness", "Dist_from_50MA", "Beta",
    # Multi-window ETF correlations (60d + 120d)
    "Corr_XLK_60d", "Corr_XLK_120d",
    "Corr_XLF_60d", "Corr_XLF_120d",
    "Corr_XLV_60d", "Corr_XLV_120d",
    "Corr_XLE_60d", "Corr_XLE_120d",
    "Corr_XLY_60d", "Corr_XLY_120d",
    "ATR_14", "BB_Width", "ADX_14", "Vol_Price_Corr",
    "Corr_SectorPeers", "Rank_Vol_In_Sector",
    "Momentum_vs_SectorPeers", "Volatility_vs_SectorPeers",
]
N_SPLITS = 5
DRIFT_THRESHOLD = 0.5


def load_tuned_params():
    if os.path.exists(TUNED_PARAMS_PATH):
        with open(TUNED_PARAMS_PATH) as f:
            tuned = json.load(f)
        print(f"[info] Tuned hyperparameters loaded from {TUNED_PARAMS_PATH}\n")
        return tuned
    print(f"[info] {TUNED_PARAMS_PATH} not found -- using default/manual params\n")
    return None


def add_sector_relative_features(df):
    """Leak-free sector-relative features."""
    df["Market_Adjusted_Return"] = df["Avg_Return_20d"] - df["Beta"] * 0.001
    df["Return_Consistency"] = df["Avg_Return_20d"] / (df["Volatility_20d"] + 1e-8)
    return df


def build_stacking_model(tuned):
    """Stacking Ensemble: RF + XGBoost + SVM -> Logistic Regression"""
    rf = RandomForestClassifier(random_state=42, **tuned["Random_Forest"]["params"]) \
        if tuned and "Random_Forest" in tuned \
        else RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42)

    xgb = XGBClassifier(eval_metric="mlogloss", random_state=42, **tuned["XGBoost"]["params"]) \
        if tuned and "XGBoost" in tuned \
        else XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                          eval_metric="mlogloss", random_state=42)

    svm_base = SVC(random_state=42, **tuned["SVM"]["params"]) \
        if tuned and "SVM" in tuned \
        else SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
    svm = CalibratedClassifierCV(svm_base, cv=3, method="sigmoid")

    return StackingClassifier(
        estimators=[("rf", rf), ("xgb", xgb), ("svm", svm)],
        final_estimator=LogisticRegression(max_iter=1000, random_state=42),
        cv=5,
        n_jobs=-1,
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(IN_PATH)

    df = add_sector_relative_features(df)
    extended_features = FEATURE_COLS + ["Market_Adjusted_Return", "Return_Consistency"]

    X_raw = df[extended_features].values
    y_labels = df["Sector"].values
    groups = df["Ticker"].values
    labels = sorted(df["Sector"].unique())
    label_to_idx = {l: i for i, l in enumerate(labels)}
    y = np.array([label_to_idx[l] for l in y_labels])

    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    tuned = load_tuned_params()
    model = build_stacking_model(tuned)

    print("[info] Model: Stacking Ensemble (RF + XGBoost + SVM -> Logistic Regression)")
    print(f"[info] Evaluation: GroupKFold ({N_SPLITS}-fold, unseen-stock predictions)\n")

    cv = GroupKFold(n_splits=N_SPLITS)
    y_pred = cross_val_predict(model, X, y, cv=cv, groups=groups)
    y_proba = cross_val_predict(model, X, y, cv=cv, groups=groups, method="predict_proba")

    df["Predicted_Sector"] = [labels[i] for i in y_pred]
    df["Prediction_Confidence"] = y_proba.max(axis=1)
    df["Correct"] = df["Sector"] == df["Predicted_Sector"]

    # --- Per-ticker summary ---
    summary_rows = []
    for ticker, group_df in df.groupby("Ticker"):
        official_sector = group_df["Sector"].iloc[0]
        n_snapshots = len(group_df)
        n_correct = group_df["Correct"].sum()
        acc = n_correct / n_snapshots

        pred_counts = group_df["Predicted_Sector"].value_counts(normalize=True)
        top_other = pred_counts.drop(official_sector, errors="ignore")
        if len(top_other) > 0:
            drift_sector = top_other.idxmax()
            drift_frac = top_other.max()
        else:
            drift_sector = None
            drift_frac = 0.0

        is_drift_candidate = drift_frac >= DRIFT_THRESHOLD

        summary_rows.append({
            "Ticker": ticker,
            "Official_Sector": official_sector,
            "Snapshots": n_snapshots,
            "Model_Accuracy": round(acc, 2),
            "Most_Common_Misclassification": drift_sector,
            "Fraction_Predicted_As_That_Sector": round(drift_frac, 2),
            "Drift_Candidate": is_drift_candidate,
        })

    summary_df = pd.DataFrame(summary_rows).sort_values(
        "Fraction_Predicted_As_That_Sector", ascending=False
    )
    summary_df.to_csv(CSV_OUT, index=False)

    drift_candidates = summary_df[summary_df["Drift_Candidate"]]

    # --- Readable text report ---
    lines = []
    lines.append("=" * 70)
    lines.append("SECTOR DRIFT / ANOMALY DETECTION REPORT")
    lines.append("=" * 70)
    lines.append(f"Model: Stacking Ensemble (RF+XGBoost+SVM->LogReg) | Evaluation: GroupKFold ({N_SPLITS}-fold, unseen-stock predictions)")
    lines.append(f"Overall accuracy: {(df['Correct'].mean()):.1%}")
    lines.append("")
    lines.append(f"Drift threshold: a stock is flagged if >= {int(DRIFT_THRESHOLD*100)}% of its")
    lines.append("snapshots are predicted as a sector OTHER than its official GICS label.")
    lines.append("")
    lines.append("-" * 70)
    lines.append(f"FLAGGED DRIFT CANDIDATES ({len(drift_candidates)} stocks)")
    lines.append("-" * 70)

    if len(drift_candidates) == 0:
        lines.append("No stocks crossed the drift threshold.")
    else:
        for _, row in drift_candidates.iterrows():
            lines.append(
                f"  {row['Ticker']:6s} | Official: {row['Official_Sector']:12s} "
                f"-> Behaves like: {row['Most_Common_Misclassification']:12s} "
                f"({row['Fraction_Predicted_As_That_Sector']:.0%} of snapshots)"
            )

    lines.append("")
    lines.append("-" * 70)
    lines.append("INTERPRETATION")
    lines.append("-" * 70)
    lines.append(
        "These stocks are officially classified under one GICS sector, but their\n"
        "actual price/volume/correlation behavior consistently resembles a\n"
        "different sector. This is exactly the kind of early-warning signal\n"
        "described in the project proposal: detecting business-model shifts\n"
        "or changing risk profiles directly from market data, without waiting\n"
        "for an official reclassification."
    )
    lines.append("=" * 70)

    report_text = "\n".join(lines)
    with open(TXT_OUT, "w") as f:
        f.write(report_text)

    print(report_text)
    print(f"\nSaved: {CSV_OUT}")
    print(f"Saved: {TXT_OUT}")


if __name__ == "__main__":
    main()
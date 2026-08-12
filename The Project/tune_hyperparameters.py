"""
Step 4b: Hyperparameter Tuning (GroupKFold-safe)
----------------------------------------------------
train.py mein models default/manual parameters ke saath the. Yeh script
un teeno models (XGBoost, SVM, Random_Forest) ke best hyperparameters
DHOONDTA hai -- RandomizedSearchCV use karke.

IMPORTANT: Tuning bhi GroupKFold ke against hoti hai (StratifiedKFold ke
nahi) -- warna tumhare "best" params sirf overfitting ko exploit karenge
StratifiedKFold ke data-leakage se, aur asal (unseen-stock) performance
kharab ho sakti hai. Yeh sabse common mistake hai jab log CV tune karte
hain time-series/grouped data pe.

Output: outputs/best_hyperparams.json
        -- train.py isko automatically load kar lega agla run mein
           (agar file exist karti hai), warna apne defaults use karega.

Run:
    python tune_hyperparameters.py

Note: Yeh thoda time le sakta hai (RandomizedSearchCV har model ke liye
      ~30 combinations x 5 folds = 150 fits karta hai). 5-10 minute normal hai.
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

IN_PATH = "data/features_timewindowed.csv"
OUT_PATH = "outputs/best_hyperparams.json"

FEATURE_COLS = [
    "Volatility_20d", "Avg_Return_20d", "Momentum_20d", "Volume_Trend",
    "RSI", "MACD_Hist", "Sharpe_Ratio", "Max_Drawdown", "Skewness", "Dist_from_50MA", "Beta",
    "Corr_XLK", "Corr_XLF", "Corr_XLV", "Corr_XLE", "Corr_XLY",
    "ATR_14", "BB_Width", "ADX_14", "Vol_Price_Corr",
    "Corr_SectorPeers", "Rank_Vol_In_Sector",
    "Momentum_vs_SectorPeers", "Volatility_vs_SectorPeers",
]
N_SPLITS = 5
N_ITER = 70       # kitne random param combinations try karne hain (per model)
RANDOM_STATE = 42


def tune_model(name, model, param_dist, X, y, groups):
    print(f"\n{'='*60}")
    print(f"Tuning {name} ...")
    print(f"{'='*60}")

    # GroupKFold splits ko precompute karke pass karo -- taake tuning
    # bhi "unseen stock" ke against ho, StratifiedKFold ke against nahi.
    cv_splits = list(GroupKFold(n_splits=N_SPLITS).split(X, y, groups))

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=N_ITER,
        cv=cv_splits,
        scoring="accuracy",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X, y)

    print(f"\nBest {name} GroupKFold accuracy: {search.best_score_:.1%}")
    print(f"Best params: {search.best_params_}")
    return search.best_params_, search.best_score_


def main():
    df = pd.read_csv(IN_PATH)
    X_raw = df[FEATURE_COLS].values
    y_labels = df["Sector"].values
    groups = df["Ticker"].values
    labels = sorted(df["Sector"].unique())
    y = np.array([labels.index(l) for l in y_labels])

    X = StandardScaler().fit_transform(X_raw)

    results = {}

    # --- XGBoost ---
    xgb_params = {
        "n_estimators": randint(150, 500),
        "max_depth": randint(3, 10),
        "learning_rate": uniform(0.01, 0.25),
        "subsample": uniform(0.6, 0.4),          # 0.6-1.0
        "colsample_bytree": uniform(0.5, 0.5),   # 0.5-1.0
        "min_child_weight": randint(1, 8),
        "gamma": uniform(0, 0.5),
    }
    xgb = XGBClassifier(eval_metric="mlogloss", random_state=RANDOM_STATE)
    best_params, best_score = tune_model("XGBoost", xgb, xgb_params, X, y, groups)
    results["XGBoost"] = {"params": best_params, "groupkfold_accuracy": best_score}

    # --- SVM ---
    svm_params = {
        "C": uniform(0.1, 50),
        "gamma": uniform(0.001, 0.5),
        "kernel": ["rbf"],
    }
    svm = SVC(random_state=RANDOM_STATE)
    best_params, best_score = tune_model("SVM", svm, svm_params, X, y, groups)
    results["SVM"] = {"params": best_params, "groupkfold_accuracy": best_score}

    # --- Random Forest ---
    rf_params = {
        "n_estimators": randint(150, 600),
        "max_depth": randint(5, 25),
        "min_samples_leaf": randint(1, 8),
        "min_samples_split": randint(2, 12),
        "max_features": ["sqrt", "log2", None],
    }
    rf = RandomForestClassifier(random_state=RANDOM_STATE)
    best_params, best_score = tune_model("Random_Forest", rf, rf_params, X, y, groups)
    results["Random_Forest"] = {"params": best_params, "groupkfold_accuracy": best_score}

    # --- Save ---
    os.makedirs("outputs", exist_ok=True)
    # numpy int64/float64 ko native python types mein convert karo (JSON ke liye)
    clean_results = {}
    for model_name, info in results.items():
        clean_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in info["params"].items()}
        clean_results[model_name] = {
            "params": clean_params,
            "groupkfold_accuracy": float(info["groupkfold_accuracy"]),
        }

    with open(OUT_PATH, "w") as f:
        json.dump(clean_results, f, indent=2)

    print("\n" + "=" * 60)
    print("TUNING SUMMARY (GroupKFold accuracy, tuned)")
    print("=" * 60)
    for model_name, info in clean_results.items():
        print(f"  {model_name:<15} {info['groupkfold_accuracy']:.1%}")
    print(f"\nSaved best params to: {OUT_PATH}")
    print("Ab train.py chalao -- yeh automatically inhi tuned params ko use karega.")


if __name__ == "__main__":
    main()
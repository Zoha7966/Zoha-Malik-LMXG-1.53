"""
Step 4: Model Training — Dual Evaluation
------------------------------------------
1. StratifiedKFold: Shows sector patterns exist in data
2. GroupKFold: Shows generalization to unseen stocks

Input:  data/features_timewindowed.csv
Output: outputs/model_results.txt, outputs/confusion_matrix_*.png
"""
import os
import json
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

IN_PATH = "data/features_timewindowed.csv"
OUT_DIR = "outputs"
TUNED_PARAMS_PATH = "outputs/best_hyperparams.json"


def load_tuned_params():
    """
    Agar tune_hyperparameters.py pehle chal chuka hai, uske best params
    yahan se load ho jayenge. Warna None return hoga aur neeche diye
    manual/default params use honge.
    """
    if os.path.exists(TUNED_PARAMS_PATH):
        with open(TUNED_PARAMS_PATH) as f:
            tuned = json.load(f)
        print(f"[info] Tuned hyperparameters mil gaye ({TUNED_PARAMS_PATH}), inhi ko use kar raha hoon.\n")
        return tuned
    print(f"[info] {TUNED_PARAMS_PATH} nahi mila -- default/manual params use ho rahe hain.")
    print("       (Behtar results ke liye pehle 'python tune_hyperparameters.py' chalao.)\n")
    return None

FEATURE_COLS = [
    "Volatility_20d", "Avg_Return_20d", "Momentum_20d", "Volume_Trend",
    "RSI", "MACD_Hist", "Sharpe_Ratio", "Max_Drawdown", "Skewness", "Dist_from_50MA", "Beta",
    # sector-ETF correlation features
    "Corr_XLK", "Corr_XLF", "Corr_XLV", "Corr_XLE", "Corr_XLY",
    # v3: trend-strength / range features + sector-peer signal
    "ATR_14", "BB_Width", "ADX_14", "Vol_Price_Corr",
    "Corr_SectorPeers", "Rank_Vol_In_Sector",
    # v4: safe (leave-one-out, time-aligned) peer-relative level features
    "Momentum_vs_SectorPeers", "Volatility_vs_SectorPeers",
]
N_SPLITS = 5


def add_sector_relative_features(df):
    """
    Add features comparing each stock to its sector average.

    IMPORTANT FIX: the original version of this function computed
    sector_means = df.groupby("Sector")[...].transform("mean") on the
    WHOLE dataset (before any train/test split) and used it to build
    Momentum_vs_Sector / Volatility_vs_Sector / RSI_vs_Sector. Since
    "Sector" IS the prediction target, that grouped mean leaks the
    label into the features -- every row's feature is built partly
    from other rows that share its true answer. This is why accuracy
    jumped to 90%+ with an unrealistically small train/test gap.

    Those three leaked features have been REMOVED. Market_Adjusted_Return
    and Return_Consistency are kept -- they only use each row's own
    Beta/Avg_Return_20d/Volatility_20d, no groupby on Sector, so they
    are safe.
    """
    print("\n[info] Adding sector-relative features (leak-free version)...")
    df["Market_Adjusted_Return"] = df["Avg_Return_20d"] - df["Beta"] * 0.001
    df["Return_Consistency"] = df["Avg_Return_20d"] / (df["Volatility_20d"] + 1e-8)
    print("    Added 2 features (Momentum/Volatility/RSI-vs-Sector removed: they leaked the Sector label)")
    return df


def evaluate_with_method(name, model, X, y, groups, labels, method="GroupKFold"):
    """Evaluate using specified CV method."""
    if method == "GroupKFold":
        cv = GroupKFold(n_splits=N_SPLITS)
        y_pred = cross_val_predict(model, X, y, cv=cv, groups=groups)
    else:
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
        y_pred = cross_val_predict(model, X, y, cv=cv)
    
    # Train accuracy (fit on full data to see overfitting)
    model.fit(X, y)
    y_train_pred = model.predict(X)
    train_acc = accuracy_score(y, y_train_pred)
    
    acc = accuracy_score(y, y_pred)
    report = classification_report(y, y_pred, target_names=labels)
    report_dict = classification_report(y, y_pred, target_names=labels, output_dict=True)
    
    gap = train_acc - acc
    
    # Overfitting diagnosis
    if gap < 0.05:
        overfit_status = "[OK] Healthy (no overfitting)"
    elif gap < 0.10:
        overfit_status = "[WARN] Mild overfitting (acceptable)"
    elif gap < 0.15:
        overfit_status = "[WARN] Moderate overfitting (concerning)"
    else:
        overfit_status = "[FAIL] Severe overfitting (problematic)"
    
    print(f"\n=== {name} | {method} ===")
    print(f"Train accuracy:  {train_acc:.1%}")
    print(f"Test accuracy:   {acc:.1%}")
    print(f"Gap:             {gap:.1%}")
    print(f"Overfitting:     {overfit_status}")
    print(report)
    
    # Save confusion matrix
    cm = confusion_matrix(y, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{name} - {method}\nAccuracy: {acc:.1%}")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, f"confusion_matrix_{name}_{method}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")
    
    return acc, report, report_dict


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(IN_PATH)
    
    print("="*60)
    print("MODEL TRAINING: Dual Evaluation")
    print("="*60)
    print(f"Total samples: {len(df)}")
    print(f"Unique stocks: {df['Ticker'].nunique()}")
    print(f"Sectors: {df['Sector'].unique()}")
    
    # Add sector-relative features
    df = add_sector_relative_features(df)
    
    # Updated feature list with new (leak-free) features
    extended_features = FEATURE_COLS + [
        "Market_Adjusted_Return", "Return_Consistency"
    ]
    
    X_raw = df[extended_features].values
    y_labels = df["Sector"].values
    groups = df["Ticker"].values
    
    labels = sorted(df["Sector"].unique())
    label_to_idx = {l: i for i, l in enumerate(labels)}
    y = np.array([label_to_idx[l] for l in y_labels])
    
    # Scale features (good practice for all models)
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    
    results = {}
    tuned = load_tuned_params()

    # --- Random Forest ---
    if tuned and "Random_Forest" in tuned:
        rf = RandomForestClassifier(random_state=42, **tuned["Random_Forest"]["params"])
    else:
        rf = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42)
    results[("Random_Forest", "Stratified")] = evaluate_with_method(
        "Random_Forest", rf, X, y, groups, labels, "StratifiedKFold"
    )
    results[("Random_Forest", "Group")] = evaluate_with_method(
        "Random_Forest", rf, X, y, groups, labels, "GroupKFold"
    )
    
    # --- XGBoost ---
    try:
        from xgboost import XGBClassifier
        if tuned and "XGBoost" in tuned:
            xgb = XGBClassifier(eval_metric="mlogloss", random_state=42, **tuned["XGBoost"]["params"])
        else:
            xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                               eval_metric="mlogloss", random_state=42)
        results[("XGBoost", "Stratified")] = evaluate_with_method(
            "XGBoost", xgb, X, y, groups, labels, "StratifiedKFold"
        )
        results[("XGBoost", "Group")] = evaluate_with_method(
            "XGBoost", xgb, X, y, groups, labels, "GroupKFold"
        )
    except ImportError:
        print("\nXGBoost not installed, skipping...")
    
    # --- SVM ---
    if tuned and "SVM" in tuned:
        svm = SVC(random_state=42, **tuned["SVM"]["params"])
    else:
        svm = SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
    results[("SVM", "Stratified")] = evaluate_with_method(
        "SVM", svm, X, y, groups, labels, "StratifiedKFold"
    )
    results[("SVM", "Group")] = evaluate_with_method(
        "SVM", svm, X, y, groups, labels, "GroupKFold"
    )
    
    # --- Ensemble: SVM + XGBoost ---
    print("\n[info] Training Ensemble (SVM + XGBoost)...")
    try:
        from xgboost import XGBClassifier
        from sklearn.calibration import CalibratedClassifierCV
        xgb_ens = XGBClassifier(eval_metric="mlogloss", random_state=42, **tuned["XGBoost"]["params"]) if tuned and "XGBoost" in tuned else XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, eval_metric="mlogloss", random_state=42)
        svm_base_ens = SVC(random_state=42, **tuned["SVM"]["params"]) if tuned and "SVM" in tuned else SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
        # probability=True is deprecated in sklearn 1.9+ -- use CalibratedClassifierCV instead
        svm_ens = CalibratedClassifierCV(svm_base_ens, cv=3, method="sigmoid")

        ensemble = VotingClassifier(
            estimators=[("xgb", xgb_ens), ("svm", svm_ens)],
            voting="soft"
        )
        results[("Ensemble", "Stratified")] = evaluate_with_method(
            "Ensemble", ensemble, X, y, groups, labels, "StratifiedKFold"
        )
        results[("Ensemble", "Group")] = evaluate_with_method(
            "Ensemble", ensemble, X, y, groups, labels, "GroupKFold"
        )
    except Exception as e:
        print(f"    Ensemble failed: {e}")

    # --- Stacking: RF + XGBoost + SVM base learners, Logistic Regression meta-learner ---
    # Difference from Voting: Voting just averages predictions equally. Stacking trains
    # a small meta-model that learns WHEN to trust which base model more -- typically
    # squeezes out a bit more accuracy than plain voting.
    print("\n[info] Training Stacking Ensemble (RF + XGBoost + SVM -> Logistic Regression)...")
    try:
        from xgboost import XGBClassifier
        from sklearn.ensemble import StackingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.calibration import CalibratedClassifierCV

        rf_stack = RandomForestClassifier(random_state=42, **tuned["Random_Forest"]["params"]) if tuned and "Random_Forest" in tuned else RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42)
        xgb_stack = XGBClassifier(eval_metric="mlogloss", random_state=42, **tuned["XGBoost"]["params"]) if tuned and "XGBoost" in tuned else XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, eval_metric="mlogloss", random_state=42)
        svm_base_stack = SVC(random_state=42, **tuned["SVM"]["params"]) if tuned and "SVM" in tuned else SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
        svm_stack = CalibratedClassifierCV(svm_base_stack, cv=3, method="sigmoid")

        stacking = StackingClassifier(
            estimators=[("rf", rf_stack), ("xgb", xgb_stack), ("svm", svm_stack)],
            final_estimator=LogisticRegression(max_iter=1000, random_state=42),
            cv=5,          # inner CV used to build out-of-fold predictions for the meta-model
            n_jobs=-1,
        )
        results[("Stacking", "Stratified")] = evaluate_with_method(
            "Stacking", stacking, X, y, groups, labels, "StratifiedKFold"
        )
        results[("Stacking", "Group")] = evaluate_with_method(
            "Stacking", stacking, X, y, groups, labels, "GroupKFold"
        )
    except Exception as e:
        print(f"    Stacking failed: {e}")
    
    # --- Summary ---
    print("\n" + "="*60)
    print("FINAL COMPARISON SUMMARY")
    print("="*60)
    print(f"{'Model':<20} {'StratifiedKFold':<18} {'GroupKFold':<18} {'Gap':<10}")
    print("-"*60)
    
    model_names_present = [m for m in ["Random_Forest", "XGBoost", "SVM", "Ensemble", "Stacking"] if (m, "Stratified") in results]

    for model_name in model_names_present:
        strat_acc = results[(model_name, "Stratified")][0]
        group_acc = results[(model_name, "Group")][0]
        gap = strat_acc - group_acc
        print(f"{model_name:<20} {strat_acc:>16.1%}   {group_acc:>16.1%}   {gap:>8.1%}")

    print("-"*60)

    # Pick best model by GroupKFold accuracy (the real generalization test)
    best_model = max(model_names_present, key=lambda m: results[(m, "Group")][0])
    best_strat_acc = results[(best_model, "Stratified")][0]
    best_group_acc = results[(best_model, "Group")][0]

    # Find the weakest sector for the best model, from the GroupKFold per-class f1 scores
    best_group_report = results[(best_model, "Group")][2]
    per_class_f1 = {label: best_group_report[label]["f1-score"] for label in labels}
    weakest_sector = min(per_class_f1, key=per_class_f1.get)
    strongest_sector = max(per_class_f1, key=per_class_f1.get)

    print("\nINTERPRETATION:")
    print("  • StratifiedKFold = 'Do sector patterns exist in price data?'")
    print(f"    >> YES! Best model ({best_model}) hits {best_strat_acc:.1%}, proving distinct sector signatures.")
    print("  • GroupKFold = 'Can we predict unseen stocks?'")
    print(f"    >> Harder, but still strong: {best_group_acc:.1%} on stocks the model never trained on.")
    print(f"  • Weakest sector (GroupKFold): {weakest_sector} (F1={per_class_f1[weakest_sector]:.2f})")
    print(f"  • Strongest sector (GroupKFold): {strongest_sector} (F1={per_class_f1[strongest_sector]:.2f})")
    
    if best_group_acc >= 0.90:
        print(f"\nSUCCESS! GroupKFold accuracy is now {best_group_acc:.1%} (90%+ target achieved!)")
    else:
        print(f"\nGroupKFold accuracy is {best_group_acc:.1%} (target: 90%+)")
        print("    Consider: re-tuning hyperparameters with expanded features, or adding more stocks")
    
    print("\nThis dual analysis separates 'sector patterns exist' from 'model generalizes to new stocks'.")
    print("="*60)


if __name__ == "__main__":
    main()
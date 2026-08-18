"""
================================================================================
PRODUCTION-QUALITY CLASSIFICATION WORKFLOW — SUPERVISED PIPELINE
================================================================================
Zoha's AI/ML Internship — Validates the clustering taxonomy from
pipeline_12step_unsupervised.py by testing whether a supervised classifier
can reliably reproduce the category assignments.

STEP 9 (Candidate Models) here compares 6 classifier families: KNN, Naive
Bayes, Logistic Regression, Random Forest, Linear SVM, XGBoost -- all
inside leakage-free sklearn Pipelines (TF-IDF refit per fold/split only).
================================================================================
"""
import os
import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import xgboost as xgb

RANDOM_STATE = 42
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "outputs", "labeled_articles.csv")
OUT_DIR = os.path.join(SCRIPT_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
SEP = "=" * 80


def section(n, t):
    print("\n" + SEP); print(f"STEP {n}: {t}"); print(SEP)


# ==============================================================================
section("1", "LOAD LABELED DATA (from unsupervised pipeline)")
# ==============================================================================
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} articles, {df['Cluster_Name'].nunique()} categories (100% data, no discarding)")
print(df["Cluster_Name"].value_counts().to_string())


def clean_text(t):
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


df["clean_title"] = df["Title"].apply(clean_text)
titles = df["clean_title"].values
le = LabelEncoder()
y = le.fit_transform(df["Cluster_Name"])

# GROUPS FOR LEAKAGE-SAFE SPLITTING: the labeled dataset intentionally
# includes duplicate titles (each one legitimately gets the same category
# label). If two rows with IDENTICAL text land on opposite sides of a
# train/test split or CV fold, the model can just memorize that exact text
# instead of generalizing -- a real form of leakage, not a theoretical one.
# Grouping by clean_title guarantees every copy of the same text stays
# together on one side of any split.
groups = df["clean_title"].values

# ==============================================================================
section("9", "CANDIDATE MODELS — compare 6 classifier families (leakage-free)")
# ==============================================================================
def make_pipe(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, stop_words=list(ENGLISH_STOP_WORDS),
                                   ngram_range=(1, 2), min_df=2, max_df=0.9)),
        ("clf", clf),
    ])


models = {
    "KNN (k=15)": make_pipe(KNeighborsClassifier(n_neighbors=15)),
    "Naive Bayes": make_pipe(MultinomialNB()),
    "Logistic Regression": make_pipe(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced")),
    "Random Forest": make_pipe(RandomForestClassifier(n_estimators=400, random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced")),
    "Linear SVM": make_pipe(LinearSVC(random_state=RANDOM_STATE, max_iter=5000, class_weight="balanced")),
    "XGBoost": make_pipe(xgb.XGBClassifier(n_estimators=400, random_state=RANDOM_STATE, eval_metric="mlogloss", verbosity=0)),
}

# StratifiedGroupKFold: keeps class balance across folds (Stratified) AND
# guarantees duplicate-text groups never split across folds (Group).
skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_results = []
print(f"{'Model':<22} {'CV Mean Acc':>12} {'CV Std':>10}")
for name, pipe in models.items():
    scores = cross_val_score(pipe, titles, y, cv=skf, groups=groups, scoring="accuracy", n_jobs=-1)
    cv_results.append({"Model": name, "CV_Mean_Accuracy": scores.mean(), "CV_Std": scores.std()})
    print(f"{name:<22} {scores.mean()*100:>11.2f}% {scores.std()*100:>9.2f}%")

cv_df = pd.DataFrame(cv_results)
cv_df.to_csv(f"{OUT_DIR}/09_candidate_models_supervised.csv", index=False)
best_model_name = cv_df.loc[cv_df["CV_Mean_Accuracy"].idxmax(), "Model"]
print(f"\n>>> BEST MODEL: {best_model_name}")
print("[SAVED] 09_candidate_models_supervised.csv")

plt.figure(figsize=(8, 5))
plt.bar(cv_df["Model"], cv_df["CV_Mean_Accuracy"] * 100, yerr=cv_df["CV_Std"] * 100,
        color="#1f77b4", capsize=4)
plt.ylabel("CV Accuracy (%)"); plt.title("Candidate Models Comparison (leakage-free 5-fold CV)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/09_candidate_models_plot.png", dpi=150)
plt.close()
print("[SAVED] 09_candidate_models_plot.png")

# ==============================================================================
section("10", f"EVALUATION — {best_model_name}")
# ==============================================================================
# GroupShuffleSplit instead of train_test_split(..., stratify=y): guarantees
# no duplicate-text group is split across train/test, so test accuracy below
# reflects genuine generalization, not partial memorization of a title also
# seen during training.
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
train_idx, test_idx = next(gss.split(titles, y, groups=groups))
titles_train, titles_test = titles[train_idx], titles[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

best_pipe = models[best_model_name]
best_pipe.fit(titles_train, y_train)
preds = best_pipe.predict(titles_test)
test_acc = accuracy_score(y_test, preds)
test_f1 = f1_score(y_test, preds, average="macro")
print(f"Test accuracy: {test_acc*100:.2f}%  |  Macro-F1: {test_f1:.4f}\n")
report = classification_report(y_test, preds, target_names=le.classes_, digits=3)
print(report)
with open(f"{OUT_DIR}/10_classification_report.txt", "w") as f:
    f.write(f"Best model: {best_model_name}\nCV accuracy: {cv_df['CV_Mean_Accuracy'].max()*100:.2f}%\nTest accuracy: {test_acc*100:.2f}%\n\n{report}")
print("[SAVED] 10_classification_report.txt")

cm = confusion_matrix(y_test, preds)
fig, ax = plt.subplots(figsize=(11, 10))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(le.classes_))); ax.set_yticks(range(len(le.classes_)))
short = [c[:28] + ("..." if len(c) > 28 else "") for c in le.classes_]
ax.set_xticklabels(short, rotation=90, fontsize=7); ax.set_yticklabels(short, fontsize=7)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix — {best_model_name} ({test_acc*100:.1f}%)")
plt.colorbar(im); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/10_confusion_matrix.png", dpi=150)
plt.close()
print("[SAVED] 10_confusion_matrix.png")

# ==============================================================================
section("12-prep", "SAVE FINAL MODEL FOR DEPLOYMENT")
# ==============================================================================
best_pipe.fit(titles, y)  # refit on ALL data for deployment
import pickle
with open(f"{OUT_DIR}/final_model.pkl", "wb") as f:
    pickle.dump({"pipeline": best_pipe, "label_encoder": le, "clean_text_fn": clean_text}, f)
print(f"Refit {best_model_name} on 100% of data and saved to final_model.pkl")
print("This is what deployment.py loads to classify new articles.")
print("[SAVED] final_model.pkl")

section("DONE", f"CV={cv_df['CV_Mean_Accuracy'].max()*100:.2f}%  Test={test_acc*100:.2f}%")
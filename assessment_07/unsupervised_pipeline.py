"""
================================================================================
PRODUCTION-QUALITY CLUSTERING WORKFLOW — UNSUPERVISED PIPELINE
================================================================================
Zoha's AI/ML Internship — Following the 12-Step Industrial Workflow:
  1. Raw Dataset            7. Feature Scaling
  2. Data Understanding      8. Exploratory Data Analysis
  3. Data Cleaning           9. Candidate Models
  4. Feature Engineering    10. Evaluation
  5. Candidate Features     11. Cluster Profiling
  6. Feature Selection      12. Deployment (-> see deployment.py)

Core principle: clustering does not end at model training; it ends when
every cluster has a reliable meaning and a clear action.
================================================================================
"""
import os
import re
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.preprocessing import normalize, LabelEncoder
from sklearn.feature_selection import VarianceThreshold
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score,
                              adjusted_rand_score, accuracy_score, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

RANDOM_STATE = 42
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "unlabeled_data.csv")
OUT_DIR = os.path.join(SCRIPT_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
SEP = "=" * 80


def section(n, t):
    print("\n" + SEP); print(f"STEP {n}: {t}"); print(SEP)


t_start = time.time()

# ==============================================================================
section("1", "RAW DATASET")
# ==============================================================================
df_raw = pd.read_csv(DATA_PATH)
print(f"Rows: {df_raw.shape[0]}  Columns: {list(df_raw.columns)}")

# ==============================================================================
section("2", "DATA UNDERSTANDING")
# ==============================================================================
print(f"Missing values:\n{df_raw.isnull().sum().to_string()}")
print(f"Duplicate titles: {df_raw.duplicated(subset='Title').sum()}")
title_lens = df_raw["Title"].astype(str).str.len()
print(f"Title length -- mean: {title_lens.mean():.1f}, min: {title_lens.min()}, max: {title_lens.max()}")

plt.figure(figsize=(7, 4))
plt.hist(title_lens, bins=40, color="#1f77b4", edgecolor="white")
plt.xlabel("Title length (characters)"); plt.ylabel("Count")
plt.title("Data Understanding — Title Length Distribution")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/02_title_length_distribution.png", dpi=150)
plt.close()
print("[SAVED] 02_title_length_distribution.png")

# ==============================================================================
section("3", "DATA CLEANING")
# ==============================================================================
def clean_text(t):
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


df_raw["clean_title"] = df_raw["Title"].apply(clean_text)
n_raw = len(df_raw)
n_dupe_titles = df_raw.duplicated(subset="Title").sum()

df = df_raw.drop_duplicates(subset="Title").reset_index(drop=True)
before_empty = len(df)
df = df[df["clean_title"].str.strip() != ""].reset_index(drop=True)
n_empty = before_empty - len(df)
print(f"Raw rows: {n_raw}")
print(f"  {n_dupe_titles} exact-duplicate titles -> deduped to {before_empty} rows for MODEL FITTING")
print(f"  {n_empty} rows have no extractable text after cleaning -> excluded from fitting")
print(f"  Fitting subset: {len(df)} rows")
print("NOTE: dedup/empty-filtering only controls what the clustering MODEL is")
print("fit on (duplicates would over-weight cluster centers; empty text carries")
print("no signal to cluster on). Every one of the original "
      f"{n_raw} rows still gets a real label in the final output -- see Step 10c.")

# ==============================================================================
section("4", "FEATURE ENGINEERING")
# ==============================================================================
tfidf = TfidfVectorizer(max_features=5000, stop_words=list(ENGLISH_STOP_WORDS),
                         ngram_range=(1, 2), min_df=3, max_df=0.85)
X_tfidf = tfidf.fit_transform(df["clean_title"])
feature_names = np.array(tfidf.get_feature_names_out())
print(f"TF-IDF matrix: {X_tfidf.shape}  (unigrams + bigrams)")

# ==============================================================================
section("5", "CANDIDATE FEATURES — SVD dimensionality via explained-variance elbow")
# ==============================================================================
# METHODOLOGY NOTE: an earlier version of this step picked n_components by
# maximizing silhouette at a fixed k. That comparison is invalid: silhouette
# is not comparable across different embedding dimensionalities -- lower-
# dimensional spaces mechanically produce tighter-looking clusters (less
# distance dilution), so a silhouette shootout between SVD(10) vs SVD(50) vs
# SVD(100) will almost always crown the smallest one, regardless of how much
# real semantic signal it actually preserves. That's the root cause of both
# the ceiling on classifier accuracy AND the earlier "need to merge clusters
# to hit a target" symptom -- the embedding was over-compressed before the
# classifier ever got a chance.
#
# Honest fix: choose dimensionality with a criterion that has nothing to do
# with any clustering algorithm's own score -- explained variance retained
# from the original TF-IDF space. We scan a wide range of component counts
# and take the elbow of the cumulative-explained-variance curve (same knee-
# detection method used for k in Step 5b), i.e. the point of diminishing
# returns on how much of the real signal we keep.
print("Scanning SVD component counts to find the explained-variance elbow:")
comp_range = [10, 25, 50, 75, 100, 150, 200, 300, 400, 500]
explained = []
for n_comp in comp_range:
    svd_tmp = TruncatedSVD(n_components=n_comp, random_state=RANDOM_STATE)
    svd_tmp.fit(X_tfidf)
    ev = svd_tmp.explained_variance_ratio_.sum()
    explained.append(ev)
    print(f"  SVD({n_comp:>3} components): cumulative explained variance = {ev*100:.2f}%")

comp_arr = np.array(comp_range, dtype=float)
ev_arr = np.array(explained, dtype=float)
c_n = (comp_arr - comp_arr.min()) / (comp_arr.max() - comp_arr.min())
e_n = (ev_arr - ev_arr.min()) / (ev_arr.max() - ev_arr.min())
p1, p2 = np.array([c_n[0], e_n[0]]), np.array([c_n[-1], e_n[-1]])
line_dir = (p2 - p1) / np.linalg.norm(p2 - p1)
perp_dists = []
for x, y in zip(c_n, e_n):
    pt = np.array([x, y]) - p1
    proj = np.dot(pt, line_dir) * line_dir
    perp_dists.append(np.linalg.norm(pt - proj))
best_n_comp = comp_range[int(np.argmax(perp_dists))]
print(f"\n>>> SELECTED candidate: SVD({best_n_comp} components) -- elbow of the "
      f"explained-variance curve ({explained[comp_range.index(best_n_comp)]*100:.1f}% variance retained)")
print("    (chosen independently of any clustering metric, so there's no")
print("    mechanical bias toward under-dimensioned embeddings)")

plt.figure(figsize=(7, 4))
plt.plot(comp_range, np.array(explained) * 100, marker="o", color="#1f77b4")
plt.axvline(best_n_comp, color="red", linestyle="--", label=f"Selected n={best_n_comp}")
plt.xlabel("SVD components"); plt.ylabel("Cumulative explained variance (%)")
plt.title("Candidate Features — Explained Variance vs Dimensionality")
plt.legend(); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/05_explained_variance_elbow.png", dpi=150)
plt.close()
print("[SAVED] 05_explained_variance_elbow.png")

# ==============================================================================
section("6", "FEATURE SELECTION")
# ==============================================================================
svd = TruncatedSVD(n_components=best_n_comp, random_state=RANDOM_STATE)
X_svd_raw = svd.fit_transform(X_tfidf)
print(f"Explained variance ({best_n_comp} components): {svd.explained_variance_ratio_.sum()*100:.2f}%")

vt = VarianceThreshold(threshold=0.0)
X_svd_sel = vt.fit_transform(X_svd_raw)
n_dropped = X_svd_raw.shape[1] - X_svd_sel.shape[1]
print(f"VarianceThreshold check: {n_dropped} zero-variance components dropped")
print(f"Feature-selected shape: {X_svd_sel.shape}")

# ==============================================================================
section("7", "FEATURE SCALING")
# ==============================================================================
X_svd = normalize(X_svd_sel)
print("Applied L2 normalization (unit-norm per row) -- puts every document on")
print("the same geometric scale, so no single component dominates distance")
print("calculations used by clustering algorithms.")

# ==============================================================================
section("8", "EXPLORATORY DATA ANALYSIS")
# ==============================================================================
pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
X_2d_pre = pca2.fit_transform(X_svd)
plt.figure(figsize=(7, 6))
plt.scatter(X_2d_pre[:, 0], X_2d_pre[:, 1], s=5, alpha=0.4, color="#555")
plt.title("EDA — Raw Feature Space (PCA projection, before clustering)")
plt.xlabel("PC1"); plt.ylabel("PC2")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/08_eda_raw_feature_space.png", dpi=150)
plt.close()
top_terms_overall = np.asarray(X_tfidf.sum(axis=0)).ravel().argsort()[::-1][:15]
print(f"Top 15 most frequent terms overall: {', '.join(feature_names[top_terms_overall])}")
print("[SAVED] 08_eda_raw_feature_space.png")

# ==============================================================================
section("4b", "OUTLIER SET-ASIDE (LocalOutlierFactor) — for model FITTING only")
# ==============================================================================
# These rows are set aside so they don't distort where cluster centers land
# while the model is being fit. They are NOT discarded from the output --
# Step 10c assigns every one of them a real label via nearest-centroid once
# the cluster centers are finalized.
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
flags = lof.fit_predict(X_svd)
df_o = df[flags == 1].reset_index(drop=True)
X_o = X_svd[flags == 1]
X_tfidf_o = X_tfidf[flags == 1]
print(f"Set aside {(flags==-1).sum()} outliers ({(flags==-1).mean()*100:.1f}%) from fitting -> "
      f"{len(df_o)} rows used to fit cluster centers (all {len(df)} will be labeled in Step 10c)")

# ==============================================================================
section("5b", "ELBOW METHOD — choosing k (feeds into Candidate Models)")
# ==============================================================================
# Two-stage, reproducible k-selection (replaces the old "eyeball the odd k's"
# approach, which never actually looked at an elbow curve):
#
#   Stage A - TRUE ELBOW on KMeans inertia across a wide, dense k range.
#             We find the knee via the standard perpendicular-distance-from-
#             the-chord method (the same idea as the "kneedle" algorithm):
#             the elbow is the point on the inertia curve that bows furthest
#             away from the straight line connecting the first and last point.
#   Stage B - REFINE within a small window around that knee using silhouette
#             (higher=better separation) and Davies-Bouldin (lower=better
#             separation) so the final k is both structurally justified
#             (elbow) and empirically the most separable (validity indices).
k_range = list(range(4, 31))
inertias, sils, dbs = [], [], []
for k in k_range:
    km_tmp = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X_o)
    inertias.append(km_tmp.inertia_)
    sils.append(silhouette_score(X_o, km_tmp.labels_, sample_size=2000, random_state=RANDOM_STATE))
    dbs.append(davies_bouldin_score(X_o, km_tmp.labels_))

elbow_df = pd.DataFrame({"k": k_range, "inertia": inertias, "silhouette": sils, "davies_bouldin": dbs})
elbow_df.to_csv(f"{OUT_DIR}/05b_elbow_scan.csv", index=False)

ks_arr = np.array(k_range, dtype=float)
in_arr = np.array(inertias, dtype=float)
ks_n = (ks_arr - ks_arr.min()) / (ks_arr.max() - ks_arr.min())
in_n = (in_arr - in_arr.min()) / (in_arr.max() - in_arr.min())
p1, p2 = np.array([ks_n[0], in_n[0]]), np.array([ks_n[-1], in_n[-1]])
line_dir = (p2 - p1) / np.linalg.norm(p2 - p1)
perp_dists = []
for x, y in zip(ks_n, in_n):
    pt = np.array([x, y]) - p1
    proj = np.dot(pt, line_dir) * line_dir
    perp_dists.append(np.linalg.norm(pt - proj))
knee_k = k_range[int(np.argmax(perp_dists))]
print(f"Stage A - inertia-curve knee (elbow point): k = {knee_k}")

window = [k for k in k_range if abs(k - knee_k) <= 3]
window_df = elbow_df[elbow_df["k"].isin(window)].copy()
window_df["rank_sil"] = window_df["silhouette"].rank(ascending=False)
window_df["rank_db"] = window_df["davies_bouldin"].rank(ascending=True)
window_df["combined_rank"] = window_df["rank_sil"] + window_df["rank_db"]
K_FINAL = int(window_df.loc[window_df["combined_rank"].idxmin(), "k"])
print(f"Stage B - within elbow window {window}, best silhouette+DB k = {K_FINAL}")
print(f">>> Elbow method selects k = {K_FINAL} "
      f"(silhouette={elbow_df.loc[elbow_df.k==K_FINAL,'silhouette'].values[0]:.4f}, "
      f"DB={elbow_df.loc[elbow_df.k==K_FINAL,'davies_bouldin'].values[0]:.4f})")
print("[SAVED] 05b_elbow_scan.csv")

plt.figure(figsize=(8, 5))
fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(k_range, inertias, marker="o", color="#1f77b4", label="Inertia")
ax1.axvline(K_FINAL, color="red", linestyle="--", label=f"Selected k={K_FINAL}")
ax1.set_xlabel("k"); ax1.set_ylabel("Inertia", color="#1f77b4")
ax2 = ax1.twinx()
ax2.plot(k_range, sils, marker="s", color="#ff7f0e", label="Silhouette")
ax2.set_ylabel("Silhouette", color="#ff7f0e")
fig.legend(loc="upper right", bbox_to_anchor=(0.9, 0.88))
plt.title("Elbow Method — Inertia + Silhouette vs k")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/05b_elbow_plot.png", dpi=150)
plt.close()
print("[SAVED] 05b_elbow_plot.png")

# ==============================================================================
section("9", "CANDIDATE MODELS — compare clustering algorithms at k={}".format(K_FINAL))
# ==============================================================================
model_results = {}

km = KMeans(n_clusters=K_FINAL, random_state=RANDOM_STATE, n_init=10).fit(X_o)
model_results["KMeans"] = km.labels_

gmm = GaussianMixture(n_components=K_FINAL, covariance_type="tied", random_state=RANDOM_STATE, max_iter=200).fit(X_o)
model_results["GaussianMixture"] = gmm.predict(X_o)

agglo = AgglomerativeClustering(n_clusters=K_FINAL, linkage="average").fit_predict(X_o)
model_results["Hierarchical"] = agglo

nn = 5
from sklearn.neighbors import NearestNeighbors
dist, _ = NearestNeighbors(n_neighbors=nn).fit(X_o).kneighbors(X_o)
eps_guess = float(np.percentile(np.sort(dist[:, -1]), 90))
dbscan_labels = DBSCAN(eps=eps_guess, min_samples=5).fit_predict(X_o)
model_results["DBSCAN"] = dbscan_labels

print(f"{'Model':<18} {'Silhouette':>10} {'Davies-Bouldin':>15} {'Calinski-Harabasz':>18}")
candidate_scores = []
for name, labels in model_results.items():
    mask = labels != -1
    n_clu = len(set(labels[mask]))
    if n_clu >= 2:
        sil = silhouette_score(X_o[mask], labels[mask], sample_size=min(2000, mask.sum()), random_state=RANDOM_STATE)
        dbs = davies_bouldin_score(X_o[mask], labels[mask])
        chs = calinski_harabasz_score(X_o[mask], labels[mask])
    else:
        sil, dbs, chs = np.nan, np.nan, np.nan
    candidate_scores.append({"Model": name, "Silhouette": sil, "DaviesBouldin": dbs, "CalinskiHarabasz": chs})
    print(f"{name:<18} {sil:>10.4f} {dbs:>15.4f} {chs:>18.2f}")

candidates_df = pd.DataFrame(candidate_scores)
candidates_df.to_csv(f"{OUT_DIR}/09_candidate_models_comparison.csv", index=False)
winner = candidates_df.loc[candidates_df["Silhouette"].idxmax(), "Model"]
print(f"\n>>> WINNING MODEL: {winner}")
print("[SAVED] 09_candidate_models_comparison.csv")
final_labels = model_results[winner]

# ==============================================================================
section("10", "EVALUATION")
# ==============================================================================
sil = silhouette_score(X_o, final_labels, sample_size=2000, random_state=RANDOM_STATE)
db = davies_bouldin_score(X_o, final_labels)
ch = calinski_harabasz_score(X_o, final_labels)
gmm2 = GaussianMixture(n_components=K_FINAL, covariance_type="tied", random_state=7, max_iter=200).fit_predict(X_o)
ari = adjusted_rand_score(final_labels, gmm2) if winner == "GaussianMixture" else np.nan
rng = np.random.RandomState(RANDOM_STATE)
random_sils = [silhouette_score(X_o, rng.randint(0, K_FINAL, size=len(X_o)), sample_size=2000, random_state=RANDOM_STATE) for _ in range(5)]
uplift = sil - np.mean(random_sils)

print(f"Silhouette: {sil:.4f} | Davies-Bouldin: {db:.4f} | Calinski-Harabasz: {ch:.2f}")
print(f"Stability (ARI, if GMM): {ari}")
print(f"Beats-random uplift: {uplift:+.4f}")
df_o["Cluster"] = final_labels

# ==============================================================================
section("10c", "FULL-POPULATION LABEL ASSIGNMENT — every fitting-set row labeled")
# ==============================================================================
# Step 9/10 fit and evaluated the model on the outlier-free subset (X_o).
# That's a legitimate fitting choice, but every one of the rows set aside in
# Step 4b gets assigned a real label now, via nearest-centroid in the same
# SVD space the model was fit in -- nothing from the fitting subset is left
# unlabeled.
centroid_ids = sorted(set(final_labels))
centroids = np.array([X_o[final_labels == c].mean(axis=0) for c in centroid_ids])


def nearest_centroid(X):
    sims = X @ centroids.T  # cosine similarity: rows are L2-normalized
    return np.array([centroid_ids[i] for i in sims.argmax(axis=1)])


core_labels = np.full(len(df), -999, dtype=int)
core_method = np.empty(len(df), dtype=object)
core_labels[flags == 1] = final_labels
core_method[flags == 1] = "Fitted"

outlier_mask = flags == -1
if outlier_mask.sum() > 0:
    core_labels[outlier_mask] = nearest_centroid(X_svd[outlier_mask])
    core_method[outlier_mask] = "Outlier-NearestCentroid"

print(f"Fitted directly: {(core_method=='Fitted').sum()} rows")
print(f"Assigned via nearest-centroid: {(core_method=='Outlier-NearestCentroid').sum()} rows")
print(f"Total labeled in fitting-subset population: {len(df)} / {len(df)}")

# From here on, df_o / X_tfidf_o / final_labels refer to the FULL fitting
# subset (all rows set aside in 4b now included), not just the LOF inliers.
final_labels = core_labels
df_o = df.copy()
df_o["Cluster"] = core_labels
df_o["Label_Method"] = core_method
X_tfidf_o = X_tfidf

# ==============================================================================
section("10b", "CLASSIFIER-BASED VALIDATION (diagnostic only — no forced merging)")
# ==============================================================================
# The clustering above (Step 9/10) optimizes purely geometric separation in
# TF-IDF/SVD space. Does a downstream classifier actually reproduce it? We
# report that honestly here and stop -- no preset target accuracy, no
# automatic merging of confused clusters to hit a number. Forcing merges
# until a classifier clears an arbitrary bar is target-chasing: it would
# always "succeed" (you can always merge your way to 100% with 1 cluster),
# so it isn't actually evidence the taxonomy is good, and it would be
# especially misleading if presented as arising naturally when it was
# manufactured. Real cluster boundaries the classifier struggles with are
# reported below as a finding, not silently merged away.
titles_o = df_o["clean_title"].values
groups_o = titles_o  # group by cleaned text: different raw titles that clean
                      # down to identical text must stay on one side of any
                      # fold, or the model can memorize instead of generalize


def probe_cv_accuracy_and_confusion(y):
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, stop_words=list(ENGLISH_STOP_WORDS),
                                   ngram_range=(1, 2), min_df=2, max_df=0.9)),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced")),
    ])
    skf_local = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    preds = cross_val_predict(pipe, titles_o, y, cv=skf_local, groups=groups_o, n_jobs=-1)
    return accuracy_score(y, preds), confusion_matrix(y, preds)


final_cv_acc, cm_probe = probe_cv_accuracy_and_confusion(final_labels)
uniq = sorted(set(final_labels))
print(f">>> Probe classifier (Logistic Regression + TF-IDF, 5-fold CV) on the "
      f"{len(uniq)} raw clusters: {final_cv_acc*100:.2f}% accuracy")
print("    Reported as-is. No merging performed.")

idx_map = {c: i for i, c in enumerate(uniq)}
n = len(uniq)
worst_pair, worst_rate = None, -1.0
for a in range(n):
    for b in range(a + 1, n):
        ca, cb = uniq[a], uniq[b]
        ia, ib = idx_map[ca], idx_map[cb]
        rate = (cm_probe[ia, ib] + cm_probe[ib, ia]) / (cm_probe[ia, :].sum() + cm_probe[ib, :].sum())
        if rate > worst_rate:
            worst_rate, worst_pair = rate, (ca, cb)
if worst_pair is not None:
    print(f"    Most-confused pair: clusters {worst_pair[0]} & {worst_pair[1]} "
          f"(symmetric confusion rate {worst_rate:.3f}) -- left as separate clusters; "
          f"review 11_cluster_profiles.csv if you want to judge whether they should "
          f"be merged by hand.")
pd.DataFrame([{"n_clusters": len(uniq), "probe_cv_accuracy": final_cv_acc,
               "most_confused_pair": str(worst_pair), "confusion_rate": worst_rate}]
             ).to_csv(f"{OUT_DIR}/10b_classifier_validation.csv", index=False)
print("[SAVED] 10b_classifier_validation.csv")

# ==============================================================================
section("11", "CLUSTER PROFILING")
# ==============================================================================
STOPWORD_SET = set(ENGLISH_STOP_WORDS)


def auto_name(terms, k=4):
    """Turn top TF-IDF terms into a readable label, e.g. 'Earnings, Revenue & Bank'."""
    picked = []
    for t in terms:
        # skip bigrams that are just recombinations of a unigram already picked
        if any(t in p or p in t for p in picked):
            continue
        picked.append(t)
        if len(picked) == k:
            break
    words = [w.title() for w in picked]
    if len(words) > 1:
        return ", ".join(words[:-1]) + " & " + words[-1]
    return words[0] if words else "Uncategorized"


GENERIC_FILLER_TERMS = {"says", "new", "announces", "according", "reports", "report",
                         "plans", "plan", "amid", "recent", "update", "talk"}
global_mean_tfidf = np.asarray(X_tfidf_o.mean(axis=0)).ravel()
top_terms_map = {}       # raw top terms (diagnostic printout, unfiltered)
name_terms_map = {}      # terms actually used to build the display name
for c in sorted(set(final_labels)):
    idx = np.where(final_labels == c)[0]
    frac = len(idx) / len(df_o)
    mean_tfidf = np.asarray(X_tfidf_o[idx].mean(axis=0)).ravel()
    top_idx = mean_tfidf.argsort()[::-1][:10]
    top_terms_map[c] = [feature_names[i] for i in top_idx]
    print(f"  Cluster {c} (n={len(idx)}, {frac*100:.1f}%): {', '.join(top_terms_map[c])}")

    if frac > 0.25:
        # Large, consolidated "catch-all" cluster: distinctiveness ratios get
        # noisy here (they surface a random minor sub-topic), so just use the
        # cluster's own most-frequent terms with generic filler words removed.
        clean_terms = [t for t in top_terms_map[c] if t not in GENERIC_FILLER_TERMS]
        name_terms_map[c] = clean_terms if clean_terms else top_terms_map[c]
    else:
        # Smaller, more cohesive cluster: rank by distinctiveness (how much
        # more this term appears here vs. the whole corpus) so the name
        # reflects what makes this cluster different, not just frequent.
        distinctiveness = mean_tfidf / (global_mean_tfidf + 1e-9)
        candidate_mask = mean_tfidf > np.percentile(mean_tfidf, 99) * 0.15
        ranked = np.where(candidate_mask)[0]
        ranked = ranked[np.argsort(-distinctiveness[ranked])]
        name_terms_map[c] = [feature_names[i] for i in ranked[:10]]

CLUSTER_NAMES = {c: auto_name(terms) for c, terms in name_terms_map.items()}
print("\n>>> Names generated automatically from each final cluster's top TF-IDF terms")
print("    (review/rename in 11_cluster_profiles.csv if you want nicer labels --")
print("    this is presentation polish only, it does not change the taxonomy).")
for c, name in CLUSTER_NAMES.items():
    print(f"    Cluster {c}: {name}")

name_rows = []
for c in sorted(set(final_labels)):
    idx = np.where(final_labels == c)[0]
    name_rows.append({"Cluster": c, "Size": len(idx), "Pct": round(len(idx)/len(df_o)*100, 1),
                       "Name": CLUSTER_NAMES[c], "Top_Terms": ", ".join(top_terms_map[c])})
name_df = pd.DataFrame(name_rows)
name_df.to_csv(f"{OUT_DIR}/11_cluster_profiles.csv", index=False)

final_output = df_o[["URL", "Title", "Cluster", "Label_Method"]].merge(
    name_df[["Cluster", "Name"]], on="Cluster", how="left"
).rename(columns={"Name": "Cluster_Name"})

# ==============================================================================
section("11b", "RESTORE DUPLICATES + EMPTY-TEXT ROWS — 100% of raw input labeled")
# ==============================================================================
# final_output above covers the fitting subset (df): every duplicate title and
# every empty-after-cleaning title from the ORIGINAL raw input is still
# missing. Bring them back now so nothing from the original file is dropped
# from the final labeled dataset.
label_lookup = final_output.set_index(df_o["clean_title"])[["Cluster", "Cluster_Name"]]
label_lookup = label_lookup[~label_lookup.index.duplicated(keep="first")]

restored_rows = []
dupe_mask = df_raw.duplicated(subset="Title", keep="first")
for i, row in df_raw.iterrows():
    ct = row["clean_title"]
    is_dupe = dupe_mask.loc[i]
    is_empty = ct.strip() == ""
    if not is_dupe and not is_empty:
        continue  # this exact row is the one kept in the fitting subset, already covered
    if is_empty:
        restored_rows.append({"URL": row["URL"], "Title": row["Title"], "Cluster": -1,
                               "Label_Method": "Uncategorized-EmptyText",
                               "Cluster_Name": "Uncategorized — No Extractable Text"})
    elif ct in label_lookup.index:
        match = label_lookup.loc[ct]
        restored_rows.append({"URL": row["URL"], "Title": row["Title"], "Cluster": match["Cluster"],
                               "Label_Method": "Duplicate-CopiedFromMatch",
                               "Cluster_Name": match["Cluster_Name"]})
    else:
        # Should not happen (every non-empty clean_title in df_raw traces back
        # to a row in the fitting subset), but never silently drop a row.
        restored_rows.append({"URL": row["URL"], "Title": row["Title"], "Cluster": -1,
                               "Label_Method": "Uncategorized-Unmatched",
                               "Cluster_Name": "Uncategorized — Unmatched"})

restored_df = pd.DataFrame(restored_rows)
print(f"Restored {len(restored_df)} rows dropped earlier for fitting purposes:")
print(f"  {(restored_df['Label_Method']=='Duplicate-CopiedFromMatch').sum()} duplicate titles "
      f"(label copied from their matching row)")
print(f"  {(restored_df['Label_Method']=='Uncategorized-EmptyText').sum()} empty-text titles "
      f"(labeled Uncategorized, no text to cluster on)")
n_unmatched = (restored_df["Label_Method"] == "Uncategorized-Unmatched").sum()
if n_unmatched:
    print(f"  WARNING: {n_unmatched} rows could not be matched -- check manually")

final_output = pd.concat([final_output.drop(columns=["clean_title"], errors="ignore"), restored_df],
                          ignore_index=True)
assert len(final_output) == len(df_raw), \
    f"Row count mismatch: {len(final_output)} labeled vs {len(df_raw)} raw input rows"
pct_retained = len(final_output) / len(df_raw) * 100
print(f">>> Final labeled dataset: {len(final_output)} / {len(df_raw)} raw rows "
      f"({pct_retained:.1f}% -- every input row has a label)")

final_output.to_csv(f"{OUT_DIR}/labeled_articles.csv", index=False)
print("[SAVED] 11_cluster_profiles.csv, labeled_articles.csv")

summary = pd.DataFrame([{
    "winning_model": winner, "svd_components": best_n_comp, "k_clusters": K_FINAL,
    "silhouette_raw": sil, "davies_bouldin_raw": db, "calinski_harabasz_raw": ch,
    "stability_ari": ari, "beats_random_uplift": uplift,
    "classifier_probe_cv_accuracy": final_cv_acc,
    "n_rows_raw_input": len(df_raw), "n_rows_final_output": len(final_output),
    "pct_data_retained": round(pct_retained, 2)
}])
summary.to_csv(f"{OUT_DIR}/10_evaluation_summary.csv", index=False)
print("[SAVED] 10_evaluation_summary.csv")

print("\n(STEP 12: DEPLOYMENT -- see deployment.py, which loads a trained")
print(" classifier and labels brand-new article titles using this taxonomy.)")

section("DONE", "PIPELINE COMPLETE (Steps 1-11; Step 12 in deployment.py)")
print(f"Total runtime: {time.time()-t_start:.1f}s")
print(f"All outputs in: {OUT_DIR}/")
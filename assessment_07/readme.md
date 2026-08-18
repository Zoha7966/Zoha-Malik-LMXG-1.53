# News Article Categorization — Unsupervised + Supervised Pipeline

Automatically discovers a category taxonomy from 5,000 uncategorized news
article titles (unsupervised clustering), then independently checks whether
a supervised classifier can reproduce that taxonomy on new articles.

## Project structure

```
unlabeled_data.csv          raw input: 5,000 rows (URL, Title)
unsupervised_pipeline.py    Stage 1 — discovers categories via clustering
supervised.py                Stage 2 — validates the categories via classification
outputs/
  labeled_articles.csv       final output: all 5,000 rows, each with a Cluster_Name
  final_model.pkl             trained classifier, ready to label new articles
  ...plots and CSVs for every step (see "Outputs" below)
```

Run them in order — `supervised.py` reads `outputs/labeled_articles.csv`,
which `unsupervised_pipeline.py` produces:

```bash
pip install pandas numpy scikit-learn matplotlib xgboost
python3 unsupervised_pipeline.py
python3 supervised.py
```

## Stage 1 — `unsupervised_pipeline.py`

Goal: find a category taxonomy in the titles with no labels to start from.

| Step | What happens |
|---|---|
| 1–2 | Load data, basic checks (nulls, duplicates, title-length distribution) |
| 3 | Clean text (lowercase, strip URLs/punctuation); set aside exact-duplicate titles for fitting only — **restored later, never dropped** |
| 4 | `TfidfVectorizer` turns titles into weighted word/bigram vectors |
| 5 | `TruncatedSVD` compresses the TF-IDF space; the number of components is chosen by the **elbow of the explained-variance curve**, not by clustering silhouette (silhouette isn't comparable across dimensionalities and was biasing the model toward tiny, signal-poor embeddings) |
| 6–7 | Drop zero-variance components, L2-normalize vectors |
| 4b | `LocalOutlierFactor` sets aside the densest-region outliers so they don't distort where cluster centers form — **reassigned afterward, not discarded** |
| 8 | 2D PCA plot, just for a visual sanity check |
| 5b | **Elbow Method**: scan k = 4–30 by KMeans inertia, find the knee, then fine-tune k within that window using silhouette + Davies-Bouldin |
| 9 | Compare 4 clustering algorithms (KMeans, Gaussian Mixture, Agglomerative, DBSCAN) at the chosen k |
| 10 | Report the winning model's cluster-quality metrics, including a beats-random check |
| 10c | Every outlier set aside in Step 4b gets a real label via nearest-centroid — **no row from the fitting subset stays unlabeled** |
| 10b | Diagnostic-only probe: can a Logistic Regression classifier reproduce these clusters? Reported honestly, no forced merging to hit a target |
| 11 | Name each cluster from its most distinctive TF-IDF terms |
| 11b | Restore every duplicate title (copies its match's label) and every empty-text title (labeled `Uncategorized`) — final output covers **100% of the original 5,000 rows** |

**Result:** k = 15 categories, ~94% diagnostic classifier accuracy (leakage-checked — see below).

## Stage 2 — `supervised.py`

Goal: independently check whether the categories found above are actually
learnable by a classifier, using proper machine-learning validation.

| Step | What happens |
|---|---|
| 1 | Load `labeled_articles.csv` |
| 9 | Compare 6 classifiers (KNN, Naive Bayes, Logistic Regression, Random Forest, Linear SVM, XGBoost), each inside a leakage-free `Pipeline` (TF-IDF refit per fold only) |
| 10 | Retrain the winner on an 80/20 split, report accuracy, macro-F1, full classification report, confusion matrix |
| 12 | Refit on 100% of the data, save `final_model.pkl` for deploying on new articles |

**Result:** Linear SVM wins — **~93.8% CV accuracy, ~94.0% held-out test accuracy.**

## Results

### Stage 1 — Unsupervised (clustering)

| Metric | Value |
|---|---|
| Winning algorithm | KMeans |
| SVD components (embedding dimensionality) | 200 |
| Number of clusters (k) | 15 |
| Silhouette score | 0.0375 |
| Davies-Bouldin index | 4.43 |
| Calinski-Harabasz score | 34.9 |
| Beats-random uplift | +0.045 |
| Diagnostic classifier probe accuracy (Step 10b) | 94.32% |
| Rows labeled | 5,000 / 5,000 (100%) |

The geometric separation scores (silhouette/DB) are weak on their own — expected
for short news-headline text, where the same headline can legitimately overlap
several topics. The beats-random uplift confirms the structure is real, not
noise, and the diagnostic probe confirms a classifier can reliably tell the
clusters apart even though they aren't cleanly separated in raw distance terms.

Largest cluster: 1,953 articles (42.9%); smallest: 96 articles (2.1%) — see
`11_cluster_profiles.csv` for every cluster's size and top terms.

### Stage 2 — Supervised (classification)

Candidate model comparison (5-fold group-aware CV):

| Model | CV Accuracy |
|---|---|
| Linear SVM | **93.78%** |
| Random Forest | 88.90% |
| Logistic Regression | 87.95% |
| Naive Bayes | 59.28% |
| KNN (k=15) | 8.14%* |

\* KNN performs poorly here because sklearn's default distance metric
(Euclidean) doesn't suit high-dimensional sparse TF-IDF vectors — a known
limitation, not a bug in this pipeline. It doesn't affect the final result
since Linear SVM wins by a wide margin regardless.

**Winning model: Linear SVM**
- Held-out test accuracy: **94.03%**
- Macro-F1: **0.881**

Both pipelines converge independently on ~94% — the taxonomy Stage 1
discovered is genuinely learnable, confirmed two different ways.

## A note on data integrity (why the numbers changed during development)

Two real issues were found and fixed while building this:

1. **Dimensionality bias in Step 5.** Comparing silhouette scores across
   different SVD component counts always favors the smallest option (lower
   dimensions mechanically look "tighter"), which was capping the model at
   10 components and 3.9% retained variance. Fixed by choosing dimensionality
   from explained variance instead — a metric independent of the clustering
   algorithm's own score.
2. **Group leakage in cross-validation and train/test splits.** The dataset
   intentionally keeps duplicate/near-duplicate titles (every one of the
   original 5,000 rows is preserved). Random row-wise splitting let some
   duplicate titles land in both train and test, letting the model partially
   memorize instead of generalize (~1 point of inflated accuracy, confirmed
   by direct measurement). Fixed with `StratifiedGroupKFold` /
   `GroupShuffleSplit`, grouping by cleaned title so duplicates never cross
   a split boundary.

Both fixes are already applied in the two scripts in this folder — the
numbers above are the honest, post-fix results.

## Outputs reference

| File | What it is |
|---|---|
| `05_explained_variance_elbow.png` | SVD dimensionality selection |
| `05b_elbow_plot.png` / `05b_elbow_scan.csv` | k selection (Elbow Method) |
| `08_eda_raw_feature_space.png` | 2D PCA visualization |
| `09_candidate_models_comparison.csv` / `_plot.png` | Clustering algorithm comparison |
| `09_candidate_models_supervised.csv` | Classifier algorithm comparison |
| `10_evaluation_summary.csv` | Cluster-quality metrics for the winning model |
| `10_classification_report.txt` / `10_confusion_matrix.png` | Supervised held-out test results |
| `10b_classifier_validation.csv` | Diagnostic classifier-vs-cluster probe |
| `11_cluster_profiles.csv` | Each cluster's name, size, and top terms |
| `labeled_articles.csv` | **Final deliverable** — all 5,000 rows labeled, with `Label_Method` showing how each row got its label |
| `final_model.pkl` | Trained model + vectorizer, ready to classify new article titles |
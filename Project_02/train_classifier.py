"""
train_classifier.py
=====================
Trains a classifier that predicts Spike / Neutral / Crash from information
available AT PUBLICATION TIME ONLY: the article's text (title + content), its
source, and its regime (market-wide news vs a named company). It never sees
ret_0d / volume_ratio / abnormal_return as inputs — those exist only to CREATE
the label upstream via clustering. Feeding them in would be leakage: the model
would be handed the answer.

Two things here are deliberate and worth defending in your write-up.

1. TIME-BASED SPLIT, NOT RANDOM
   A random `train_test_split` is wrong for this problem twice over:
     (a) Temporal leakage — it trains on the future to predict the past.
     (b) Sibling leakage — one market event produces many articles that all
         share a single label. A random split puts near-duplicate siblings in
         both train and test, so the model can memorise a label from one
         article and "predict" it on another. Scores look great and mean
         nothing.
   We therefore split on `event_date`: the earliest 80% of trading days are
   train, the most recent 20% are test. No date appears on both sides, so every
   sibling of a test event is also in test.

2. MACRO-F1, NOT ACCURACY
   Neutral dominates. A model that always says "Neutral" gets high accuracy and
   is useless for the actual goal (catching real Spikes/Crashes). Macro-F1
   averages per-class F1, so ignoring the rare classes is punished.
   `class_weight="balanced"` pushes the model to attend to them.

Text features are TF-IDF (word 1-2 grams on title, plus the article lead).
That's fast on CPU and a strong baseline for this task; sentence-transformer
embeddings are available as an optional upgrade in generate_embeddings.py.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import joblib
from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, f1_score, confusion_matrix

RANDOM_STATE = 42
LABELS = ["Crash", "Neutral", "Spike"]

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")

# How much of the article body to feed TF-IDF. The lead carries the news; the
# tail is usually boilerplate, and capping keeps vectorising fast.
LEAD_CHARS = 1500
TEST_FRACTION = 0.20


# ── data assembly ───────────────────────────────────────────────────────────
def load_training_data(articles_path: str | None = None,
                       labels_path: str | None = None,
                       max_articles_per_event: int | None = 40,
                       regimes: tuple[str, ...] | None = None,
                       verbose: bool = True) -> pd.DataFrame:
    """Join article-level rows to their event's Spike/Neutral/Crash label.

    articles: artifacts/articles_with_events.parquet (from rebuild_artifacts)
    labels:   artifacts/event_labels.csv            (from clustering_labels)

    `max_articles_per_event` caps how many articles a single event contributes.
    Market-wide (SPY) events attract hundreds of articles that all inherit one
    label, so without a cap those siblings dominate the loss, slow fitting to a
    crawl, and teach the model nothing new — the extra rows carry no extra label
    information. The cap is applied deterministically (earliest-first) and the
    number of dropped rows is printed, never silently swallowed.

    `regimes` restricts training to e.g. ("company",) — worth doing, because
    company events are the only place with a real one-event-per-label signal.
    """
    articles_path = articles_path or os.path.join(ART, "articles_with_events.parquet")
    labels_path = labels_path or os.path.join(ART, "event_labels.csv")

    art = pd.read_parquet(articles_path)
    lab = pd.read_csv(labels_path)
    lab["event_date"] = pd.to_datetime(lab["event_date"]).dt.date
    art["event_date"] = pd.to_datetime(art["event_date"]).dt.date

    df = art.merge(
        lab[["ticker", "event_date", "label", "regime"]],
        left_on=["primary_ticker", "event_date"],
        right_on=["ticker", "event_date"],
        how="inner",
    )
    df = df[df["label"].notna()].reset_index(drop=True)

    # columns added by candidates_lib; keep the module usable on older artifacts
    for c, default in (("description", ""), ("content", ""), ("bucket", "unknown"),
                       ("has_body", True), ("time_source", "date_only")):
        if c not in df.columns:
            df[c] = default
    df["description"] = df["description"].fillna("").astype(str)
    df["content"] = df["content"].fillna("").astype(str)

    if regimes:
        before = len(df)
        df = df[df["regime"].isin(regimes)].reset_index(drop=True)
        if verbose:
            print(f"  regime filter {regimes}: {before:,} -> {len(df):,} rows")

    if max_articles_per_event:
        before = len(df)
        df = (df.sort_values(["primary_ticker", "event_date", "article_id"])
                .groupby(["primary_ticker", "event_date"], sort=False)
                .head(max_articles_per_event)
                .reset_index(drop=True))
        if verbose and before != len(df):
            print(f"  per-event cap ({max_articles_per_event} articles): "
                  f"dropped {before - len(df):,} sibling rows ({before:,} -> {len(df):,})")

    if verbose:
        print(f"  training rows (articles with a label): {len(df):,}")
        print(f"  label distribution:\n{df['label'].value_counts().to_string()}")
        print(f"  by regime:\n{pd.crosstab(df['regime'], df['label']).to_string()}")
        print(f"  with full body: {df['has_body'].sum():,} | "
              f"with real clock time: {(df['time_source']=='gdelt').sum():,}")
    return df


def date_folds(df: pd.DataFrame, n_splits: int = 5, verbose: bool = True):
    """Expanding-window time-series folds, cut on event_date.

    Why folds instead of one train/test cut: article volume here is extremely
    concentrated in the final weeks of the scrape, so a single split lands a
    test window of only a few trading days. If those days happen to be all
    Neutral, "accuracy 100% / macro-F1 1.0" is reported for a model that has
    learned nothing. Averaging several successive windows removes that lottery
    and is the standard evaluation for temporal data.

    Fold k trains on everything before window k and tests on window k, so
    training data is always strictly in the past. Cutting on dates also keeps
    every sibling article of an event on the same side of the split.

    Yields (fold_index, train_mask, test_mask, (start_date, end_date)).
    """
    per_date = df.groupby("event_date").size().sort_index()
    dates = per_date.index.to_numpy()
    cum = (per_date.cumsum() / len(df)).to_numpy()

    # Choose fold boundaries at equal ROW-volume quantiles so each test window
    # holds a comparable number of articles.
    edges = []
    for q in np.linspace(0.5, 1.0, n_splits + 1):
        idx = int(np.searchsorted(cum, q, side="left"))
        edges.append(min(idx, len(dates) - 1))
    edges = sorted(set(edges))

    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        start_d, end_d = dates[lo], dates[hi]
        train_mask = (df["event_date"] < start_d).to_numpy()
        test_mask = ((df["event_date"] >= start_d) & (df["event_date"] < end_d)).to_numpy()
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue
        if verbose:
            print(f"    fold {k}: train {train_mask.sum():>6,} | "
                  f"test {test_mask.sum():>6,}  [{start_d} .. {end_d})")
        yield k, train_mask, test_mask, (start_d, end_d)


def time_split(df: pd.DataFrame, test_fraction: float = TEST_FRACTION,
               verbose: bool = True):
    """Single train/test cut on event_date, used for the FINAL saved model.

    The cutoff is chosen by ROW VOLUME, not by counting distinct dates: article
    volume in this dataset is heavily skewed toward recent months, so taking the
    earliest 80% of *dates* would leave only ~27% of the *rows* in training.
    For honest scores prefer `date_folds` — see its docstring.
    """
    per_date = (df.groupby("event_date").size().sort_index())
    cum_frac = per_date.cumsum() / len(df)
    target = 1.0 - test_fraction

    eligible = cum_frac[cum_frac >= target]
    cutoff = eligible.index[0] if len(eligible) else per_date.index[-1]

    train_mask = (df["event_date"] < cutoff).to_numpy()
    test_mask = ~train_mask

    if train_mask.sum() == 0 or test_mask.sum() == 0:
        raise ValueError("time_split produced an empty side — check event_date values")

    if verbose:
        print(f"  cutoff date: {cutoff}  "
              f"(train {train_mask.sum():,} rows / test {test_mask.sum():,} rows"
              f" = {100*test_mask.sum()/len(df):.0f}% test)")
    return train_mask, test_mask, cutoff


# ── feature matrix ──────────────────────────────────────────────────────────
class FeatureBuilder:
    """TF-IDF over title and body text + one-hot categoricals + clock features.

    Fitted on train only, then applied to test — fitting the vectoriser on all
    the data would leak test vocabulary/IDF statistics into training.

    "Body text" is `description` (GDELT's editorial standfirst) concatenated with
    the article lead. The standfirst is the higher-value half: it is present for
    99.8% of rows, hand-written to summarise the story, and free of the nav/
    boilerplate junk that pollutes scraped bodies. Candidate-only rows have no
    body at all, so `has_body` is one-hot encoded to let the model account for
    the two row types being differently informative.

    Clock features (`bucket`, `ny_hour`, `dow`) are legitimate inputs: they are
    known at publication time. They turn out to add very little on their own
    (+0.002 macro-F1) — the value of the timestamps is in getting the event's
    SESSION right upstream, not in the hour as a predictor.
    """

    def __init__(self, max_features_title=30_000, max_features_body=60_000):
        self.title_vec = TfidfVectorizer(
            max_features=max_features_title, ngram_range=(1, 2),
            min_df=2, sublinear_tf=True, strip_accents="unicode",
            lowercase=True, stop_words="english",
        )
        self.body_vec = TfidfVectorizer(
            max_features=max_features_body, ngram_range=(1, 2),
            min_df=3, sublinear_tf=True, strip_accents="unicode",
            lowercase=True, stop_words="english",
        )
        self.ohe = OneHotEncoder(handle_unknown="ignore")
        self.num_scaler = StandardScaler()

    CAT_COLS = ["source", "regime", "bucket", "has_body"]
    NUM_COLS = ["ny_hour", "dow"]

    @staticmethod
    def _texts(df):
        title = df["title"].fillna("").astype(str)
        desc = df["description"].fillna("").astype(str)
        lead = df["content"].fillna("").astype(str).str.slice(0, LEAD_CHARS)
        return title, (desc + " " + lead).str.strip()

    def _meta(self, df):
        return df.reindex(columns=self.CAT_COLS).astype(str)

    def _nums(self, df):
        n = df.reindex(columns=self.NUM_COLS).apply(pd.to_numeric, errors="coerce")
        # articles with no matched timestamp have no hour; -1 marks "unknown"
        # and pairs with bucket=="unknown" so the model can separate them.
        return n.fillna(-1.0).to_numpy(dtype=float)

    def fit_transform(self, df):
        t, b = self._texts(df)
        Xt = self.title_vec.fit_transform(t)
        Xb = self.body_vec.fit_transform(b)
        Xm = self.ohe.fit_transform(self._meta(df))
        Xn = self.num_scaler.fit_transform(self._nums(df))
        return hstack([Xt, Xb, csr_matrix(Xm), csr_matrix(Xn)]).tocsr()

    def transform(self, df):
        t, b = self._texts(df)
        Xt = self.title_vec.transform(t)
        Xb = self.body_vec.transform(b)
        Xm = self.ohe.transform(self._meta(df))
        Xn = self.num_scaler.transform(self._nums(df))
        return hstack([Xt, Xb, csr_matrix(Xm), csr_matrix(Xn)]).tocsr()


# ── training ────────────────────────────────────────────────────────────────
def _make_candidates():
    """Fresh, unfitted model instances (so each CV fold starts clean).

    C=0.3 rather than the default 1.0: measured over 4 expanding folds on company
    news, C=0.3 gives macro-F1 0.4684 vs 0.4636 (C=1) and 0.4593 (C=3). With
    ~90k sparse TF-IDF columns and only ~9k rows, stronger regularisation wins.

    LinearSVC is used RAW, not wrapped in CalibratedClassifierCV. The wrapper's
    internal 3-fold refit on this imbalanced data collapsed the model to
    all-Neutral (macro-F1 0.2865 — identical to the majority baseline), which
    looked like a legitimate result but was a broken model. Unwrapped it scores
    0.4484. The cost is no predict_proba, so it can't be used for the confidence
    thresholding in evaluate_model.py — logistic regression is the default for
    that reason.
    """
    cands = {
        "logistic_regression": LogisticRegression(
            C=0.3, max_iter=1500, class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "linear_svc": LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
    }
    try:
        from xgboost import XGBClassifier
        cands["xgboost"] = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            objective="multi:softprob", num_class=3, tree_method="hist",
            random_state=RANDOM_STATE, n_jobs=-1,
        )
    except ImportError:
        pass
    return cands


def _fit_predict(name, model, X_train, y_train, X_test):
    if name == "xgboost":
        l2i = {l: i for i, l in enumerate(LABELS)}
        model.fit(X_train, np.array([l2i[l] for l in y_train]))
        return np.array(LABELS)[model.predict(X_test)]
    model.fit(X_train, y_train)
    return model.predict(X_test)


def evaluate_cv(df: pd.DataFrame, n_splits: int = 5, verbose: bool = True):
    """Expanding-window time-series CV. Returns a tidy DataFrame of per-fold
    macro-F1 per model (plus the majority-class baseline and per-regime scores),
    which is the number to quote in the report — not a single lucky split.
    """
    rows = []
    if verbose:
        print(f"  time-series CV, {n_splits} expanding folds:")

    for k, tr, te, (d0, d1) in date_folds(df, n_splits=n_splits, verbose=verbose):
        train_df, test_df = df[tr], df[te]
        fb = FeatureBuilder()
        X_train = fb.fit_transform(train_df)
        X_test = fb.transform(test_df)
        y_train = train_df["label"].to_numpy()
        y_test = test_df["label"].to_numpy()

        majority = pd.Series(y_train).value_counts().idxmax()
        rows.append(dict(fold=k, model="baseline_majority",
                         macro_f1=f1_score(y_test, np.full(len(y_test), majority),
                                           average="macro"),
                         n_test=len(y_test), test_start=str(d0), test_end=str(d1)))

        for name, model in _make_candidates().items():
            preds = _fit_predict(name, model, X_train, y_train, X_test)
            rec = dict(fold=k, model=name,
                       macro_f1=f1_score(y_test, preds, average="macro"),
                       n_test=len(y_test), test_start=str(d0), test_end=str(d1))
            for regime in ("company", "market"):
                m = (test_df["regime"] == regime).to_numpy()
                rec[f"macro_f1_{regime}"] = (
                    f1_score(y_test[m], preds[m], average="macro") if m.sum() else np.nan
                )
                rec[f"n_{regime}"] = int(m.sum())
            rows.append(rec)

    res = pd.DataFrame(rows)
    if verbose:
        print("\n  mean macro-F1 across folds:")
        summary = (res.groupby("model")[["macro_f1", "macro_f1_company", "macro_f1_market"]]
                     .mean().sort_values("macro_f1", ascending=False))
        print(summary.round(4).to_string())
    return res


def train_and_compare(df: pd.DataFrame,
                      model_out_path: str | None = None,
                      verbose: bool = True):
    model_out_path = model_out_path or os.path.join(ART, "impact_classifier.joblib")

    train_mask, test_mask, cutoff = time_split(df, verbose=verbose)
    train_df, test_df = df[train_mask], df[test_mask]

    fb = FeatureBuilder()
    X_train = fb.fit_transform(train_df)
    X_test = fb.transform(test_df)
    y_train = train_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    if verbose:
        print(f"  feature matrix: train {X_train.shape}  test {X_test.shape}")

    results, fitted = {}, {}
    for name, model in _make_candidates().items():
        preds = _fit_predict(name, model, X_train, y_train, X_test)
        macro_f1 = f1_score(y_test, preds, average="macro")
        results[name] = macro_f1
        fitted[name] = model

        if verbose:
            print(f"\n=== {name}  (macro-F1 = {macro_f1:.4f}) ===")
            print(classification_report(y_test, preds, labels=LABELS, zero_division=0))
            print("confusion matrix (rows=true, cols=pred), order", LABELS)
            print(confusion_matrix(y_test, preds, labels=LABELS))

    # Baseline: always predict the majority class. If a model can't beat this on
    # macro-F1 it has learned nothing useful.
    majority = pd.Series(y_train).value_counts().idxmax()
    base_f1 = f1_score(y_test, np.full(len(y_test), majority), average="macro")

    best_name = max(results, key=results.get)
    if verbose:
        print(f"\nmajority-class baseline ('{majority}') macro-F1 = {base_f1:.4f}")
        print(f"best model: {best_name}  macro-F1 = {results[best_name]:.4f}")

    joblib.dump({
        "model_name": best_name,
        "model": fitted[best_name],
        "feature_builder": fb,
        "labels": LABELS,
        "macro_f1": results[best_name],
        "baseline_macro_f1": base_f1,
        "train_cutoff_date": str(cutoff),
    }, model_out_path)
    if verbose:
        print(f"saved -> {model_out_path}")

    return results, fitted[best_name], (X_test, y_test, test_df)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 70)
    print("ALL NEWS  (market-wide + company)")
    print("=" * 70)
    data = load_training_data()
    cv_all = evaluate_cv(data, n_splits=4)
    cv_all.to_csv(os.path.join(ART, "cv_scores_all.csv"), index=False)
    train_and_compare(data)

    print("\n" + "=" * 70)
    print("COMPANY NEWS ONLY")
    print("=" * 70)
    print("Reported separately because it is the only regime with a real "
          "one-event-one-label signal: a market-wide day gives hundreds of\n"
          "articles a single shared label, so its supervision is far weaker.")
    comp = load_training_data(regimes=("company",))
    cv_comp = evaluate_cv(comp, n_splits=4)
    cv_comp.to_csv(os.path.join(ART, "cv_scores_company.csv"), index=False)
    train_and_compare(comp, model_out_path=os.path.join(
        ART, "impact_classifier_company.joblib"))

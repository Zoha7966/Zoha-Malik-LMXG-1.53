"""
event_model.py
===============
The production Spike / Neutral / Crash model, and the single source of truth for
how features are built. `train_final()` and the dashboard call the SAME code, so
a number measured in cross-validation means the same thing when a user pastes a
headline into the app.

WHAT CHANGED FROM train_classifier.py, AND WHY (all measured, 4 expanding folds,
company news, macro-F1):

1. PREDICT PER EVENT, NOT PER ARTICLE                        0.4636 -> 0.5001
   The question "did this news move the stock" is about a (ticker, session)
   event, not about each of the 9 articles covering it. Merging an event's
   headlines into one document removes sibling redundancy, which otherwise lets
   heavily-covered events dominate the loss.

2. PRE-EVENT MARKET CONTEXT                                  0.5001 -> 0.5455
   The single biggest honest win. A stock that has been swinging 6% a day is far
   more likely to be labelled Spike/Crash than a sleepy one, whatever the
   headline says. Trailing volatility, momentum, volume and beta are real prior
   information available at publication time.

3. TICKER LABEL HISTORY (expanding)                          0.5455 -> 0.5540
   How often this ticker has been Spike/Crash in the PAST.

4. C=2 instead of 0.3                                        tuned after (2):
   with informative dense features, heavy regularisation was throwing them away.

5. SOFT-VOTE ENSEMBLE: 0.65 x logistic-regression + 0.35 x gradient-boosted trees
   Logistic regression on sparse TF-IDF is strong on text but cannot express
   "high trailing volatility AND a negative headline" — the interaction is where
   the remaining signal lives. HistGradientBoosting on SVD-compressed text plus
   the dense features captures it. Measured, 4 folds:

       model                accuracy   macro-F1   acc@conf>=0.9  coverage
       always "Neutral"       0.7846     0.2930          --          --
       logreg C=2             0.7786     0.5540       0.898       37.7%
       trees only             0.8045     0.4780       0.845       90.4%
       ENSEMBLE 65/35         0.8014     0.5258       0.927       46.4%

   The ensemble is the only configuration that beats the majority baseline on
   accuracy AND lifts macro-F1 by +79%. Pure logistic regression has the best
   macro-F1 but lands *below* the baseline on accuracy, which is a real cost;
   pure trees buy accuracy by quietly giving up on the rare classes. Set
   ENSEMBLE_WEIGHT = 1.0 to fall back to logistic regression alone.

WHAT WAS TRIED AND REJECTED — kept here so the negative results aren't lost:
  * Hand-written event-type regexes (earnings/M&A/lawsuit/...) plus a
    Loughran-McDonald finance sentiment lexicon: 0.5001 -> 0.4815, i.e. WORSE.
    TF-IDF already captures those words with learned weights; 33 extra dense
    columns just diluted the model. Removed rather than kept for appearances.
  * Ticker one-hot: 0.5540 -> 0.5270. ~700 sparse columns, most with a handful
    of events each — it overfits. The ticker's *statistics* help, its *identity*
    does not.
  * char_wb 3-5 grams on titles: no gain over word 1-2 grams.
  * RandomForest on SVD text: accuracy 0.7954 but macro-F1 0.3895. Its 94.9%
    accuracy on the top-confidence slice is a mirage — that slice is almost all
    Neutral, so it is measuring "confidently says nothing happened".
  * CalibratedClassifierCV(LinearSVC): collapsed to all-Neutral.

THE LEAKAGE RULES THIS FILE FOLLOWS
-----------------------------------
Every feature must be computable at the moment the article is published.

  * All OHLCV-derived features use `.shift(1)` inside the rolling window, so the
    event's own bar is excluded. The bar that CREATES the label is never an input.
  * Ticker label history uses a strict `<` cut (cumsum minus self), never `<=`.
  * `n_articles` is deliberately NOT a feature. "How many outlets covered this
    ticker today" correlates strongly with big moves, but a user pasting one
    article does not know it. It would inflate offline scores and then fail
    silently in production — train/serve skew.
  * Splits are expanding-window on `event_date`, so training data is always
    strictly in the past and every sibling article of a test event is also in
    test.

Labels are the K-Means output from clustering_labels.py, UNCHANGED. They were not
re-thresholded: with ~81% Neutral, widening the Spike/Crash cut-offs mechanically
raises accuracy while making the model useless. Accuracy is therefore always
printed next to the majority-class baseline so that trade-off stays visible.

THE ECONOMIC CHECK, AND WHAT IT ACTUALLY SAYS
---------------------------------------------
Pooled over all 4 test folds, events the model calls Spike realise a mean
abnormal return +1.53 pp higher than the ones it calls Crash (Spike n=142,
Crash n=154), and the direction holds in 3 of 4 folds. The 95% bootstrap CI is
[-0.05, +3.16] — it grazes zero, so the DIRECTION is supported but the magnitude
is not resolved at this sample size. That is the honest statement; more events is
the only fix, which is what gather_more_news.py is for.

Do not read a single fold here. The first version of this check scored the newest
fold alone, where 38 predicted Crashes gave a "WRONG ORDERING" verdict that
pooling reveals as noise. The reason it is so noisy: true Spike averages +7.3%
but true Crash only -4.0%, so one Spike misfiled as Crash outweighs nearly two
correct Crashes, while accuracy and macro-F1 charge the same price for both.

Decision rules that demote extreme calls unless P(Spike)-P(Crash) clears a margin
were tested (0.05/0.10/0.20/0.30, with and without a confidence floor). A 0.05
margin does tighten the CI to [+0.17, +3.53], but it costs macro-F1 (0.5258 ->
0.5181) and accuracy, and picking it BECAUSE it moves a CI on the same folds used
to measure it is tuning on the test set. So plain argmax is kept and the wider
interval is reported as-is.

HOW MUCH OF THIS IS FORECASTING? (the most important caveat here)
----------------------------------------------------------------
0.5258 macro-F1 mixes genuine prediction with reading headlines about moves that
have already happened. Two sources, both measured by _diag_retrospective.py:

  (a) INTRADAY ARTICLES - 37.9% of events. pipeline_lib sends pre-market AND
      intraday news to the same session, so for an 11:15am article the label
      window (that session's open->close return) has already partly happened at
      publication time. Pre-market and after-hours articles are genuinely ex-ante.
  (b) OUTCOME-REPORTING HEADLINES - 20.1% of events. "Stocks making the biggest
      moves midday: Corning, Qualcomm..." is published BECAUSE those stocks
      already moved. Such headlines carry 6x the Spike rate of clean ones
      (20.2% vs 3.3%) and 2.4x the Crash rate (22.6% vs 9.4%).

Re-running the same CV on restricted subsets:

    subset                                   n      macro-F1   baseline   lift
    full dataset (the reported number)     4101      0.5258     0.2931    +79%
    ex-ante only (pre-market+after-hours)  2547      0.4973     0.2924    +70%
    outcome-reporting headlines removed    3278      0.4526     0.3053    +48%
    STRICT: ex-ante AND no outcome         1990      0.4419     0.3038    +45%
    intraday only (contrast)               1554      0.5184     0.2897    +79%
    outcome-reporting only (contrast)       823      0.5285     0.2374   +123%

So the signal is real but the headline number is inflated: macro-F1 falls 16% on
the STRICT subset, and roughly 57% of the lift over baseline survives. Note also
that STRICT accuracy (0.8331) sits just BELOW its own majority baseline (0.8371)
-- on clean ex-ante news the model buys rare-class recall, not accuracy.

This is NOT train/test leakage: the folds are still cut on trading date and
nothing from the test set's future enters training. It is a property of the task
as defined. Fixing it properly means attributing intraday news to the NEXT
session, which halves the usable label horizon; that was not done, so the honest
move is to report both numbers. Quote 0.5258 for "classify the market reaction
around this news" and 0.4419 for "forecast the reaction before it happens".
"""
from __future__ import annotations

import datetime as dt
import os
import re
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

import train_classifier as tc

RANDOM_STATE = 42
LABELS = ["Crash", "Neutral", "Spike"]
ART = tc.ART
LEAD_CHARS = 1500
C_VALUE = 2.0
SVD_DIM = 200
ENSEMBLE_WEIGHT = 0.65        # weight on the linear member; 1.0 = logreg only
MODEL_PATH = os.path.join(ART, "event_model.joblib")
OHLCV_PATH = os.path.join(ART, "ohlcv_data.parquet")

# ── the locked test set ─────────────────────────────────────────────────────
# The final HOLDOUT_DAYS calendar days are cut off before any model selection
# happens. Every ablation, sweep and sensitivity test in research/ runs on the
# DEV portion only. The holdout is read at the very end, and every read is
# appended to artifacts/holdout_log.json with a timestamp — so if it has been
# looked at ten times, that is visible in the file rather than hidden in
# someone's memory. 75 days leaves 870 events (69 Spike / 148 Crash), thin
# enough that the holdout number is always reported with a bootstrap CI.
HOLDOUT_DAYS = 75
HOLDOUT_LOG = os.path.join(ART, "holdout_log.json")

# Round-trip trading cost in basis points, for the economic check. A gross
# spread of +1.53 pp means nothing until costs come out of it: a long-Spike /
# short-Crash book pays TWO round trips (four one-way fills), so the spread is
# charged 4x the one-way cost. 2.5 bps one-way is optimistic-but-real for
# mega-cap US equities; 5 and 10 bps cover retail and small-size reality.
COST_BPS_ONE_WAY = (0.0, 2.5, 5.0, 10.0)

CLOCK_COLS = ["ny_hour", "dow"]
PRE_COLS = ["pre_vol5", "pre_vol20", "pre_vol60", "pre_volratio", "pre_ret1",
            "pre_absret1", "pre_ret5", "pre_ret20", "pre_logvol", "pre_volsurge",
            "pre_logprice", "pre_range20", "pre_hi252", "pre_lo252", "pre_beta",
            "spy_vol20", "spy_ret5", "spy_ret20"]
HIST_COLS = ["hist_spike_rate", "hist_crash_rate", "hist_neutral_rate", "hist_n"]
NUM_COLS = CLOCK_COLS + PRE_COLS + HIST_COLS
CAT_COLS = ["source", "bucket", "has_body"]

# FinBERT sentiment: TF-IDF cannot learn "beats ... raises guidance is bullish"
# from ~250-300 Spike/Crash examples against a 12,000+ word vocabulary — it has
# to fit thousands of coefficients from a few hundred rows. FinBERT already
# knows financial sentiment; folding its 3 numbers in means the model fits
# ~10 coefficients instead, which that sample size can actually support.
# Import is defensive: a machine without torch/transformers installed still
# runs the full pipeline, just without this feature — NUM_COLS below is only
# extended if the module actually imports, and EventFeatures.fit_transform()
# reads NUM_COLS live at call time, so this check happening at import time is
# sufficient, not a race.
try:
    from semantic_features import add_fin, FIN_COLS
    _HAS_SEMANTIC_MODULE = True
except ImportError:
    _HAS_SEMANTIC_MODULE = False
    FIN_COLS = []

MARKET_OPEN_H, MARKET_CLOSE_H = 9.5, 16.0


# ── pre-event market context ────────────────────────────────────────────────
def build_market_context(ohlcv_path: str = OHLCV_PATH) -> pd.DataFrame:
    """Per (ticker, date) trailing statistics, all shifted so they end on the
    day BEFORE the event. Returns one row per ticker-date."""
    o = pd.read_parquet(ohlcv_path)
    o["date"] = pd.to_datetime(o["date"]).dt.date
    o = o.sort_values(["ticker", "date"]).reset_index(drop=True)
    o["ret"] = o.groupby("ticker")["adj_close"].pct_change()
    g = o.groupby("ticker")

    def prev(col, fn):
        return g[col].transform(lambda s: fn(s.shift(1)))

    o["pre_vol5"] = prev("ret", lambda s: s.rolling(5, min_periods=3).std())
    o["pre_vol20"] = prev("ret", lambda s: s.rolling(20, min_periods=5).std())
    o["pre_vol60"] = prev("ret", lambda s: s.rolling(60, min_periods=20).std())
    o["pre_volratio"] = o["pre_vol5"] / o["pre_vol20"].replace(0, np.nan)
    o["pre_ret1"] = prev("ret", lambda s: s)
    o["pre_absret1"] = o["pre_ret1"].abs()
    o["pre_ret5"] = prev("ret", lambda s: s.rolling(5, min_periods=3).sum())
    o["pre_ret20"] = prev("ret", lambda s: s.rolling(20, min_periods=5).sum())
    o["pre_logvol"] = np.log1p(prev("volume", lambda s: s.rolling(20, min_periods=5).mean()))
    o["pre_volsurge"] = prev("volume", lambda s: s / s.rolling(20, min_periods=5).mean())
    o["pre_logprice"] = np.log1p(prev("adj_close", lambda s: s))
    o["_range"] = (o["high"] - o["low"]) / o["close"]
    o["pre_range20"] = g["_range"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    o["pre_hi252"] = prev("adj_close", lambda s: s / s.rolling(252, min_periods=40).max())
    o["pre_lo252"] = prev("adj_close", lambda s: s / s.rolling(252, min_periods=40).min())

    spy_ret = o.loc[o["ticker"] == "SPY"].set_index("date")["ret"]
    o["spy_ret"] = o["date"].map(spy_ret)
    o["pre_beta"] = (o.groupby("ticker", group_keys=False).apply(
        lambda d: d["ret"].shift(1).rolling(60, min_periods=20).cov(d["spy_ret"].shift(1))
        / d["spy_ret"].shift(1).rolling(60, min_periods=20).var()))

    spy_ctx = (o.loc[o["ticker"] == "SPY", ["date", "pre_vol20", "pre_ret5", "pre_ret20"]]
                .rename(columns={"pre_vol20": "spy_vol20", "pre_ret5": "spy_ret5",
                                 "pre_ret20": "spy_ret20"}))
    keep = ["ticker", "date"] + [c for c in PRE_COLS if c.startswith("pre_")]
    return o[keep].merge(spy_ctx, on="date", how="left")


def attach_context(ev: pd.DataFrame, ctx: pd.DataFrame) -> pd.DataFrame:
    return ev.merge(ctx, left_on=["primary_ticker", "event_date"],
                    right_on=["ticker", "date"], how="left").drop(columns=["ticker", "date"])


def attach_history(ev: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker Spike/Crash base rate from STRICTLY EARLIER events.

    `cumsum() - indicator` removes the row's own label, which is the whole
    difference between a legitimate historical prior and leakage. Tickers with
    fewer than 3 prior events get -1.0 ("unknown") rather than a noisy fraction.
    """
    ev = ev.sort_values(["primary_ticker", "event_date"]).reset_index(drop=True)
    cnt = ev.groupby("primary_ticker").cumcount()
    for lab in LABELS:
        ind = (ev["label"] == lab).astype(float)
        past = ind.groupby(ev["primary_ticker"]).cumsum() - ind
        ev[f"hist_{lab.lower()}_rate"] = np.where(cnt >= 3, past / cnt.replace(0, np.nan), -1.0)
    ev["hist_n"] = cnt
    return ev.sort_values(["event_date", "primary_ticker"]).reset_index(drop=True)


def final_history_table(ev: pd.DataFrame) -> pd.DataFrame:
    """Each ticker's label rates over ALL its events — what the served model uses
    for a brand-new article, since at that point every past event is fair game."""
    g = ev.groupby("primary_ticker")["label"]
    t = pd.DataFrame({f"hist_{l.lower()}_rate": g.apply(lambda s, l=l: (s == l).mean())
                      for l in LABELS})
    t["hist_n"] = g.size()
    for c in t.columns[:-1]:
        t[c] = np.where(t["hist_n"] >= 3, t[c], -1.0)
    return t.reset_index()


# ── dataset ─────────────────────────────────────────────────────────────────
def build_event_dataset(regimes=("company",), verbose: bool = True,
                        use_sentiment: bool = True) -> pd.DataFrame:
    """Labelled articles -> one row per (ticker, event_date), with context.

    `use_sentiment=True` (default) tries to add FinBERT sentiment (FIN_COLS)
    and, ONLY if that succeeds, extends the module-global NUM_COLS so every
    EventFeatures instance created afterward in this process picks it up —
    NUM_COLS is read live at fit/transform time, not baked in at import, so
    this ordering (build the dataset, THEN construct EventFeatures) is what
    makes the extension actually take effect. Set False to force the old
    behaviour (e.g. for an apples-to-apples ablation against a pre-sentiment
    run).
    """
    global NUM_COLS
    art = tc.load_training_data(regimes=regimes, max_articles_per_event=None, verbose=False)
    ev = (art.sort_values(["primary_ticker", "event_date", "article_id"])
             .groupby(["primary_ticker", "event_date", "label", "regime"], as_index=False)
             .agg(title=("title", lambda s: " || ".join(s.astype(str))),
                  description=("description", lambda s: " ".join(s.astype(str))),
                  content=("content", lambda s: " ".join(s.astype(str))[:LEAD_CHARS]),
                  source=("source", "first"), bucket=("bucket", "first"),
                  ny_hour=("ny_hour", "min"), dow=("dow", "first"),
                  has_body=("has_body", "max"), n_articles=("article_id", "size")))
    ev = attach_history(attach_context(ev, build_market_context()))

    sentiment_on = False
    if use_sentiment and _HAS_SEMANTIC_MODULE:
        try:
            if verbose:
                print(f"  computing FinBERT sentiment on {len(ev):,} events "
                      f"(cached after first run) ...", flush=True)
            ev = add_fin(ev, verbose=verbose)
            if not all(c in NUM_COLS for c in FIN_COLS):
                NUM_COLS = NUM_COLS + [c for c in FIN_COLS if c not in NUM_COLS]
            sentiment_on = True
        except Exception as e:
            print(f"  (sentiment features skipped: {type(e).__name__}: {e})")

    if verbose:
        print(f"  {len(ev):,} events from {len(art):,} articles | "
              f"labels {ev['label'].value_counts().to_dict()}")
        print(f"  market context present for {ev['pre_vol20'].notna().mean():.1%} of events")
        print(f"  sentiment features: {'ON' if sentiment_on else 'off'}")
    return ev


class EventFeatures:
    """TF-IDF(title) + TF-IDF(body) + one-hot categoricals + dense numerics.

    Produces TWO views of the same row, because the two ensemble members want
    different shapes:
      * `sparse` — the full ~100k-column TF-IDF matrix, for logistic regression
      * `dense`  — SVD-compressed text (200 dims) + the numerics + one-hots, for
                   the gradient-boosted trees, which cannot take sparse input

    Fitted on train only — fitting the vectoriser or the SVD on everything would
    leak test vocabulary and IDF statistics into training.
    """

    def __init__(self, max_title=40_000, max_body=60_000, svd_dim=SVD_DIM):
        self.title_vec = TfidfVectorizer(max_features=max_title, ngram_range=(1, 2),
                                         min_df=2, sublinear_tf=True,
                                         strip_accents="unicode", stop_words="english")
        self.body_vec = TfidfVectorizer(max_features=max_body, ngram_range=(1, 2),
                                        min_df=3, sublinear_tf=True,
                                        strip_accents="unicode", stop_words="english")
        self.ohe = OneHotEncoder(handle_unknown="ignore")
        self.scaler = StandardScaler()
        self.svd = TruncatedSVD(n_components=svd_dim, random_state=RANDOM_STATE)

    @staticmethod
    def _texts(df):
        title = df["title"].fillna("").astype(str)
        body = (df["description"].fillna("").astype(str) + " "
                + df["content"].fillna("").astype(str).str.slice(0, LEAD_CHARS))
        return title, body.str.strip()

    def _nums(self, df):
        n = df.reindex(columns=NUM_COLS).apply(pd.to_numeric, errors="coerce")
        return n.replace([np.inf, -np.inf], np.nan).fillna(-1.0).to_numpy(float)

    def fit_transform(self, df):
        t, b = self._texts(df)
        Xt = self.title_vec.fit_transform(t)
        Xb = self.body_vec.fit_transform(b)
        Xc = csr_matrix(self.ohe.fit_transform(df.reindex(columns=CAT_COLS).astype(str)))
        Xn = self.scaler.fit_transform(self._nums(df))
        Xtb = hstack([Xt, Xb]).tocsr()
        # TruncatedSVD refuses n_components > n_features. On the real corpus the
        # vocabulary is ~100k so this never binds, but an ablation that blanks the
        # text (research/_ablate_context_only.py) leaves 3 columns, and a live
        # single-headline request could also be thin. Clamp instead of crashing.
        if self.svd.n_components > Xtb.shape[1] - 1:
            self.svd.n_components = max(1, Xtb.shape[1] - 1)
        sparse = hstack([Xt, Xb, Xc, csr_matrix(Xn)]).tocsr()
        dense = np.hstack([self.svd.fit_transform(Xtb), Xn, Xc.toarray()])
        return sparse, dense

    def transform(self, df):
        t, b = self._texts(df)
        Xt = self.title_vec.transform(t)
        Xb = self.body_vec.transform(b)
        Xc = csr_matrix(self.ohe.transform(df.reindex(columns=CAT_COLS).astype(str)))
        Xn = self.scaler.transform(self._nums(df))
        sparse = hstack([Xt, Xb, Xc, csr_matrix(Xn)]).tocsr()
        dense = np.hstack([self.svd.transform(hstack([Xt, Xb]).tocsr()),
                           Xn, Xc.toarray()])
        return sparse, dense

    def feature_names(self):
        """Column names of the SPARSE view, for explaining the linear member."""
        return (["title:" + f for f in self.title_vec.get_feature_names_out()]
                + ["body:" + f for f in self.body_vec.get_feature_names_out()]
                + ["cat:" + f for f in self.ohe.get_feature_names_out()]
                + ["num:" + c for c in NUM_COLS])


class Ensemble:
    """Soft-vote over a sparse linear model and a dense tree model.

    Probabilities are averaged, not votes, so the confidence number the dashboard
    shows means something: `ENSEMBLE_WEIGHT * P_linear + (1-w) * P_trees`.
    Both members are class-balanced — the trees via sample weights, since
    HistGradientBoosting has no class_weight parameter.
    """

    def __init__(self, weight: float = ENSEMBLE_WEIGHT, C: float = C_VALUE):
        self.weight = weight
        self.lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced",
                                     random_state=RANDOM_STATE)
        self.hgb = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=RANDOM_STATE)
        self.classes_ = None

    def fit(self, sparse, dense, y):
        self.lr.fit(sparse, y)
        if self.weight < 1.0:
            self.hgb.fit(dense, y, sample_weight=compute_sample_weight("balanced", y))
        self.classes_ = np.sort(self.lr.classes_)
        return self

    def predict_proba(self, sparse, dense):
        p = self.weight * self.lr.predict_proba(sparse)[:, np.argsort(self.lr.classes_)]
        if self.weight < 1.0:
            p = p + (1 - self.weight) * self.hgb.predict_proba(dense)[:, np.argsort(self.hgb.classes_)]
        return p

    def predict(self, sparse, dense):
        return self.classes_[self.predict_proba(sparse, dense).argmax(1)]


def _model():
    return Ensemble()


# ── prior-corrected decision rule ───────────────────────────────────────────
# Plain argmax P(c) is the rule that MINIMISES ERROR RATE. On a dataset that is
# ~83% Neutral, the error-minimising answer is "say Neutral whenever unsure" —
# which is exactly what the confusion matrix shows (Crash recall 14-16%, Spike
# recall 36-44% across every run so far). This does not mean the model has no
# signal on Crash/Spike; it means argmax is optimising the wrong thing for a
# task where missing a Crash is expensive and a false Neutral is cheap.
#
# The fix: divide each class's probability by that class's own base rate
# raised to a power alpha, THEN take argmax. At alpha=0 this is identical to
# plain argmax (a required self-check, not a suggestion — see ALPHA_SELFCHECK
# below). As alpha rises toward 1, classes get boosted in inverse proportion
# to how rare they are, so the model becomes willing to call Crash/Spike on
# weaker evidence. This is NOT re-labelling, re-clustering, or touching the
# model's learned probabilities — it changes only which of the SAME three
# numbers wins argmax.
#
# This is a real trade, not a free lunch: it buys macro-F1 / recall at the
# cost of accuracy, because it will also be wrong more often when the answer
# really was Neutral. Both sides of that trade are reported everywhere this
# is used below — never macro-F1 alone.
ALPHA_GRID = (0.0, 0.2, 0.35, 0.5, 0.7, 1.0)


def _prior_vector(y, classes) -> np.ndarray:
    """Empirical class frequencies of `y`, in the order of `classes`. A class
    absent from `y` gets a tiny nonzero prior instead of 0, so dividing by it
    doesn't produce inf/NaN on a fold with zero examples of that label."""
    s = pd.Series(y).value_counts(normalize=True)
    return np.array([s.get(c, 1e-6) for c in classes], dtype=float)


def prior_corrected_predict(proba: np.ndarray, classes, priors: np.ndarray,
                            alpha: float) -> np.ndarray:
    """argmax P(c) / prior(c)^alpha instead of argmax P(c).

    alpha=0 must reproduce plain argmax exactly (priors**0 == 1 for every
    class) — this identity is checked at runtime by evaluate() and by
    tests/test_prior_rule.py, not just asserted in a comment.
    """
    adj = np.asarray(proba, float) / np.power(np.asarray(priors, float), alpha)
    return np.asarray(classes)[adj.argmax(axis=1)]


def _tune_alpha(train_df: pd.DataFrame, grid=ALPHA_GRID, val_frac: float = 0.25,
                min_fit: int = 50, min_val: int = 20) -> float:
    """Pick alpha on a validation TAIL carved out of `train_df` by date — never
    on the fold's test window, which is the whole point.

    A fresh, smaller model is fit on the EARLY part of train_df and evaluated
    on the LATE part, exactly mirroring how the real fold model will later be
    evaluated on data strictly after its own training window. Returns 0.0
    (i.e. "don't correct") if there isn't enough history to do this safely
    rather than guessing.
    """
    dates = np.sort(train_df["event_date"].unique())
    if len(dates) < 8:
        return 0.0
    cut = dates[int(len(dates) * (1 - val_frac))]
    fit = train_df[train_df["event_date"] < cut]
    val = train_df[train_df["event_date"] >= cut]
    if len(fit) < min_fit or len(val) < min_val:
        return 0.0

    fx = EventFeatures()
    Sf, Df = fx.fit_transform(fit)
    Sv, Dv = fx.transform(val)
    m = _model().fit(Sf, Df, fit["label"].to_numpy())
    proba = m.predict_proba(Sv, Dv)
    classes = m.classes_
    priors = _prior_vector(fit["label"].to_numpy(), classes)
    yv = val["label"].to_numpy()

    best_alpha, best_f1 = 0.0, -1.0
    for a in grid:
        pred = prior_corrected_predict(proba, classes, priors, a)
        f1 = f1_score(yv, pred, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_alpha = f1, a
    return float(best_alpha)


def evaluate(ev: pd.DataFrame, n_splits: int = 4, verbose: bool = True,
            alpha_mode: str = "off"):
    """Expanding-window CV: fold k trains on everything before window k.

    Reports accuracy beside the majority baseline (so the ~78% Neutral rate can't
    masquerade as skill), macro-F1, and — on the confident slice — the SHARE of
    predictions that are actually Spike/Crash. That last column matters: a model
    can score 95% accuracy on its confident calls simply by being confident only
    about Neutral, which is worthless. If the non-Neutral share collapses at high
    confidence, the confident accuracy is a mirage.

    alpha_mode="off" (default): unchanged behaviour, plain argmax throughout —
        every existing caller of evaluate() keeps getting exactly what it got
        before this function was touched.
    alpha_mode="tune": ALSO tunes and applies the prior-corrected rule per
        fold (see _tune_alpha / prior_corrected_predict above), and reports
        both rules side by side so the accuracy-for-recall trade is visible,
        never just the flattering column.
    """
    rows, folds = [], []
    for k, tr, te, (d0, d1) in tc.date_folds(ev, n_splits=n_splits, verbose=False):
        trd, ted = ev[tr], ev[te]
        fx = EventFeatures()
        Str, Dtr = fx.fit_transform(trd)
        Ste, Dte = fx.transform(ted)
        y, yt = trd["label"].to_numpy(), ted["label"].to_numpy()
        m = _model().fit(Str, Dtr, y)
        pr = m.predict_proba(Ste, Dte)
        p = m.classes_[pr.argmax(1)]
        maj = np.full(len(yt), pd.Series(y).value_counts().idxmax())
        rec = dict(fold=k, window=f"{d0}..{d1}", n=len(yt),
                   acc=accuracy_score(yt, p), acc_base=accuracy_score(yt, maj),
                   macro_f1=f1_score(yt, p, average="macro"),
                   f1_base=f1_score(yt, maj, average="macro"),
                   prec_spike=precision_score(yt, p, labels=["Spike"], average="micro",
                                              zero_division=0),
                   prec_crash=precision_score(yt, p, labels=["Crash"], average="micro",
                                              zero_division=0),
                   rec_spike=recall_score(yt, p, labels=["Spike"], average="micro",
                                          zero_division=0),
                   rec_crash=recall_score(yt, p, labels=["Crash"], average="micro",
                                          zero_division=0))

        if alpha_mode == "tune":
            alpha = _tune_alpha(trd)
            priors = _prior_vector(y, m.classes_)
            # REQUIRED self-check: alpha=0 must reproduce plain argmax exactly,
            # every fold, or the harness — not the model — is broken.
            p0 = prior_corrected_predict(pr, m.classes_, priors, 0.0)
            assert np.array_equal(p0, p), (
                f"fold {k}: alpha=0 does not reproduce plain argmax — "
                f"prior_corrected_predict has a bug, stop and fix it before "
                f"trusting any alpha>0 result")
            p_pc = prior_corrected_predict(pr, m.classes_, priors, alpha)
            rec.update(
                alpha=alpha,
                acc_pc=accuracy_score(yt, p_pc),
                macro_f1_pc=f1_score(yt, p_pc, average="macro"),
                rec_spike_pc=recall_score(yt, p_pc, labels=["Spike"], average="micro",
                                          zero_division=0),
                rec_crash_pc=recall_score(yt, p_pc, labels=["Crash"], average="micro",
                                          zero_division=0),
            )

        conf = pr.max(axis=1)
        for th in (0.7, 0.8, 0.9):
            keep = conf >= th
            ok = keep.sum() >= 20
            rec[f"acc@{th}"] = accuracy_score(yt[keep], p[keep]) if ok else np.nan
            rec[f"cov@{th}"] = keep.mean()
            rec[f"act@{th}"] = (p[keep] != "Neutral").mean() if ok else np.nan
        rows.append(rec)
        fold_rec = dict(fold=k, window=f"{d0}..{d1}", d0=d0, d1=d1, model=m,
                        features=fx, test=ted, y_true=yt, y_pred=p, proba=pr)
        if alpha_mode == "tune":
            fold_rec.update(alpha=alpha, priors=priors, y_pred_pc=p_pc)
        folds.append(fold_rec)

    t = pd.DataFrame(rows)
    if verbose:
        print(t[["fold", "window", "n", "acc", "acc_base", "macro_f1", "f1_base",
                 "acc@0.8", "cov@0.8"]].to_string(index=False,
                                                  float_format=lambda x: f"{x:.4f}"))
        print(f"\nMEAN  accuracy {t['acc'].mean():.4f} (majority baseline "
              f"{t['acc_base'].mean():.4f})")
        print(f"      macro-F1 {t['macro_f1'].mean():.4f} (baseline "
              f"{t['f1_base'].mean():.4f}, {(t['macro_f1'].mean()/t['f1_base'].mean()-1)*100:+.0f}%)")
        print(f"      precision: Spike {t['prec_spike'].mean():.3f}  "
              f"Crash {t['prec_crash'].mean():.3f}")
        print(f"      recall:    Spike {t['rec_spike'].mean():.3f}  "
              f"Crash {t['rec_crash'].mean():.3f}")

        if alpha_mode == "tune":
            print(f"\n  PRIOR-CORRECTED RULE vs PLAIN ARGMAX "
                  f"(alpha tuned per fold on that fold's OWN training data,\n"
                  f"   never on the test window — self-check alpha=0==argmax passed "
                  f"on all {len(t)} folds)")
            print(f"  {'fold':>4} {'alpha':>6} {'acc':>8} {'acc_pc':>8} "
                  f"{'macroF1':>8} {'macroF1_pc':>10} {'recSpike':>9} "
                  f"{'recSpike_pc':>11} {'recCrash':>9} {'recCrash_pc':>11}")
            for _, r in t.iterrows():
                print(f"  {int(r['fold']):>4} {r['alpha']:>6.2f} {r['acc']:>8.4f} "
                      f"{r['acc_pc']:>8.4f} {r['macro_f1']:>8.4f} "
                      f"{r['macro_f1_pc']:>10.4f} {r['rec_spike']:>9.3f} "
                      f"{r['rec_spike_pc']:>11.3f} {r['rec_crash']:>9.3f} "
                      f"{r['rec_crash_pc']:>11.3f}")
            print(f"\n  MEAN   acc {t['acc'].mean():.4f} -> {t['acc_pc'].mean():.4f}  "
                  f"({t['acc_pc'].mean()-t['acc'].mean():+.4f})")
            print(f"         macro-F1 {t['macro_f1'].mean():.4f} -> "
                  f"{t['macro_f1_pc'].mean():.4f}  "
                  f"({t['macro_f1_pc'].mean()-t['macro_f1'].mean():+.4f})")
            print(f"         Spike recall {t['rec_spike'].mean():.3f} -> "
                  f"{t['rec_spike_pc'].mean():.3f}  "
                  f"({t['rec_spike_pc'].mean()-t['rec_spike'].mean():+.3f})")
            print(f"         Crash recall {t['rec_crash'].mean():.3f} -> "
                  f"{t['rec_crash_pc'].mean():.3f}  "
                  f"({t['rec_crash_pc'].mean()-t['rec_crash'].mean():+.3f})")
            print(f"\n  This is a trade, not a win: read the acc column, not just "
                  f"macro-F1, before deciding whether the trade is worth it for "
                  f"your use case.")

        # A mean of 4 numbers hides its own spread. Publish it: if the range is
        # wider than the gap to the baseline, the mean is not a result yet.
        print(f"\n  PER-FOLD SPREAD (the mean above is 4 numbers, not a measurement)")
        for col, name in (("acc", "accuracy"), ("macro_f1", "macro-F1")):
            v = t[col]
            print(f"    {name:<9} mean {v.mean():.4f}  sd {v.std(ddof=1):.4f}  "
                  f"range [{v.min():.4f}, {v.max():.4f}]  "
                  f"folds " + " ".join(f"{x:.4f}" for x in v))
        gap = t["macro_f1"].mean() - t["f1_base"].mean()
        rng = t["macro_f1"].max() - t["macro_f1"].min()
        print(f"    macro-F1 lift over baseline {gap:+.4f} vs fold-to-fold range "
              f"{rng:.4f}  -> {'lift EXCEEDS spread, the effect is real' if gap > rng else 'spread swamps the lift, read with care'}")

        print(f"\n{'confidence':>11} {'coverage':>9} {'accuracy':>9} {'non-Neutral calls':>18}")
        for th in (0.7, 0.8, 0.9):
            print(f"{'>= '+str(th):>11} {t[f'cov@{th}'].mean():>8.1%} "
                  f"{t[f'acc@{th}'].mean():>9.3f} {t[f'act@{th}'].mean():>17.1%}")

        # Pooled OUT-OF-FOLD predictions. Every event is predicted exactly once,
        # by a model that never saw it, so this confusion matrix has 4x the
        # support of the newest-fold one and is the version worth quoting.
        yt_all = np.concatenate([f["y_true"] for f in folds])
        yp_all = np.concatenate([f["y_pred"] for f in folds])
        print(f"\n── POOLED out-of-fold, all {len(folds)} test windows "
              f"({len(yt_all):,} events) ──")
        print(classification_report(yt_all, yp_all, labels=LABELS,
                                    zero_division=0, digits=3))
        cm = confusion_matrix(yt_all, yp_all, labels=LABELS)
        print("confusion matrix (rows=true, cols=pred)")
        print(f"    {'':>9}" + "".join(f"{l:>10}" for l in LABELS) + f"{'recall':>10}")
        for i, l in enumerate(LABELS):
            rec = cm[i, i] / cm[i].sum() if cm[i].sum() else np.nan
            print(f"    {l:>9}" + "".join(f"{v:>10,}" for v in cm[i]) + f"{rec:>10.3f}")
        print(f"    {'precis.':>9}" + "".join(
            f"{(cm[j, j] / cm[:, j].sum() if cm[:, j].sum() else np.nan):>10.3f}"
            for j in range(len(LABELS))))
        print(f"\n  read the matrix, not the F1: of {cm[0].sum():,} true Crashes the "
              f"model catches {cm[0, 0]:,} ({cm[0, 0]/max(cm[0].sum(),1):.1%}), and of "
              f"{cm[2].sum():,} true Spikes it catches {cm[2, 2]:,} "
              f"({cm[2, 2]/max(cm[2].sum(),1):.1%}).")
        print(f"  Crash<->Spike confusions (the expensive kind): "
              f"{cm[0, 2] + cm[2, 0]:,} of {len(yt_all):,} events "
              f"({(cm[0, 2] + cm[2, 0])/len(yt_all):.2%})")

        if alpha_mode == "tune":
            yp_pc_all = np.concatenate([f["y_pred_pc"] for f in folds])
            print(f"\n── POOLED out-of-fold, PRIOR-CORRECTED rule "
                  f"({len(yt_all):,} events) ──")
            print(classification_report(yt_all, yp_pc_all, labels=LABELS,
                                        zero_division=0, digits=3))
            cm_pc = confusion_matrix(yt_all, yp_pc_all, labels=LABELS)
            print("confusion matrix (rows=true, cols=pred)")
            print(f"    {'':>9}" + "".join(f"{l:>10}" for l in LABELS) + f"{'recall':>10}")
            for i, l in enumerate(LABELS):
                rec = cm_pc[i, i] / cm_pc[i].sum() if cm_pc[i].sum() else np.nan
                print(f"    {l:>9}" + "".join(f"{v:>10,}" for v in cm_pc[i]) + f"{rec:>10.3f}")

        f = folds[-1]
        print(f"\n── newest window only, {f['d0']} .. {f['d1']} "
              f"({len(f['y_true'])} events) ──")
        print(classification_report(f["y_true"], f["y_pred"], labels=LABELS,
                                    zero_division=0, digits=3))
    return t, folds


def split_holdout(ev: pd.DataFrame, days: int = HOLDOUT_DAYS, verbose: bool = True):
    """Cut the final `days` calendar days off as a locked test set.

    WHY THIS EXISTS
    ---------------
    Every number in research/ comes from the same 4 expanding-window folds, and by
    now well over a dozen variants have been scored against them — ablations,
    ensemble weights, C values, boundary sensitivities. Each individual choice was
    made for a stated reason, but the aggregate is still selection pressure on one
    set of test windows, and a macro-F1 tuned that way is optimistic by an unknown
    amount. The only fix is data that took part in no decision at all.

    So: model selection happens on DEV. The holdout is read once, at the end.

    The split is on DATE, not at random, for the same reason the folds are: a random
    holdout would put an event's own past on the wrong side of the split and let the
    ticker-history features see the future.
    """
    dates = pd.Series(list(ev["event_date"]))
    cut = dates.max() - dt.timedelta(days=days)
    dev = ev[ev["event_date"] <= cut].reset_index(drop=True)
    hold = ev[ev["event_date"] > cut].reset_index(drop=True)
    if verbose:
        print(f"\n  holdout split at {cut} (last {days} calendar days locked away)")
        print(f"    dev     : {len(dev):>5,} events  {dev['event_date'].min()} .. "
              f"{dev['event_date'].max()}  {dev['label'].value_counts().to_dict()}")
        print(f"    HOLDOUT : {len(hold):>5,} events  {hold['event_date'].min()} .. "
              f"{hold['event_date'].max()}  {hold['label'].value_counts().to_dict()}")
    return dev, hold, cut


def _boot_macro_f1(y_true, y_pred, n_boot: int = 2000, seed: int = RANDOM_STATE):
    """Bootstrap CI for macro-F1. Mandatory here: the holdout carries only ~69
    Spike events, so a point estimate alone invites over-reading by several points."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    out = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(set(y_true[i])) < 2:
            continue
        out.append(f1_score(y_true[i], y_pred[i], average="macro", zero_division=0))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if out else (np.nan, np.nan)


def holdout_eval(dev: pd.DataFrame, hold: pd.DataFrame, note: str = "",
                 verbose: bool = True) -> dict:
    """Train on DEV, predict the locked HOLDOUT once, and record that it happened.

    Every call appends to artifacts/holdout_log.json. That file is the point: if
    the holdout has been read eight times while variants were being tweaked, the
    log shows eight entries and the last number is no longer held out. Reading it
    repeatedly is not prevented — that would be theatre — it is made visible.
    """
    import json

    fx = EventFeatures()
    S, D = fx.fit_transform(dev)
    Sh, Dh = fx.transform(hold)
    y, yh = dev["label"].to_numpy(), hold["label"].to_numpy()
    m = _model().fit(S, D, y)
    pr = m.predict_proba(Sh, Dh)
    p = m.classes_[pr.argmax(1)]
    maj = np.full(len(yh), pd.Series(y).value_counts().idxmax())

    lo, hi = _boot_macro_f1(yh, p)
    res = {
        "read_at": dt.datetime.now().isoformat(timespec="seconds"),
        "note": note,
        "n_dev": int(len(dev)), "n_holdout": int(len(hold)),
        "holdout_window": [str(hold["event_date"].min()), str(hold["event_date"].max())],
        "accuracy": float(accuracy_score(yh, p)),
        "accuracy_baseline": float(accuracy_score(yh, maj)),
        "macro_f1": float(f1_score(yh, p, average="macro", zero_division=0)),
        "macro_f1_baseline": float(f1_score(yh, maj, average="macro", zero_division=0)),
        "macro_f1_ci95": [lo, hi],
        "ensemble_weight": ENSEMBLE_WEIGHT, "C": C_VALUE,
    }

    log = []
    if os.path.exists(HOLDOUT_LOG):
        try:
            with open(HOLDOUT_LOG, encoding="utf-8") as f:
                log = json.load(f)
        except Exception:
            log = []
    log.append(res)
    with open(HOLDOUT_LOG, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    if verbose:
        n = len(log)
        print("\n" + "=" * 78)
        print(f"  LOCKED HOLDOUT — read #{n}"
              + ("  (FIRST read: this number is genuinely untouched)" if n == 1
                 else f"  (WARNING: read {n} times — see artifacts/holdout_log.json."
                      f"\n   Only read #1 was truly held out; treat later reads as dev.)"))
        print("=" * 78)
        print(f"  window   : {res['holdout_window'][0]} .. {res['holdout_window'][1]}"
              f"   {len(hold):,} events, trained on {len(dev):,}")
        print(f"  accuracy : {res['accuracy']:.4f}   (majority baseline "
              f"{res['accuracy_baseline']:.4f})")
        print(f"  macro-F1 : {res['macro_f1']:.4f}   95% CI [{lo:.4f}, {hi:.4f}]"
              f"   (baseline {res['macro_f1_baseline']:.4f})")
        print(f"\n{classification_report(yh, p, labels=LABELS, zero_division=0, digits=3)}")
        cm = confusion_matrix(yh, p, labels=LABELS)
        print("  confusion matrix (rows=true, cols=pred)", LABELS)
        for i, l in enumerate(LABELS):
            print(f"    {l:>9}" + "".join(f"{v:>8,}" for v in cm[i]))
        if lo <= res["macro_f1_baseline"]:
            print(f"\n  NOTE: the 95% CI reaches down to the baseline "
                  f"({res['macro_f1_baseline']:.4f}). On this sample size the holdout "
                  f"\n  confirms the direction, not the magnitude. Say that out loud "
                  f"rather than quoting {res['macro_f1']:.4f} bare.")
    return res


def load_market_table(art: str | None = None, verbose: bool = True) -> pd.DataFrame:
    """Load the realised market-reaction table the economic check joins against.

    WHY THIS FUNCTION EXISTS INSTEAD OF A BARE read_csv
    --------------------------------------------------
    This is Windows, .csv opens in Excel by default, and Excel does not round-trip
    these files. It rewrites ISO dates in the local short format (2025-09-24 ->
    24/09/2025), pads every row with a few hundred empty columns, and wraps cells
    over 32,767 characters onto a new physical line — which the `article_ids` list
    column exceeds. `artifacts/event_features.csv` has already been damaged this
    way once mid-project.

    The dangerous failure is not the crash, it is the near-miss. A day-first date
    like 24/09/2025 raises loudly, but 03/04/2025 parses silently as either
    3 April or 4 March. Half the calendar is ambiguous, so a silent month/day swap
    would shift events onto the wrong sessions and quietly corrupt the economic
    check while every number still looked plausible.

    So: prefer event_labels.csv (which build_event_dataset already depends on, and
    which is written last so it is the least likely to have been opened by hand),
    fall back to event_features.csv, strip Excel's phantom columns, and parse dates
    with an explicit ISO attempt before allowing any inference.
    """
    art = art or ART
    labels_p = os.path.join(art, "event_labels.csv")
    feats_p = os.path.join(art, "event_features.csv")
    need = ["ticker", "event_date", "abnormal_return_0d", "volume_ratio"]

    last_err = None
    for path in (labels_p, feats_p):
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_csv(path)
        except Exception as e:                      # wrapped cells -> parse error
            last_err = f"{os.path.basename(path)}: {type(e).__name__}: {e}"
            continue

        df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed:")]]
        if any(c not in df.columns for c in need):
            last_err = f"{os.path.basename(path)}: missing {set(need) - set(df.columns)}"
            continue

        d = _parse_dates(df["event_date"], os.path.basename(path), verbose)
        if d is None:
            last_err = f"{os.path.basename(path)}: unparseable event_date"
            continue
        df["event_date"] = d

        before = len(df)
        df = df.dropna(subset=need)
        if verbose and len(df) < before:
            print(f"   (dropped {before - len(df)} damaged row(s) from "
                  f"{os.path.basename(path)})")
        if verbose:
            print(f"   market table: {os.path.basename(path)} ({len(df):,} rows)")
        return df

    raise FileNotFoundError(
        "no usable market-reaction table in artifacts/. "
        f"Last problem: {last_err or 'neither CSV exists'}. "
        "Rebuild with `python rebuild_artifacts.py`.")


def fit_temperature(proba: np.ndarray, y, lo: float = -2.0, hi: float = 2.0) -> float:
    """One-parameter probability calibration, fitted by minimising log loss.

    Averaging a logistic regression with a gradient-boosted tree does not preserve
    calibration even when both members are individually calibrated, and both members
    here are class-balanced, which deliberately pushes probabilities away from the
    true base rates. Measured on out-of-fold dev predictions the raw expected
    calibration error is 0.0344 — the dashboard's "82% confidence" is off by ~3.4
    points on average, and the error is concentrated in exactly the bins that matter
    (high-confidence Spike was right 58% of the time, high-confidence Crash 42%).

    T is fitted on POOLED OUT-OF-FOLD probabilities, so it never sees a prediction the
    model made about its own training data. That also means the final model still
    trains on every event — no data is spent on calibration.

    Dividing every logit in a row by the same T is monotone within the row, so the
    argmax cannot move: macro-F1 and accuracy are bit-identical before and after
    (verified: 0.5338 both ways). This changes only the NUMBER SHOWN, never the class.
    Per-class isotonic was also tested and rejected — it can move the argmax, and it
    made everything worse (ECE 0.0429, macro-F1 0.4723) by memorising the small
    calibration slice. See research/_diag_calibration.py.
    """
    from scipy.optimize import minimize_scalar
    logit = np.log(np.clip(np.asarray(proba, float), 1e-12, 1))
    oh = np.stack([(np.asarray(y) == l).astype(float) for l in LABELS], axis=1)

    def nll(log_t):
        z = logit / np.exp(log_t)
        z = z - z.max(axis=1, keepdims=True)
        q = np.exp(z)
        q /= q.sum(axis=1, keepdims=True)
        return -float(np.mean(np.sum(oh * np.log(np.clip(q, 1e-12, 1)), axis=1)))

    return float(np.exp(minimize_scalar(nll, bounds=(lo, hi), method="bounded").x))


def apply_temperature(proba: np.ndarray, T: float) -> np.ndarray:
    """Rescale probabilities by temperature T. Row-wise monotone: argmax is preserved."""
    if T is None or not np.isfinite(T) or T <= 0:
        return np.asarray(proba, float)
    z = np.log(np.clip(np.asarray(proba, float), 1e-12, 1)) / T
    z = z - z.max(axis=-1, keepdims=True)
    q = np.exp(z)
    return q / q.sum(axis=-1, keepdims=True)


def reliability_table(proba: np.ndarray, y, bins=(0.0, .4, .5, .6, .7, .8, .9, 1.01)):
    """Observed hit rate per stated-confidence band.

    This is what the UI should actually display next to a confidence number: not a
    claim, a measurement. "When this model says 70-80%, it has been right 72.6% of
    the time (n=157)" is honest in a way that "72.6% confident" is not.
    """
    pred = np.array(LABELS)[np.asarray(proba).argmax(1)]
    conf = np.asarray(proba).max(1)
    ok = (pred == np.asarray(y)).astype(float)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.sum() >= 20:
            rows.append({"band": f"{lo:.0%}-{min(hi,1.0):.0%}", "n": int(m.sum()),
                         "stated": round(float(conf[m].mean()), 4),
                         "actual": round(float(ok[m].mean()), 4)})
    ece = float(sum(r["n"] * abs(r["stated"] - r["actual"]) for r in rows)
                / max(sum(r["n"] for r in rows), 1))
    return rows, ece


def _parse_dates(s: pd.Series, label: str, verbose: bool = True):
    """Parse event_date, refusing to guess when the format is ambiguous."""
    txt = s.astype(str).str.strip()

    # ISO is what our own writers emit. Try it exactly, and require ALL rows.
    iso = pd.to_datetime(txt, format="%Y-%m-%d", errors="coerce")
    if iso.notna().all():
        return iso.dt.date

    # Anything else means the file has been through a spreadsheet. A slash format
    # is ambiguous for every day <= 12, so decide it from the rows that are NOT
    # ambiguous rather than trusting pandas' inference on row 0.
    slash = txt.str.match(r"^\d{1,2}/\d{1,2}/\d{4}$")
    if slash.any():
        a = txt[slash].str.split("/", expand=True).astype(int)
        first_gt12, second_gt12 = (a[0] > 12).any(), (a[1] > 12).any()
        if first_gt12 and second_gt12:
            if verbose:
                print(f"   ! {label}: event_date has both >12 in day and month "
                      f"position — file is corrupt, not just reformatted")
            return None
        if not first_gt12 and not second_gt12:
            if verbose:
                print(f"   ! {label}: every event_date is ambiguous (all parts "
                      f"<= 12); refusing to guess day-first vs month-first")
            return None
        dayfirst = first_gt12
        if verbose:
            print(f"   ! {label}: event_date is {'DD/MM/YYYY' if dayfirst else 'MM/DD/YYYY'}"
                  f" — this file has been resaved by Excel. Reparsing; consider "
                  f"`python rebuild_artifacts.py`.")
        out = pd.to_datetime(txt, dayfirst=dayfirst, errors="coerce")
        return None if out.isna().all() else out.dt.date

    out = pd.to_datetime(txt, errors="coerce", format="mixed")
    return None if out.isna().all() else out.dt.date


def economic_check(folds, feats: pd.DataFrame, n_boot: int = 2000, min_n: int = 20):
    """The check that F1 cannot fake: what did the market ACTUALLY do on the
    events the model called Spike vs Crash? If predicted Spikes don't realise a
    higher abnormal return than predicted Crashes, the model has learned nothing
    real, whatever its scores say.

    POOLED OVER ALL FOLDS, and with a bootstrap CI — both learned the hard way.
    An earlier version scored the newest fold alone, where 38 predicted Crashes
    produced a "WRONG ORDERING" verdict. Pooled over 4 folds the ordering is in
    fact correct, so the single-fold verdict was noise being read as a finding.
    Anything this thin needs an interval attached or it will lie in both
    directions.

    Note the CI is bootstrapped over events, which are not fully independent
    (same ticker, overlapping weeks), so read it as indicative, not exact.
    """
    parts = [f["test"].assign(pred=f["y_pred"], fold=f["fold"]) for f in folds]
    ev = pd.concat(parts, ignore_index=True).merge(
        feats[["ticker", "event_date", "abnormal_return_0d", "volume_ratio"]],
        left_on=["primary_ticker", "event_date"], right_on=["ticker", "event_date"],
        how="left")
    matched = ev["abnormal_return_0d"].notna().mean()

    g = ev.groupby("pred")["abnormal_return_0d"]
    out = pd.DataFrame({
        "n_events": g.size(),
        "mean_abn_return_%": g.mean() * 100,
        "median_abn_return_%": g.median() * 100,
        "share_negative": g.apply(lambda x: (x < 0).mean()),
        "mean_volume_ratio": ev.groupby("pred")["volume_ratio"].mean(),
    }).reindex(LABELS)

    print(f"\n── economic sanity check: REALISED abnormal return by PREDICTED class ──")
    print(f"   pooled over {len(folds)} test folds, {len(ev):,} events "
          f"({matched:.1%} matched to realised returns)")
    print(out.to_string(float_format=lambda x: f"{x:.3f}"))

    s = ev.loc[ev["pred"] == "Spike", "abnormal_return_0d"].dropna().to_numpy()
    c = ev.loc[ev["pred"] == "Crash", "abnormal_return_0d"].dropna().to_numpy()
    if len(s) < min_n or len(c) < min_n:
        print(f"\n   too few extreme calls to judge (Spike {len(s)}, Crash {len(c)}; "
              f"need {min_n} each) — no verdict rather than a noisy one.")
        return out

    spread = (s.mean() - c.mean()) * 100
    rng = np.random.default_rng(RANDOM_STATE)
    boot = np.array([rng.choice(s, len(s)).mean() - rng.choice(c, len(c)).mean()
                     for _ in range(n_boot)]) * 100
    lo, hi = np.percentile(boot, [2.5, 97.5])
    per_fold = []
    for f in folds:
        e = ev[ev["fold"] == f["fold"]]
        a = e.loc[e["pred"] == "Spike", "abnormal_return_0d"].dropna()
        b = e.loc[e["pred"] == "Crash", "abnormal_return_0d"].dropna()
        if len(a) >= 5 and len(b) >= 5:
            per_fold.append(a.mean() > b.mean())

    print(f"\n   Spike-minus-Crash spread: {spread:+.3f} pp   "
          f"95% CI [{lo:+.3f}, {hi:+.3f}]   (Spike n={len(s)}, Crash n={len(c)})")
    print(f"   folds with correct ordering: {sum(per_fold)}/{len(per_fold)}")

    # ── net of trading costs ────────────────────────────────────────────────
    # The gross spread is not a return anyone could have earned. Capturing it
    # means a long-Spike / short-Crash book: two legs, each opened and closed, so
    # FOUR one-way fills. At c bps one-way the spread is charged 4c bps = 0.04c pp.
    # Shorting also costs borrow, which is NOT modelled below — so even the 10 bps
    # column is optimistic.
    print(f"\n   net of trading costs (long Spike / short Crash = 4 one-way fills):")
    print(f"     {'one-way':>9} {'round-trip':>11} {'net spread':>12} {'net 95% CI':>22}")
    for bps in COST_BPS_ONE_WAY:
        cost_pp = 4 * bps / 100.0
        tag = "  <- gross" if bps == 0 else ""
        print(f"     {bps:>7.1f}bp {4*bps:>9.1f}bp {spread - cost_pp:>+11.3f}pp "
              f"  [{lo - cost_pp:+.3f}, {hi - cost_pp:+.3f}]{tag}")
    breakeven = spread / 4 * 100
    print(f"     break-even one-way cost: {breakeven:.1f} bps "
          f"({'above' if breakeven > 5 else 'BELOW'} a realistic 5 bps retail fill)")
    if lo - 4 * 5.0 / 100.0 <= 0:
        print(f"     -> at 5 bps one-way the CI still includes zero. The economic "
              f"check supports\n        the model's ORDERING; it does not establish a "
              f"tradeable edge, and this\n        project should not claim one.")

    if spread <= 0:
        print("   -> WRONG ORDERING: predictions are not economically meaningful.")
    elif lo > 0:
        print("   -> ordering correct and the CI excludes zero: the model separates "
              "real up-moves\n      from real down-moves.")
    else:
        print("   -> ordering correct, but the CI includes zero. The direction is "
              "right and\n      consistent across folds; the magnitude is not "
              "resolved at this sample size.")
    return out


def train_final(ev: pd.DataFrame, out_path: str = MODEL_PATH, verbose: bool = True,
                cv=None, folds=None, holdout: dict | None = None,
                holdout_cut=None, decision_alpha: float | None = None):
    """Fit on every labelled event and save the bundle the dashboard loads.
    The CV table is the honest performance estimate; this is the artefact.

    Pass `cv`/`folds` from an earlier evaluate() call to skip refitting the folds
    a second time — main() does, which roughly halves the run.

    `decision_alpha`: if not None, the bundle ships the prior-corrected decision
    rule at this alpha (see prior_corrected_predict), along with the class
    priors measured on ALL of `ev` — the population this final model actually
    trains on, which is not quite the same population any individual CV fold's
    tuned alpha saw, but is the only honest choice for the artefact that will
    actually see brand-new events. If None (default), the bundle serves plain
    argmax — unchanged behaviour from before this rule existed.
    """
    fx = EventFeatures()
    S, D = fx.fit_transform(ev)
    m = _model().fit(S, D, ev["label"].to_numpy())
    if cv is None or folds is None:
        cv, folds = evaluate(ev, verbose=False)

    # Calibrate the displayed confidence on pooled OUT-OF-FOLD probabilities. Costs
    # no training data and cannot change any predicted class — see fit_temperature.
    calib = None
    try:
        oof_p = np.vstack([f["proba"] for f in folds])
        oof_y = np.concatenate([f["y_true"] for f in folds])
        T = fit_temperature(oof_p, oof_y)
        raw_tab, raw_ece = reliability_table(oof_p, oof_y)
        cal_tab, cal_ece = reliability_table(apply_temperature(oof_p, T), oof_y)
        calib = {"temperature": round(T, 4),
                 "ece_raw": round(raw_ece, 4), "ece_calibrated": round(cal_ece, 4),
                 "reliability_raw": raw_tab, "reliability_calibrated": cal_tab,
                 "fitted_on": "pooled out-of-fold dev predictions",
                 "n": int(len(oof_y))}
        if verbose:
            print(f"\n  confidence calibration: T={T:.3f}  "
                  f"ECE {raw_ece:.4f} -> {cal_ece:.4f} "
                  f"(argmax unchanged by construction)")
            for r in cal_tab:
                print(f"    says {r['band']:>7} -> right {r['actual']:.1%} "
                      f"of the time (n={r['n']:,})")
    except Exception as e:
        if verbose:
            print(f"\n  (calibration skipped: {type(e).__name__}: {e})")

    econ = None
    try:
        feats = load_market_table(verbose=False)
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):     # already printed above
            tab = economic_check(folds, feats)
        econ = {"mean_abn_return_pct": {k: (None if pd.isna(v) else round(float(v), 4))
                                        for k, v in tab["mean_abn_return_%"].items()},
                "n_events": {k: int(v) for k, v in tab["n_events"].fillna(0).items()}}
        sp, cr = econ["mean_abn_return_pct"]["Spike"], econ["mean_abn_return_pct"]["Crash"]
        econ["spread_pp"] = None if sp is None or cr is None else round(sp - cr, 4)
    except FileNotFoundError:
        pass
    bundle = {
        "model": m, "features": fx, "labels": LABELS,
        "history": final_history_table(ev),
        "trained_on_events": int(len(ev)),
        "trained_on_articles": int(ev["n_articles"].sum()),
        "date_range": [str(ev["event_date"].min()), str(ev["event_date"].max())],
        "label_counts": ev["label"].value_counts().to_dict(),
        "ensemble_weight": ENSEMBLE_WEIGHT,
        "num_cols": list(NUM_COLS),   # whatever NUM_COLS is right now — after
                                       # build_event_dataset() has already run in
                                       # this process, possibly extended with
                                       # FIN_COLS. load_serving() restores this
                                       # exact list in a fresh process, so the
                                       # bundle is self-describing instead of
                                       # depending on module-global state set by
                                       # coincidence.
        "cv": {"accuracy": float(cv["acc"].mean()),
               "accuracy_baseline": float(cv["acc_base"].mean()),
               "macro_f1": float(cv["macro_f1"].mean()),
               "macro_f1_baseline": float(cv["f1_base"].mean()),
               "macro_f1_sd": float(cv["macro_f1"].std(ddof=1)),
               "macro_f1_per_fold": [float(x) for x in cv["macro_f1"]],
               "accuracy_sd": float(cv["acc"].std(ddof=1)),
               "accuracy_per_fold": [float(x) for x in cv["acc"]],
               "precision_spike": float(cv["prec_spike"].mean()),
               "precision_crash": float(cv["prec_crash"].mean()),
               "acc_at_conf": {str(th): float(cv[f"acc@{th}"].mean()) for th in (0.7, 0.8, 0.9)},
               "coverage_at_conf": {str(th): float(cv[f"cov@{th}"].mean()) for th in (0.7, 0.8, 0.9)},
               "active_at_conf": {str(th): float(cv[f"act@{th}"].mean()) for th in (0.7, 0.8, 0.9)},
               "n_folds": int(len(cv))},
        "economic": econ,
        "calibration": calib,
        "temperature": None if calib is None else calib["temperature"],
        "decision_alpha": decision_alpha,
        "class_priors": (None if decision_alpha is None else
                        {c: float(p) for c, p in
                         zip(m.classes_, _prior_vector(ev["label"].to_numpy(), m.classes_))}),
        "holdout": holdout,
        "holdout_cut": None if holdout_cut is None else str(holdout_cut),
    }
    joblib.dump(bundle, out_path)
    if verbose:
        print(f"\nsaved -> {out_path}  ({len(ev):,} events)")
        if decision_alpha is not None:
            print(f"  serving rule: PRIOR-CORRECTED, alpha={decision_alpha:g} "
                  f"(plain argmax was the default before this run)")
        else:
            print(f"  serving rule: plain argmax (unchanged)")
    return bundle


# ── serving a single news item ──────────────────────────────────────────────
_CACHE: dict = {}


def load_serving(model_path: str = MODEL_PATH):
    """Bundle + latest market context, cached. The context is re-read from the
    parquet so refreshing OHLCV refreshes predictions without retraining.

    Also restores the module-global NUM_COLS from the bundle's own record of
    what it was trained with (see train_final). Without this, a fresh process
    that never called build_event_dataset() (the dashboard, most likely)
    would serve predictions with NUM_COLS at whatever the module-level default
    is — silently different from what the loaded model actually expects if
    that model was trained with FIN_COLS appended. Bundles saved before this
    existed simply have no "num_cols" key, so old bundles keep working exactly
    as before.
    """
    global NUM_COLS
    if "bundle" not in _CACHE:
        bundle = joblib.load(model_path)
        if bundle.get("num_cols"):
            NUM_COLS = list(bundle["num_cols"])
        _CACHE["bundle"] = bundle
        ctx = build_market_context()
        _CACHE["ctx"] = ctx.sort_values("date").groupby("ticker").tail(400).reset_index(drop=True)
    return _CACHE["bundle"], _CACHE["ctx"]


def context_for(ticker: str, as_of: dt.date, ctx: pd.DataFrame) -> dict:
    """Trailing stats for `ticker` as of the most recent session <= as_of.
    Falls back to the latest available row if OHLCV lags the article."""
    sub = ctx[ctx["ticker"] == ticker]
    if sub.empty:
        return {}
    prior = sub[sub["date"] <= as_of]
    row = (prior.iloc[-1] if len(prior) else sub.iloc[-1])
    return {c: row[c] for c in PRE_COLS if c in row.index}


def _serving_row(title, body, source, published, bundle, ctx):
    """Build the one-row frame the model sees at prediction time. Shared by
    predict_news and explain so there is exactly one serving code path."""
    import pipeline_lib as pl

    ticker, all_t, ttype = pl.assign_target(title, body)
    ny_hour = published.hour + published.minute / 60.0
    d = published.date()
    if ny_hour < MARKET_CLOSE_H:
        session = d
        bucket = "pre_market" if ny_hour < MARKET_OPEN_H else "intraday"
    else:
        session, bucket = d + dt.timedelta(days=1), "after_hours"

    row = dict(title=title, description=body, content="", source=source,
               bucket=bucket, ny_hour=ny_hour, dow=float(published.weekday()),
               has_body=bool(body), primary_ticker=ticker)
    if _HAS_SEMANTIC_MODULE and any(c in NUM_COLS for c in FIN_COLS):
        # This bundle was trained WITH sentiment — compute it for this one
        # headline too, or every live prediction would silently see -1.0
        # placeholders (EventFeatures._nums fills missing NUM_COLS that way)
        # where the model actually learned real signal. Falls back to that
        # same -1.0 placeholder, with a warning, if FinBERT can't run on
        # THIS machine even though it could on the training machine —
        # degraded, not crashed.
        try:
            fin_row = add_fin(pd.DataFrame([{"title": title}])).iloc[0]
            row.update({c: float(fin_row[c]) for c in FIN_COLS})
        except Exception as e:
            print(f"  (sentiment scoring failed for this request, using "
                  f"placeholder values: {type(e).__name__}: {e})")
    market = context_for(ticker, session, ctx)
    row.update(market)
    h = bundle["history"]
    h = h[h["primary_ticker"] == ticker]
    row.update({c: (float(h.iloc[0][c]) if len(h) else -1.0) for c in HIST_COLS})
    meta = dict(ticker=ticker, all_tickers=all_t, target_type=ttype,
                session=str(session), bucket=bucket, ny_hour=round(ny_hour, 2),
                has_market_context=bool(market))
    meta.update(_ambiguity_hint(title, body, ttype))
    return pd.DataFrame([row]), meta


def _ambiguity_hint(title: str, body: str, ttype: str) -> dict:
    """Explain an SPY fallback that a user would read as a bug.

    pipeline_lib only attributes an ambiguous company name (Amazon, Intel, Meta,
    Ford, Oracle, Visa, Delta, Block, Square, Gap, Target, Shell) when a finance
    cue word co-occurs — the guard that stops "Amazon rainforest fires" becoming
    an AMZN event. Correct for the corpus, where the article body supplies the
    cue. But a user pasting a BARE headline gets no cue, so
    "Amazon to cut 14,000 jobs" quietly scores as market-wide SPY news.

    Rather than change the attribution rule (it would re-label the whole training
    set), report the near-miss so the UI can say why and what to do about it.
    """
    import pipeline_lib as pl

    if ttype != "market_spy":
        return {}
    hits = [a for a in pl.AMBIGUOUS_ALIASES
            if re.search(rf"\b{re.escape(a)}\b", title or "", re.I)]
    if not hits:
        return {}
    alias = hits[0]
    return {"ambiguous_alias": alias,
            "ambiguous_ticker": pl._ALIAS2TK.get(alias),
            "ambiguous_cues": sorted(pl.FINANCE_CUES)[:8]}


def predict_news(title: str, body: str = "", source: str = "unknown",
                 published: dt.datetime | None = None, model_path: str = MODEL_PATH):
    """Classify ONE news item end to end: detect the ticker from the title, pull
    that ticker's pre-publication market context, build features, predict.

    Returns the ticker, the predicted label, per-class probabilities, confidence,
    and which trading session the prediction refers to.

    The probabilities are temperature-calibrated when the bundle carries a
    temperature (see fit_temperature). That rescaling is row-wise monotone, so the
    label is exactly what the uncalibrated model would have said — only the number
    changes, and it changes toward the measured hit rate. `reliability` is returned
    alongside so a caller can show what that confidence band has actually delivered
    instead of asking anyone to trust the percentage.
    """
    bundle, ctx = load_serving(model_path)
    published = published or dt.datetime.now()
    df, meta = _serving_row(title, body, source, published, bundle, ctx)
    S, D = bundle["features"].transform(df)
    proba = bundle["model"].predict_proba(S, D)[0]
    classes = list(bundle["model"].classes_)
    return _finalise_prediction(proba, classes, meta, bundle)


def _finalise_prediction(proba: np.ndarray, classes: list, meta: dict,
                         bundle: dict) -> dict:
    """Apply the bundle's temperature and attach the measured reliability band.

    Used by BOTH serving entry points. predict_news() and explain() previously each
    read `predict_proba` and formatted their own confidence, which is how a UI ends up
    showing two different numbers for one headline; the dashboard calls explain(), so
    calibrating only predict_news() would have left the actual UI uncalibrated.

    Decision rule: if the bundle carries a `decision_alpha`, the LABEL (argmax) is
    chosen with the prior-corrected rule, applied to the RAW proba — before
    temperature scaling, since temperature is row-wise monotone and correction is
    not, so order matters. The DISPLAYED probabilities are still the temperature
    -calibrated ones either way; only which class wins argmax can change. A bundle
    with no decision_alpha (every bundle saved before this option existed) behaves
    exactly as it always did — this is opt-in per bundle, not a global behaviour
    change.
    """
    proba = np.asarray(proba, float)
    alpha = bundle.get("decision_alpha")
    priors = bundle.get("class_priors")
    classes = list(classes)
    if alpha is not None and priors:
        prior_vec = np.array([priors.get(c, 1e-6) for c in classes])
        winner = prior_corrected_predict(proba[None, :], classes, prior_vec, alpha)[0]
        top = classes.index(winner)
    else:
        top = int(np.argmax(proba))

    T = bundle.get("temperature")
    if T:
        proba = apply_temperature(proba[None, :], T)[0]
    conf = float(proba[top])
    band = None
    for r in (bundle.get("calibration") or {}).get("reliability_calibrated", []):
        lo, hi = (float(x.strip("%")) / 100 for x in r["band"].split("-"))
        if lo <= conf < hi + 1e-9:
            band = r
    meta.update(label=classes[top], confidence=conf,
                proba={classes[i]: float(proba[i]) for i in range(len(classes))},
                calibrated=bool(T), reliability=band,
                decision_rule=("prior_corrected" if alpha is not None else "argmax"))
    return meta


def explain(title: str, body: str = "", top: int = 12, model_path: str = MODEL_PATH,
            source: str = "unknown", published: dt.datetime | None = None):
    """Which features pushed the prediction toward its class.

    Read from the LINEAR ensemble member only, where contribution is exactly
    coef[class, j] * x[j]. The tree member's 35% share is not decomposed here, so
    treat this as "why the linear half voted that way", not a full account.
    """
    bundle, ctx = load_serving(model_path)
    published = published or dt.datetime.now()
    df, meta = _serving_row(title, body, source, published, bundle, ctx)
    fx = bundle["features"]
    S, D = fx.transform(df)
    ens = bundle["model"]
    proba = ens.predict_proba(S, D)[0]
    classes = list(ens.classes_)
    meta = _finalise_prediction(proba, classes, meta, bundle)

    lr = ens.lr
    ci = list(lr.classes_).index(meta["label"])
    names = fx.feature_names()
    coo = S.tocoo()
    contrib = [(names[j], float(lr.coef_[ci, j] * v)) for j, v in zip(coo.col, coo.data)]
    contrib.sort(key=lambda x: -abs(x[1]))
    return meta, contrib[:top]


def main(argv=None):
    import argparse

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description="Train and honestly evaluate the event-level Spike/Neutral/Crash model.")
    ap.add_argument("--all", action="store_true",
                    help="cross-validate on EVERY event including the holdout window. "
                         "Reproduces the pre-holdout number; not for model selection.")
    ap.add_argument("--holdout", action="store_true",
                    help="also read the LOCKED holdout once and log the read. "
                         "Do this at the END, after all variants are settled.")
    ap.add_argument("--holdout-days", type=int, default=HOLDOUT_DAYS)
    ap.add_argument("--note", default="", help="recorded in artifacts/holdout_log.json")
    ap.add_argument("--no-save", action="store_true", help="skip writing the joblib bundle")
    ap.add_argument("--alpha-mode", choices=["off", "tune"], default="off",
                    help="off (default): plain argmax, unchanged behaviour. "
                         "tune: also fit+report the prior-corrected decision "
                         "rule per fold, and if selected (see --use-alpha) "
                         "embed a production alpha in the saved bundle.")
    ap.add_argument("--use-alpha", action="store_true",
                    help="with --alpha-mode tune: actually SHIP the prior-"
                         "corrected rule in the saved model (median of the "
                         "per-fold tuned alphas). Without this flag, tune mode "
                         "only REPORTS the comparison — the saved bundle still "
                         "serves plain argmax. Off by default so turning this "
                         "on is always a deliberate choice, never a side effect "
                         "of just wanting to see the numbers.")
    args = ap.parse_args(argv)

    print("=" * 78)
    print("EVENT-LEVEL ENSEMBLE — company news, with pre-event market context")
    print("=" * 78)
    ev = build_event_dataset()
    dev, hold, cut = split_holdout(ev, args.holdout_days)

    scope = ev if args.all else dev
    print(f"\n{'─' * 78}\n  CROSS-VALIDATION on "
          f"{'ALL events (holdout INCLUDED — selection-contaminated)' if args.all else 'DEV only'}"
          f"  ({len(scope):,} events)\n{'─' * 78}")
    cv, folds = evaluate(scope, alpha_mode=args.alpha_mode)

    prod_alpha = None
    if args.alpha_mode == "tune" and args.use_alpha:
        prod_alpha = float(np.median(cv["alpha"]))
        print(f"\n  --use-alpha: shipping prior-corrected rule in the saved "
              f"bundle, alpha={prod_alpha:g} (median of per-fold tuned values "
              f"{sorted(cv['alpha'].tolist())})")
    elif args.alpha_mode == "tune":
        print(f"\n  --alpha-mode tune ran WITHOUT --use-alpha: the comparison "
              f"above is informational only.\n  The saved bundle (if any) still "
              f"serves plain argmax. Pass --use-alpha to actually ship the "
              f"corrected rule.")

    try:
        economic_check(folds, load_market_table())
    except FileNotFoundError as e:
        print(f"(skipping economic check — {e})")

    hres = None
    if args.holdout:
        hres = holdout_eval(dev, hold, note=args.note or "event_model.py --holdout")
    else:
        print(f"\n  the locked holdout ({len(hold):,} events after {cut}) was NOT read.")
        print(f"  Read it once, at the end:  python event_model.py --holdout")

    if not args.no_save:
        # The served artefact is fitted on EVERY event. That is correct — at serving
        # time all history is legitimately available — but it means the bundle's `cv`
        # block is the honest estimate, not something measured on the saved weights.
        train_final(ev, cv=cv, folds=folds, holdout=hres, holdout_cut=cut,
                   decision_alpha=prod_alpha)


if __name__ == "__main__":
    # Delegate through the IMPORTED module rather than running main() here.
    #
    # Why: `python event_model.py` makes this file the __main__ module, so pickle
    # tags EventFeatures/Ensemble as "__main__.EventFeatures". The saved joblib
    # bundle then only loads inside another `python event_model.py` process —
    # dashboard.py, which does `import event_model`, died with
    #     AttributeError: Can't get attribute 'Ensemble' on <module '__main__'>
    # Re-importing under the real name means the classes pickle as
    # "event_model.Ensemble" and the bundle loads anywhere.
    #
    # Setting __module__ by hand does NOT work: pickle re-imports the module and
    # checks the class it finds `is` the one being pickled, which fails across
    # the two module objects. The double import is cheap — module level is
    # nothing but imports and constants.
    import event_model

    event_model.main()
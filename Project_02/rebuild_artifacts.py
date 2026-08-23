"""
rebuild_artifacts.py
=====================
One-shot rebuild of every derived artifact, using the time-aware event
attribution from candidates_lib (see that module's docstring for why).

Run:  python rebuild_artifacts.py

Writes to artifacts/:
    unified_articles.parquet      every article, real clock time where known
    articles_with_events.parquet  + event_date (hybrid session rule)
    event_features.csv            market-reaction features per event
    event_labels.csv              Spike / Neutral / Crash per event
    cluster_models.joblib         fitted scalers + KMeans, per regime
"""
from __future__ import annotations

import datetime as dt
import os
import sys

import joblib
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

import pipeline_lib as pl
import candidates_lib as cl
from feature_engineering import build_features
from ohlcv_loader import load_ohlcv
from clustering_labels import fit_clusters

ART = pl.ARTIFACTS_DIR
UNIFIED = os.path.join(ART, "unified_articles.parquet")


def main(reuse_unified: bool = True):
    os.makedirs(ART, exist_ok=True)

    # ── 1. articles ─────────────────────────────────────────────────────────
    if reuse_unified and os.path.exists(UNIFIED):
        print("── loading artifacts/unified_articles.parquet ──")
        uni = pd.read_parquet(UNIFIED)
        print(f"  {len(uni):,} articles")
    else:
        print("── building unified article table ──")
        cand = cl.map_candidate_targets(cl.load_candidates())
        scraped = pl.map_targets(pl.stream_load_clean(verbose=False), verbose=False)
        uni = cl.build_unified_articles(scraped, cand)
        uni.to_parquet(UNIFIED, index=False)

    # ── 2. time-aware events ────────────────────────────────────────────────
    print("\n── attributing articles to trading sessions (hybrid rule) ──")
    sessions = pl.nyse_sessions(uni["publish_date"].min() - dt.timedelta(days=5),
                                uni["publish_date"].max() + dt.timedelta(days=25))
    art, events = cl.build_events_timeaware(uni, sessions)
    art.to_parquet(os.path.join(ART, "articles_with_events.parquet"), index=False)

    # ── 3. market-reaction features ─────────────────────────────────────────
    print("\n── building market-reaction features ──")
    feats = build_features(events, ohlcv=load_ohlcv(), verbose=True)
    feats.to_csv(os.path.join(ART, "event_features.csv"), index=False)

    # ── 4. Spike / Neutral / Crash labels ───────────────────────────────────
    print("\n── clustering into Spike / Neutral / Crash (per regime) ──")
    labeled, models = fit_clusters(feats, k=3, verbose=True)
    labeled.to_csv(os.path.join(ART, "event_labels.csv"), index=False)
    joblib.dump(models, os.path.join(ART, "cluster_models.joblib"))

    print("\n── done ──")
    for f in ("unified_articles.parquet", "articles_with_events.parquet",
              "event_features.csv", "event_labels.csv", "cluster_models.joblib"):
        p = os.path.join(ART, f)
        print(f"  {f:32} {os.path.getsize(p)/1e6:>8.1f} MB")


if __name__ == "__main__":
    main(reuse_unified="--rebuild-unified" not in sys.argv)

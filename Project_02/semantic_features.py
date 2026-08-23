"""
semantic_features.py
=====================
FinBERT sentiment features — the direction signal TF-IDF cannot learn from
~250-300 Spike/Crash training examples against a 12,000+ word vocabulary.

WHY THIS IS A SEPARATE MODULE, NOT PART OF event_model.py
-----------------------------------------------------------
_semantic_feature.py (the research sweep that found this fix) already imports
event_model as em. If event_model.py imported _semantic_feature.py back, that
would be a circular import. This module has no dependency on event_model at
all, so both event_model.py (production) and _semantic_feature.py (research)
import it, and there is exactly one implementation of the scoring logic
shared between them — the same property _serving_row() already protects for
the rest of the feature pipeline.

WHY THIS IS NOT LEAKAGE
------------------------
FinBERT (ProsusAI/finbert) was fine-tuned on Financial PhraseBank, a public
sentiment-annotated corpus of financial sentences. It has never seen this
project's labels, this project's price data, or the abnormal returns the
labels are derived from. It maps text -> sentiment; sentiment is an input,
not a function of the outcome.

KNOWN LIMITATION, kept visible rather than hidden
---------------------------------------------------
FinBERT reads "crush expectations" as harm (negative), not "crushed it"
(positive) — verified directly, not assumed. A headline like "Tesla
deliveries crush expectations" may still score as sentiment-negative even
though the intended meaning is bullish. This caps what the feature can do on
that specific phrasing; it does not invalidate it elsewhere.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(_HERE, "artifacts")
CACHE_PATH = os.path.join(ARTIFACTS_DIR, "finbert_cache.joblib")
MODEL_NAME = "ProsusAI/finbert"
BATCH = 64
MAXLEN = 64          # a headline; anything longer is a body and gets truncated anyway

# Aggregations over the headlines belonging to one event. Means describe the
# session's overall tone; max/min describe its most extreme single headline,
# which is what actually moves a stock when four other headlines that day
# were routine. For a live serving row (one headline), mean == max == min —
# the degenerate case is intentional, not a bug.
FIN_COLS = ["fin_pos", "fin_neg", "fin_neu", "fin_score",
            "fin_pos_max", "fin_neg_max", "fin_score_min", "fin_score_max",
            "fin_absmax", "fin_n"]

_cache = None
_tok = _mdl = None
_available: bool | None = None   # tri-state: None = not yet checked


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        import joblib
        _cache = joblib.load(CACHE_PATH) if os.path.exists(CACHE_PATH) else {}
    return _cache


def _save_cache() -> None:
    import joblib
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    joblib.dump(_cache, CACHE_PATH)


def _load_model():
    global _tok, _mdl
    if _mdl is None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
        _tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        _mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        _mdl.eval()
        # id2label is {0:'positive',1:'negative',2:'neutral'} for this checkpoint;
        # read it rather than assume, because a different checkpoint or a future
        # version could silently swap the order and invert every score.
        order = [None, None, None]
        for i, lab in _mdl.config.id2label.items():
            order[{"positive": 0, "negative": 1, "neutral": 2}[lab.lower()]] = int(i)
        _mdl._pnn_order = order
    return _tok, _mdl


def available() -> bool:
    """True if FinBERT can actually be loaded on this machine. Checked once
    and cached, so a missing torch/transformers install degrades this
    feature off gracefully instead of crashing the whole pipeline — the
    caller decides what to do when this is False (event_model.py falls back
    to training/serving without sentiment columns)."""
    global _available
    if _available is None:
        try:
            _load_model()
            _available = True
        except Exception as e:
            print(f"  (FinBERT unavailable — sentiment features disabled: "
                  f"{type(e).__name__}: {e})")
            _available = False
    return _available


def score_texts(texts, verbose: bool = False) -> np.ndarray:
    """FinBERT (positive, negative, neutral) for each string, memoised on
    disk and keyed on exact text, so training and serving share the cache
    and a repeated headline is only ever scored once."""
    import torch
    cache = _load_cache()
    todo = sorted({t for t in texts if t and t not in cache})
    if todo:
        tok, mdl = _load_model()
        n = len(todo)
        if verbose:
            print(f"    scoring {n:,} new texts with FinBERT ...", flush=True)
        for i in range(0, n, BATCH):
            chunk = todo[i:i + BATCH]
            with torch.no_grad():
                b = tok(chunk, padding=True, truncation=True, max_length=MAXLEN,
                        return_tensors="pt")
                p = torch.softmax(mdl(**b).logits, -1).numpy()
            for t, row in zip(chunk, p[:, mdl._pnn_order]):
                cache[t] = row.astype(np.float32)
            if verbose and (i // BATCH) % 25 == 0:
                print(f"      {min(i + BATCH, n):,}/{n:,}", flush=True)
        _save_cache()
    z = np.zeros(3, dtype=np.float32)
    return np.vstack([cache.get(t, z) for t in texts])


def add_fin(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Add FIN_COLS to an event-shaped frame with a `title` column.

    An event's `title` is every headline for that (ticker, session) joined
    with ' || '. Each headline is scored separately and then aggregated,
    rather than scoring the joined string, because FinBERT truncates at 64
    tokens and a 5-headline event would lose most of itself.
    """
    df = df.copy()
    parts = (df["title"].fillna("").astype(str)
             .str.split(r"\s*\|\|\s*").apply(
                 lambda xs: [x.strip() for x in xs if x and x.strip()]))
    flat = [t for xs in parts for t in xs]
    score_texts(flat, verbose=verbose)
    cache = _load_cache()

    rows = []
    for xs in parts:
        if not xs:
            rows.append([0.0] * 9 + [0])
            continue
        P = np.vstack([cache.get(t, np.zeros(3, np.float32)) for t in xs])
        pos, neg, neu = P[:, 0], P[:, 1], P[:, 2]
        s = pos - neg                      # signed tone, -1 bearish .. +1 bullish
        rows.append([pos.mean(), neg.mean(), neu.mean(), s.mean(),
                     pos.max(), neg.max(), s.min(), s.max(),
                     s[np.abs(s).argmax()], len(xs)])
    df[FIN_COLS] = pd.DataFrame(rows, index=df.index, columns=FIN_COLS)
    return df
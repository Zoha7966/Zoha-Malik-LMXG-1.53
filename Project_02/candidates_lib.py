"""
candidates_lib.py
==================
Brings the `filtered_candidates/` GDELT dump into the pipeline. That folder is
far more valuable than it looks, and it fixes the single worst limitation of
news_dataset.csv.

WHAT IT CONTAINS
----------------
10 CSVs (Al Jazeera, BBC, CBS News, CNBC, CNN, Deutsche Welle, Euronews,
NBC News, NPR, The Guardian) — 263,676 unique URLs, 2025-08-18 -> 2026-08-19,
columns: gdelt_date, source, domain, outlet_name, title, description, url,
language. All English.

WHY IT MATTERS (three separate wins, measured — see docs at the bottom)
----------------------------------------------------------------------
1. REAL PUBLICATION CLOCK TIME.
   news_dataset.csv's `publish_time_ny` is date-only: 100% of its timestamps sit
   at exactly 19:00 EST / 20:00 EDT, the fingerprint of a bare date parsed as UTC
   midnight and converted to New York. There is no hour information in it at all.
   `gdelt_date` is a genuine timestamp (only 14.6% land on minute 0, and the NY
   hour histogram peaks 06:00-13:00 like a real newsroom day).

   That lets us fix a correctness bug, not just add a feature. 21% of company
   articles are published AFTER the 16:00 close. The date-only rule attributes
   them to a session that had already finished — so the "reaction" being labelled
   happened BEFORE the news existed. Those articles are mostly *reporting* the
   move ("Nvidia fell 5% as chip stocks slid"), and a classifier trained on them
   learns to recognise past-tense market prose instead of predicting anything.
   Measured per bucket, mean |abnormal return| is:

       pre_market  (<09:30)   same session 2.038%   next session 1.613%
       intraday (09:30-16)    same session 2.135%   next session 1.713%
       after_hours  (>=16)    same session 1.825%   next session 2.159%   <--

   Pre-market and intraday news belongs to the same session (which is what the
   old rule already did, correctly, for 79% of rows). After-hours news belongs
   to the NEXT session, and is 18% more strongly linked to it. Hence the hybrid
   rule in `attribute_session`.

2. 3.8x MORE COMPANY TRAINING ROWS, WITH NO EXTRA SCRAPING.
   Company-in-title articles: 2,393 in the scraped set, 9,130 in the candidate
   pool (70 tickers), because the pool covers outlets and days the scrape missed.
   Company events go 1,347 -> ~4,000. This is the regime where real signal lives,
   and it was the most data-starved part of the project.

3. A CLEAN `description` FIELD (99.8% present, median 130 chars).
   An editor-written standfirst — denser in signal than the article body's lead,
   which is often boilerplate. It also gives summarize.py a free reference
   summary for the extractive fallback.

HONEST CAVEATS (state these in the write-up)
--------------------------------------------
- `gdelt_date` is GDELT's first-seen time, not the publisher's byline time. It
  trails real publication by minutes to about an hour. That is fine for
  pre-market / intraday / after-hours bucketing, which is all we need; it is NOT
  precise enough for minute-level alignment — and minute alignment is impossible
  here anyway, because the OHLCV is daily bars.
- Coverage is uneven. URL match rate against the scraped set is 33.6% overall but
  varies hugely by outlet: CNBC 90.4%, CNN 76.3%, NBC 62.7%, NPR 41.8%,
  BBC 6.8%, and 0% for Fox News / AP / The Independent / NY Post / France24
  (no candidate file exists for those). Articles with no match keep a date-only
  timestamp and are marked bucket="unknown" rather than being guessed at.
- Candidate-only rows have title + description but NO article body. They are
  usable (the ablation shows they help) but they are not full-text rows, and
  `has_body` records the difference.
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import re

import numpy as np
import pandas as pd

import pipeline_lib as pl

CANDIDATES_DIR = os.path.join(pl.PROJECT_DIR, "filtered_candidates")
NY_TZ = "America/New_York"

MARKET_OPEN_H = 9.5      # 09:30 ET
MARKET_CLOSE_H = 16.0    # 16:00 ET


# ── url normalisation (the join key) ────────────────────────────────────────
def norm_url(u: pd.Series) -> pd.Series:
    """Canonical form for joining scraped rows to candidate rows: drop scheme,
    drop www., drop query/fragment, drop trailing slash, lowercase. Without this
    the match rate collapses (the same article appears with and without
    tracking params)."""
    s = u.astype(str).str.strip().str.lower()
    s = s.str.replace(r"^https?://", "", regex=True)
    s = s.str.replace(r"^www\.", "", regex=True)
    s = s.str.split("?").str[0].str.split("#").str[0]
    return s.str.rstrip("/")


def session_bucket(ny_hour: float) -> str:
    if ny_hour < MARKET_OPEN_H:
        return "pre_market"
    if ny_hour < MARKET_CLOSE_H:
        return "intraday"
    return "after_hours"


def attribute_session(ny_date: dt.date, ny_hour: float | None,
                      sessions: pd.DatetimeIndex, session_set: set) -> dt.date | None:
    """Which trading session can this article actually affect?

    Hybrid rule, justified by the measurements in the module docstring:
      - clock time known and before the 16:00 close on a trading day -> that day
      - clock time known and at/after the close                      -> next session
      - clock time unknown (no GDELT match)                          -> first
        session on/after the publish date (the original date-only behaviour;
        we do not invent an hour we don't have)
    """
    if ny_date is None or pd.isna(ny_date):
        return None
    if ny_hour is None or (isinstance(ny_hour, float) and np.isnan(ny_hour)):
        return pl.next_session_on_or_after(ny_date, sessions)
    if ny_hour < MARKET_CLOSE_H and ny_date in session_set:
        return ny_date
    return pl.next_session_on_or_after(ny_date + dt.timedelta(days=1), sessions)


# ── loading ─────────────────────────────────────────────────────────────────
def load_candidates(candidates_dir: str = CANDIDATES_DIR,
                    verbose: bool = True) -> pd.DataFrame:
    """Read every filtered_candidates/*.csv into one frame, deduped by
    normalised URL (keeping the EARLIEST gdelt_date, i.e. first sighting)."""
    files = sorted(glob.glob(os.path.join(candidates_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"no CSVs found in {candidates_dir}")

    frames = []
    for f in files:
        d = pd.read_csv(f, encoding="utf-8-sig", on_bad_lines="skip", engine="python")
        d["_file"] = os.path.basename(f)
        frames.append(d)
    cand = pd.concat(frames, ignore_index=True)

    cand["gdelt_date"] = pd.to_datetime(cand["gdelt_date"], errors="coerce", utc=True)
    cand = cand[cand["gdelt_date"].notna() & cand["url"].notna()]
    for c in ("title", "description", "source"):
        cand[c] = cand[c].fillna("").astype(str).map(pl.clean_text)

    cand["ukey"] = norm_url(cand["url"])
    cand = (cand.sort_values("gdelt_date")
                .drop_duplicates("ukey", keep="first")
                .reset_index(drop=True))

    ny = cand["gdelt_date"].dt.tz_convert(NY_TZ)
    cand["ny_datetime"] = ny
    cand["ny_date"] = ny.dt.date
    cand["ny_hour"] = ny.dt.hour + ny.dt.minute / 60.0
    cand["dow"] = ny.dt.dayofweek
    cand["bucket"] = cand["ny_hour"].map(session_bucket)

    if verbose:
        print(f"  candidate files: {len(files)}")
        print(f"  candidate rows (unique url): {len(cand):,}")
        print(f"  range: {cand['ny_date'].min()} -> {cand['ny_date'].max()}")
        print(f"  outlets: {cand['source'].nunique()}")
        print(f"  bucket mix: {cand['bucket'].value_counts().to_dict()}")
    return cand


def map_candidate_targets(cand: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Run the SAME company-in-title-else-SPY rule used on the scraped set, so
    the two sources are labelled by identical logic. Text passed as
    (title, description) — description stands in for the body we don't have."""
    out = cand.copy()
    res = [pl.assign_target(t, d) for t, d in zip(out["title"], out["description"])]
    out["primary_ticker"] = [r[0] for r in res]
    out["all_tickers"] = [r[1] for r in res]
    out["target_type"] = [r[2] for r in res]
    if verbose:
        print(f"  target_type: {out['target_type'].value_counts().to_dict()}")
    return out


# ── the unified article table ───────────────────────────────────────────────
_TITLE_PUNCT = re.compile(r"[^a-z0-9 ]+")
_TITLE_WS = re.compile(r"\s+")
STORY_MIN_CHARS = 20


def norm_title(s: pd.Series) -> pd.Series:
    """Lower-case, de-smart-quote, strip punctuation, squeeze whitespace.

    Deliberately NOT fuzzy. Exact match on a normalised title catches the same wire
    story republished verbatim by several outlets, which is the case that actually
    occurs in this corpus. Fuzzy matching (shingles, embeddings) would also merge
    genuinely different articles about the same subject on the same day, and those
    carry real independent information.
    """
    s = s.fillna("").astype(str).str.lower()
    s = s.str.translate(str.maketrans("‘’“”–—",
                                      "''\"\"--"))
    s = s.str.replace(_TITLE_PUNCT, " ", regex=True)
    return s.str.replace(_TITLE_WS, " ", regex=True).str.strip()


def story_dedup(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Keep the EARLIEST copy of each story; drop later republications.

    A `ukey` (normalised URL) dedup only removes the same article fetched twice. It
    does nothing about one wire story appearing under five outlets' URLs, which is
    the common case here. Those copies inflate n_articles, repeat the same tokens
    into the TF-IDF for one event, and — worse — the *later* copies can carry a
    timestamp on the far side of a session boundary, so one story ends up attributed
    to two sessions with two different labels.

    Ordering: (publish_date, ny_hour), with an unknown hour sorted LAST. If we never
    knew the clock time we cannot claim that copy was first, so a copy we can place
    in time wins the tie. Titles shorter than STORY_MIN_CHARS after normalisation are
    left alone — "market wrap" is not a story key.

    MEASURED COST: -0.46% macro-F1 on the company model (0.5258 -> 0.5234, events
    4,101 -> 4,041); see artifacts/sensitivity_story_dedup.csv. It is applied anyway,
    because keeping the first-published copy is the correct treatment of duplicated
    stories and a 0.5% metric change is not a reason to keep known duplicates.
    """
    d = df.copy()
    d["_tkey"] = norm_title(d["title"])
    d["_h"] = pd.to_numeric(d.get("ny_hour"), errors="coerce").fillna(99.0)
    d["_d"] = pd.to_datetime(d["publish_date"], errors="coerce")
    long_enough = d["_tkey"].str.len() >= STORY_MIN_CHARS

    keepers = (d[long_enough].sort_values(["_tkey", "_d", "_h"])
                             .drop_duplicates("_tkey", keep="first").index)
    keep_mask = (~long_enough) | d.index.isin(keepers)
    out = d[keep_mask].drop(columns=["_tkey", "_h", "_d"]).reset_index(drop=True)

    if verbose:
        n = len(df) - len(out)
        print(f"    story dedup (normalised title, keep earliest): "
              f"-{n:,} rows ({n/max(len(df),1):.1%}) -> {len(out):,}")
    return out


def build_unified_articles(scraped: pd.DataFrame,
                           cand: pd.DataFrame | None = None,
                           include_candidate_only: bool = True,
                           dedup_stories: bool = True,
                           verbose: bool = True) -> pd.DataFrame:
    """Union the scraped articles (full body) with the candidate rows
    (title + description, real timestamp), and attach the real clock time to
    scraped rows wherever a URL match exists.

    `scraped` is the output of pl.map_targets(pl.stream_load_clean()) — it must
    already carry primary_ticker / target_type / publish_date.

    Returns one row per article with:
      article_id, source, title, description, content, url, ukey,
      publish_date (NY), ny_hour (NaN if unknown), bucket, dow,
      time_source ("gdelt" | "date_only"), has_body,
      primary_ticker, target_type
    """
    if cand is None:
        cand = map_candidate_targets(load_candidates(verbose=verbose), verbose=verbose)

    sc = scraped.copy()
    sc["ukey"] = norm_url(sc["url"])
    if "description" not in sc.columns:
        sc["description"] = ""

    # 1. enrich scraped rows with the real timestamp where we have one
    cols = ["ukey", "ny_date", "ny_hour", "dow", "bucket", "description"]
    enriched = sc.merge(cand[cols].rename(columns={"description": "cand_description"}),
                        on="ukey", how="left")
    matched = enriched["ny_hour"].notna()

    # Prefer GDELT's NY date when we have it — it is a real timestamp rather than
    # a date recovered from a UTC-midnight artefact.
    enriched["publish_date"] = np.where(matched, enriched["ny_date"],
                                        enriched["publish_date"])
    enriched["description"] = np.where(
        enriched["description"].astype(str).str.len() > 0,
        enriched["description"], enriched["cand_description"].fillna(""))
    enriched["time_source"] = np.where(matched, "gdelt", "date_only")
    enriched["has_body"] = True
    enriched = enriched.drop(columns=["cand_description", "ny_date"])

    parts = [enriched]

    # 2. add candidate rows that were never scraped (title + description only)
    if include_candidate_only:
        unseen = cand[~cand["ukey"].isin(set(sc["ukey"]))].copy()
        unseen = unseen.rename(columns={"ny_date": "publish_date"})
        unseen["content"] = ""
        unseen["author"] = ""
        unseen["time_source"] = "gdelt"
        unseen["has_body"] = False
        unseen["article_id"] = [f"C{i:06d}" for i in range(len(unseen))]
        parts.append(unseen)

    keep = ["article_id", "source", "title", "description", "content", "url", "ukey",
            "publish_date", "ny_hour", "dow", "bucket", "time_source", "has_body",
            "primary_ticker", "target_type"]
    out = pd.concat([p.reindex(columns=keep) for p in parts], ignore_index=True)

    # A URL can appear in both halves only via a normalisation miss; be strict.
    out = out.drop_duplicates("ukey", keep="first").reset_index(drop=True)
    out["bucket"] = out["bucket"].fillna("unknown")

    # Then the story-level pass: same headline, different outlet/URL -> keep the
    # first published copy. See story_dedup's docstring for the measured cost.
    if dedup_stories:
        out = story_dedup(out, verbose=verbose)

    if verbose:
        print(f"\n  unified articles: {len(out):,}")
        print(f"    with full body      : {out['has_body'].sum():,}")
        print(f"    with real clock time: {(out['time_source']=='gdelt').sum():,} "
              f"({(out['time_source']=='gdelt').mean():.1%})")
        print(f"    target_type: {out['target_type'].value_counts().to_dict()}")
        print(f"    bucket     : {out['bucket'].value_counts().to_dict()}")
    return out


def build_events_timeaware(unified: pd.DataFrame, sessions: pd.DatetimeIndex,
                           verbose: bool = True):
    """Same contract as pl.build_events, but uses the hybrid clock-aware session
    rule so after-hours news is attributed to the session it can actually move.

    Returns (articles_with_event, events_df).
    """
    session_set = set(pd.DatetimeIndex(sessions).date)
    art = unified.copy()
    art["event_date"] = [
        attribute_session(d, h, sessions, session_set)
        for d, h in zip(art["publish_date"], art["ny_hour"])
    ]
    art = art[art["event_date"].notna()].reset_index(drop=True)

    events = (art.groupby(["primary_ticker", "event_date"])
                 .agg(n_articles=("article_id", "count"),
                      article_ids=("article_id", list))
                 .reset_index()
                 .rename(columns={"primary_ticker": "ticker"}))

    if verbose:
        moved = (art["bucket"] == "after_hours").sum()
        print(f"  articles with a valid event day: {len(art):,}")
        print(f"    of which after-hours, rolled to the NEXT session: {moved:,} "
              f"({moved/max(1,len(art)):.1%})")
        print(f"  unique (ticker, event_date) events: {len(events):,}")
    return art, events


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    print("── loading candidates ──")
    cand = map_candidate_targets(load_candidates())
    print("\n── loading scraped set ──")
    scraped = pl.map_targets(pl.stream_load_clean(verbose=False), verbose=False)
    print(f"  scraped articles: {len(scraped):,}")

    print("\n── unified ──")
    uni = build_unified_articles(scraped, cand)
    os.makedirs(pl.ARTIFACTS_DIR, exist_ok=True)
    uni.to_parquet(os.path.join(pl.ARTIFACTS_DIR, "unified_articles.parquet"), index=False)
    print(f"\nsaved -> artifacts/unified_articles.parquet")

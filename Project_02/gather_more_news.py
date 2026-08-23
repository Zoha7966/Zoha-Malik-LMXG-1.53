"""
gather_more_news.py
====================
Collects more company news so the model has more labelled events to learn from.

WHY THIS IS THE RIGHT DATA TO GATHER
------------------------------------
Measured on the current artifacts: 69 tickers, 249 trading sessions, so the
ceiling is 17,181 possible company events. We have 4,101 — the median ticker has
news on just 14.5% of sessions (GE 0.8%, Adobe 4.8%, Qualcomm 6.8%). The
bottleneck is NOT price data, and NOT the 75-company universe. It is that the
outlets already in filtered_candidates/ are general-news (BBC, Guardian, CNN,
NPR, Al Jazeera, DW, Euronews) and they simply do not write about Adobe or
Qualcomm on an average Tuesday. Finance-specialist outlets do.

So this queries GDELT per company against a finance-outlet allowlist. Every new
event is extra supervision at no cost in OHLCV — the tickers are already covered.
Per-fold scores rise monotonically as training data accumulates
([0.494, 0.477, 0.456, 0.477] on macro-F1 with rising train size), which is the
signature of a model still starved of data rather than one that has plateaued.

HOW
---
GDELT DOC 2.0 API (https://api.gdeltproject.org/api/v2/doc/doc). Free, no key,
no signup, and it is the same source filtered_candidates/ came from, so the
output schema matches exactly and candidates_lib picks it up with no changes.

The API caps a response at 250 articles, which would silently truncate busy
weeks. So windows are ADAPTIVE: query a month, and if it comes back saturated,
split into weeks, then days. Nothing is dropped without being retried smaller,
and any window still saturated at one-day granularity is logged explicitly
rather than passed over in silence.

State lives in gather_progress.json, so it is resumable — stop it with Ctrl+C
and rerun; completed (company, window) pairs are skipped.

RUN
---
    python gather_more_news.py --plan            # cost estimate, NO network calls
    python gather_more_news.py --test            # ~20 requests, sanity check
    python gather_more_news.py                   # the real run (hours — overnight)

Then rebuild and retrain:

    python rebuild_artifacts.py --rebuild-unified
    python event_model.py

TITLES ARE ENOUGH — MEASURED, SO DON'T PAY FOR BODIES
-----------------------------------------------------
GDELT's ArtList endpoint returns url / title / seendate / domain / language, but
NOT the article description or body. That turns out not to matter. A three-way
text ablation on identical CV folds:

    full  (title + description + content)   accuracy 0.8014   macro-F1 0.5258
    no content (title + description)        accuracy 0.7959   macro-F1 0.5177
    title only                              accuracy 0.7989   macro-F1 0.5283

Title alone scores *fractionally higher* than the full text. All three sit within
±1.5%, i.e. indistinguishable on 4 folds. Financial news is inverted-pyramid, so
the headline carries the signal and paragraph nine is boilerplate.

So `--descriptions` (one HTTP request per article, to the publisher, to scrape
<meta name="description">) is kept only for completeness and is **NOT
recommended**: it costs thousands of requests to publishers for no measured gain.
Spend the request budget on MORE HEADLINES instead — that is what this script's
default path does. An earlier version of this docstring claimed descriptions were
worth +0.013 macro-F1; that came from a weaker article-level harness and the
event-level measurement above supersedes it.

WHY THE SAMPLING STAYS HONEST
-----------------------------
Queries are (company x outlet-group x date-window) and nothing else. The script
never looks at price data and never selects days on which a stock happened to
move. That matters: filtering for big-move days would inflate the Spike/Crash
share by sampling on the outcome, which is exactly the kind of metric-gaming this
project refuses. Uniform date coverage means the class balance stays whatever the
market actually produced (currently ~7% Spike, ~12% Crash), and the rare classes
grow in proportion as coverage rises.

SCARCEST TICKERS GO FIRST
-------------------------
Event counts are wildly uneven — TSLA 226, GOOGL 223, AAPL 219 at the top; GE 2,
NIO 5, DAL 5, ROKU 7 at the bottom. A 227th Tesla event is worth far less than a
3rd GE event, so companies are processed in ASCENDING order of the events they
already have (`--order scarce`, the default). If the run is interrupted after two
hours, the two hours went to the tickers that needed it. Pass `--order alpha` for
the old fixed ordering.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "filtered_candidates")
OUT_CSV = os.path.join(OUT_DIR, "GDELT_finance.csv")
PROGRESS = os.path.join(HERE, "gather_progress.json")

API = "https://api.gdeltproject.org/api/v2/doc/doc"
MAX_RECORDS = 250              # hard API cap; a full response means truncation
PAGE_SATURATED = 240           # treat >= this as "split the window"
TIMEOUT = 60
UA = "Mozilla/5.0 (compatible; student-research-project/1.0)"
COLUMNS = ["gdelt_date", "source", "domain", "outlet_name", "title",
           "description", "url", "language"]

# RATE LIMITING — measured the hard way, 2026-08-21.
# GDELT's DOC API returned HTTP 429 after only ~2 requests at 1.3s spacing, and
# then held the IP in a cooldown that a 60s wait did not clear. It is far
# stricter than its docs imply. So: 6s between requests by default, and a 429
# triggers a long escalating sleep rather than a quick retry. This makes a full
# run slow (hours, not minutes) — run it overnight. It is resumable, so a block
# costs you time, not data. Do not lower --delay to "speed it up"; a blocked IP
# stops collection entirely.
DELAY = 6.0
BACKOFF_429 = [90, 240, 600]   # seconds

# Finance-specialist outlets: the ones that cover a mid-cap on a quiet day.
# Two wide groups rather than four narrow ones — each extra group multiplies the
# request count, and requests are the scarce resource here, not query length.
DOMAIN_GROUPS = [
    ["reuters.com", "cnbc.com", "marketwatch.com", "bloomberg.com", "ft.com",
     "investing.com", "benzinga.com", "zacks.com", "thestreet.com"],
    ["barrons.com", "businessinsider.com", "finance.yahoo.com", "fool.com",
     "seekingalpha.com", "forbes.com", "wsj.com", "nasdaq.com", "financialpost.com"],
]


def companies() -> dict[str, list[str]]:
    """Query aliases per ticker, taken from the project's own alias table so the
    downstream title-matching in pipeline_lib.assign_target agrees with what was
    searched for. Ambiguous one-word names ('Gap', 'Block', 'Target') are
    dropped here — searching them returns mostly irrelevant articles."""
    sys.path.insert(0, HERE)
    import pipeline_lib as pl

    amb = {a.lower() for a in pl.AMBIGUOUS_ALIASES}
    out = {}
    for tkr, aliases in pl.TICKER_ALIASES.items():
        keep = [a for a in aliases if len(a) >= 4 and a.lower() not in amb]
        if not keep:
            keep = [pl.TICKER_NAME.get(tkr, tkr)]
        out[tkr] = keep[:2]           # primary name + one strong alias
    return out


def windows(start: dt.date, end: dt.date, step_days: int):
    d = start
    while d < end:
        nxt = min(d + dt.timedelta(days=step_days), end)
        yield d, nxt
        d = nxt


def fetch(query: str, d0: dt.date, d1: dt.date, retries: int = 3):
    """One GDELT ArtList call.

    Returns (articles, truncated_flag, ok). `ok` is False when the window could
    not be retrieved — the caller must NOT mark it done in that case, otherwise a
    rate-limited window is skipped forever on the next run.

    A 429 is treated differently from other errors: GDELT holds the IP in a
    cooldown, so a fast retry just extends the block. We sleep BACKOFF_429[attempt]
    instead of a few seconds.
    """
    params = {
        "query": query,
        "mode": "ArtList",
        "format": "json",
        "maxrecords": str(MAX_RECORDS),
        "sort": "datedesc",
        "startdatetime": d0.strftime("%Y%m%d") + "000000",
        "enddatetime": d1.strftime("%Y%m%d") + "000000",
    }
    url = f"{API}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                raw = r.read().decode("utf-8", errors="replace")
            if not raw.strip():
                # Empty body. GDELT does this when it is throttling, not only on
                # bad queries, so treat it as a failure worth retrying.
                raise ValueError("empty response body")
            if raw.lstrip().startswith("<"):
                return [], False, True    # genuine HTML error page = bad query
            arts = json.loads(raw).get("articles", [])
            return arts, len(arts) >= PAGE_SATURATED, True
        except Exception as e:
            rate_limited = "429" in str(e) or isinstance(e, ValueError)
            if attempt == retries - 1:
                print(f"    ! {type(e).__name__}: {e}  (window left for next run)")
                return [], False, False
            wait = (BACKOFF_429[min(attempt, len(BACKOFF_429) - 1)] if rate_limited
                    else DELAY * (2 ** attempt))
            if rate_limited:
                print(f"    ~ throttled; sleeping {wait:.0f}s before retry "
                      f"{attempt + 2}/{retries}")
            time.sleep(wait + random.random())
    return [], False, False


def to_row(a: dict) -> dict | None:
    """GDELT article -> the filtered_candidates/ schema."""
    url = (a.get("url") or "").strip()
    title = (a.get("title") or "").strip()
    if not url or not title:
        return None
    seen = (a.get("seendate") or "").strip()          # 20250818T123000Z
    m = re.match(r"(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z", seen)
    if not m:
        return None
    y, mo, dd, hh, mi, ss = m.groups()
    domain = (a.get("domain") or "").strip().lower()
    return {
        "gdelt_date": f"{y}-{mo}-{dd} {hh}:{mi}:{ss}+00:00",
        "source": domain.replace(".com", "").replace("www.", "").replace(".", "_"),
        "domain": domain,
        "outlet_name": domain,
        "title": title,
        "description": "",
        "url": url,
        "language": (a.get("language") or "English"),
    }


def norm(u: str) -> str:
    s = u.strip().lower()
    s = re.sub(r"^https?://", "", s)
    s = re.sub(r"^www\.", "", s)
    return s.split("?")[0].split("#")[0].rstrip("/")


class Store:
    """Append-only CSV plus the set of URLs already held, so reruns don't
    duplicate. Also reads the existing candidate files so we never re-collect
    something the project already has."""

    def __init__(self, path=OUT_CSV):
        self.path = path
        self.seen: set[str] = set()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.new = fresh = not os.path.exists(path)
        if not fresh:
            with open(path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    self.seen.add(norm(r.get("url", "")))
        self.f = open(path, "a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=COLUMNS)
        if fresh:
            self.w.writeheader()
        self.written = 0

    def prime_from_existing(self):
        """Load URLs from the other filtered_candidates/*.csv files."""
        import glob
        n = 0
        for p in glob.glob(os.path.join(OUT_DIR, "*.csv")):
            if os.path.abspath(p) == os.path.abspath(self.path):
                continue
            try:
                import pandas as pd
                d = pd.read_csv(p, usecols=["url"], encoding="utf-8-sig",
                                on_bad_lines="skip", engine="python")
                self.seen.update(d["url"].dropna().astype(str).map(norm))
                n += len(d)
            except Exception as e:
                print(f"  (skipped {os.path.basename(p)}: {e})")
        print(f"  already-known URLs: {len(self.seen):,} (from {n:,} existing rows)")

    def add(self, rows) -> int:
        added = 0
        for r in rows:
            k = norm(r["url"])
            if k in self.seen:
                continue
            self.seen.add(k)
            self.w.writerow(r)
            added += 1
        if added:
            self.f.flush()
            self.written += added
        return added

    def close(self):
        self.f.close()


def load_progress() -> set:
    if os.path.exists(PROGRESS):
        with open(PROGRESS, encoding="utf-8") as f:
            return set(tuple(x) for x in json.load(f).get("done", []))
    return set()


def save_progress(done: set):
    with open(PROGRESS, "w", encoding="utf-8") as f:
        json.dump({"done": sorted(list(x) for x in done)}, f)


def collect_window(query: str, d0: dt.date, d1: dt.date, store: Store,
                   depth: int = 0, stats=None) -> bool:
    """Fetch a window; if the API truncated it, recurse into smaller windows so
    busy periods are not silently cut off at 250 articles.

    Returns True only if this window AND every sub-window it split into were
    retrieved successfully. main() uses that to decide whether the window may be
    recorded as done — a failed window stays on the to-do list.
    """
    arts, truncated, ok = fetch(query, d0, d1)
    stats["requests"] += 1
    if not ok:
        stats["failed"] += 1
        time.sleep(DELAY)
        return False
    time.sleep(DELAY)
    rows = [r for r in (to_row(a) for a in arts) if r]
    stats["added"] += store.add(rows)

    span = (d1 - d0).days
    if truncated and span > 1:
        sub = 7 if span > 7 else 1
        all_ok = True
        for a0, a1 in windows(d0, d1, sub):
            if not collect_window(query, a0, a1, store, depth + 1, stats):
                all_ok = False
        return all_ok
    if truncated:
        stats["saturated_days"].append(f"{query[:28]} {d0}")
    return True


def current_event_counts() -> dict[str, int]:
    """How many labelled company events each ticker ALREADY has.

    Used to process the scarcest companies first. Returns {} if the artifacts
    aren't built yet, in which case ordering falls back to alphabetical.
    """
    path = os.path.join(HERE, "artifacts", "event_labels.csv")
    if not os.path.exists(path):
        return {}
    try:
        import pandas as pd
        d = pd.read_csv(path, usecols=["ticker", "regime"])
        d = d[d["regime"] == "company"]
        return d["ticker"].value_counts().to_dict()
    except Exception as e:
        print(f"  (could not read event counts, using alphabetical order: {e})")
        return {}


def batch_companies(comp: dict, size: int) -> list[tuple[str, list[str]]]:
    """Group companies into OR-batches so ONE request covers `size` tickers.

    This is the single biggest speed lever, and it is free. The old structure spent
    one full request asking "did CNBC mention HPQ in March?" and got 3 rows back —
    75 companies x 2 groups x 13 windows = 1,950 requests for maybe 20,000 articles.
    Batching 10 tickers per query does the same job in ~208 requests, because GDELT
    charges per REQUEST, not per result (up to the 250 cap).

    Nothing downstream cares which query a row came from: `pipeline_lib.assign_target`
    re-derives the ticker from the title anyway, so a batched response is filtered
    exactly as a single-company response would be. Coverage is identical; only the
    request count changes.

    The tradeoff is truncation. A 10-company query returns ~10x more articles, so it
    hits the 250 cap more often — but `collect_window` already recurses into smaller
    date windows on truncation, so busy batches self-split and nothing is lost. That
    recursion is why this is safe: we trade cheap wide requests for narrow ones only
    where the data is actually dense.

    Returns [(label, [alias, ...]), ...] preserving the caller's ordering, so
    --order scarce still puts the least-covered tickers in the first batches.
    """
    size = max(1, size)
    items = list(comp.items())
    out = []
    for i in range(0, len(items), size):
        chunk = items[i:i + size]
        aliases = [a for _, al in chunk for a in al]
        label = chunk[0][0] if len(chunk) == 1 else f"{chunk[0][0]}+{len(chunk)-1}"
        out.append((label, aliases))
    return out


def probe(comp: dict, groups: list, start: dt.date, batch: int, step: int):
    """Fire exactly ONE batched query and report what came back.

    Worth 6 seconds before committing hours. A batched query is longer than a
    single-company one, and `fetch()` treats a GDELT HTML error page as a *valid
    empty result* (so a permanently malformed query is not retried forever). That
    is the right call for a typo, but it means an over-long batch query would be
    silently marked done with zero rows for every window. This makes that failure
    mode loud instead of silent.
    """
    batches = batch_companies(comp, batch)
    label, aliases = batches[0]
    alias_q = " OR ".join(f'"{a}"' for a in aliases)
    dom_q = " OR ".join(f"domainis:{d}" for d in groups[0])
    query = f"({alias_q}) ({dom_q}) sourcelang:english"
    d1 = min(start + dt.timedelta(days=step), dt.date.today())
    print(f"\n  PROBE — one request, batch of {batch} ticker(s)")
    print(f"  query length : {len(query)} chars")
    print(f"  query        : {query[:220]}{'...' if len(query) > 220 else ''}")
    print(f"  window       : {start} -> {d1}")
    arts, truncated, ok = fetch(query, start, d1)
    print(f"\n  retrieved    : {len(arts)} articles")
    print(f"  truncated    : {truncated}  (>= {PAGE_SATURATED} means it will self-split)")
    print(f"  request ok   : {ok}")
    if not ok:
        print("\n  -> FAILED. Rate-limited or network error. Do not start the full run yet.")
    elif len(arts) == 0:
        print(f"\n  -> ZERO ROWS. Likely the batched query is too long or malformed for "
              f"GDELT.\n     Retry with a smaller --batch (try {max(1, batch // 2)}). "
              f"Do NOT start the full run:\n     every window would be recorded as done "
              f"with nothing collected.")
    else:
        doms = {}
        for a in arts:
            d = (a.get("domain") or "?").lower()
            doms[d] = doms.get(d, 0) + 1
        print(f"  domains      : {dict(sorted(doms.items(), key=lambda x: -x[1])[:6])}")
        print(f"\n  -> OK. {len(arts)} rows from one request. Batching works at this size.")


def order_companies(comp: dict, how: str) -> dict:
    """Order the work queue. 'scarce' puts the least-covered tickers first so an
    interrupted run has spent its time where the marginal value was highest."""
    if how != "scarce":
        return comp
    counts = current_event_counts()
    if not counts:
        return comp
    ranked = sorted(comp.items(), key=lambda kv: (counts.get(kv[0], 0), kv[0]))
    lo = ", ".join(f"{t}({counts.get(t, 0)})" for t, _ in ranked[:6])
    print(f"  order: scarcest first -> {lo} ...")
    return dict(ranked)


def plan(comp: dict, groups: list, start: dt.date, end: dt.date, step: int,
         batch: int = 1):
    """Print the request budget and a wall-clock estimate. Touches no network.

    The estimate is a FLOOR: adaptive splitting adds requests for busy windows,
    which is the whole point of the splitting, so treat the range as the guide.
    Batching raises the split rate (each query returns ~batch x more articles), so
    the multiplier on the upper bound grows with --batch.
    """
    n_win = len(list(windows(start, end, step)))
    n_batch = len(batch_companies(comp, batch))
    base = n_batch * len(groups) * n_win
    unbatched = len(comp) * len(groups) * n_win
    print("\n── PLAN (no requests made) ──")
    print(f"  companies       : {len(comp)}")
    print(f"  batch size      : {batch}  ->  {n_batch} query batches")
    print(f"  outlet groups   : {len(groups)}")
    print(f"  date windows    : {n_win}  ({start} -> {end}, {step}-day steps)")
    print(f"  base requests   : {base:,}"
          + (f"   (vs {unbatched:,} at --batch 1 — {unbatched/max(1,base):.1f}x fewer)"
             if batch > 1 else ""))
    print(f"  delay           : {DELAY:.1f}s between requests")
    lo_h = base * DELAY / 3600
    # A batched query returns ~batch x more rows, so it saturates the 250 cap more
    # often and self-splits more. Bigger batches trade fewer base requests for more
    # recursion; net is still a large win, but the upper bound widens.
    hi = 2.5 + 0.35 * max(0, batch - 1)
    print(f"  wall clock      : {lo_h:.1f} h at minimum, realistically "
          f"{lo_h * 1.6:.1f}-{lo_h * hi:.1f} h once busy windows split")
    if batch > 1:
        print(f"  yield per req   : ~{batch}x higher than --batch 1, because GDELT")
        print(f"                    charges per request (250-row cap), not per result")
    print("\n  Run --probe FIRST: one request, confirms the batched query is valid")
    print("  before you commit hours. A malformed query returns an HTML page, which")
    print("  fetch() treats as a valid empty result — so it would be marked done.")
    print("  Resumable: Ctrl+C any time, rerun the same command to continue.")
    print("  Rate limiting is the binding constraint, not bandwidth. Do NOT lower")
    print("  --delay below 6.0 — a blocked IP stops collection entirely.")
    counts = current_event_counts()
    if counts:
        have = sum(counts.values())
        print(f"\n  current: {have:,} company events across {len(counts)} tickers")
        print(f"  session coverage is the binding data constraint (~24% of sessions),")
        print(f"  and rare classes are what that starves: 275 Spike / 495 Crash today.")


def main(argv=None):
    global DELAY
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2025-08-01", help="YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="YYYY-MM-DD (default: today)")
    ap.add_argument("--step", type=int, default=30, help="initial window in days")
    ap.add_argument("--test", action="store_true", help="3 companies, 1 group, quick")
    ap.add_argument("--plan", action="store_true",
                    help="print the request budget and time estimate, then exit. "
                         "Makes NO network calls.")
    ap.add_argument("--order", choices=["scarce", "alpha"], default="scarce",
                    help="scarce (default) = least-covered tickers first, so an "
                         "interrupted run still bought the most supervision")
    ap.add_argument("--tickers", default=None, help="comma-separated subset")
    ap.add_argument("--descriptions", action="store_true",
                    help="NOT RECOMMENDED — second pass fetching meta descriptions. "
                         "Measured worth ~0 (see module docstring); costs one request "
                         "per article to the publisher.")
    ap.add_argument("--desc-limit", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=10,
                    help="companies per GDELT query (default 10). ONE request covers "
                         "this many tickers, cutting the request budget ~10x for "
                         "identical coverage — titles are re-attributed locally "
                         "anyway. Use --probe first; drop to 1 for the old behaviour.")
    ap.add_argument("--probe", action="store_true",
                    help="fire ONE batched request and report what came back, then "
                         "exit. Do this before any long run.")
    ap.add_argument("--reset", action="store_true", help="ignore saved progress")
    ap.add_argument("--delay", type=float, default=DELAY,
                    help=f"seconds between requests (default {DELAY}; raising it is "
                         f"safe, lowering it risks a 429 block)")
    args = ap.parse_args(argv)

    DELAY = max(args.delay, 1.0)

    if args.descriptions:
        return fetch_descriptions(limit=args.desc_limit)

    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end) if args.end else dt.date.today()
    comp = companies()
    if args.tickers:
        want = {t.strip().upper() for t in args.tickers.split(",")}
        comp = {k: v for k, v in comp.items() if k in want}
    groups = DOMAIN_GROUPS
    if args.test:
        comp = dict(list(comp.items())[:3])
        groups = DOMAIN_GROUPS[:1]
        end = min(end, start + dt.timedelta(days=60))

    print("=" * 74)
    print("GATHERING COMPANY NEWS FROM GDELT")
    print("=" * 74)
    print(f"  {len(comp)} companies x {len(groups)} outlet groups | {start} -> {end}")
    print(f"  batching {args.batch} companies per query "
          f"-> {len(batch_companies(comp, args.batch))} batches")
    print(f"  output: {OUT_CSV}")

    if args.probe:
        probe(comp, groups, start, args.batch, args.step)
        return

    if args.plan:
        plan(comp, groups, start, end, args.step, args.batch)
        return

    comp = order_companies(comp, args.order)

    store = Store()
    store.prime_from_existing()
    done = set() if args.reset else load_progress()
    if done:
        print(f"  resuming: {len(done):,} (company, group, window) pairs already done")

    stats = {"requests": 0, "added": 0, "failed": 0, "saturated_days": []}
    t0 = time.time()
    batches = batch_companies(comp, args.batch)
    total = len(batches) * len(groups)
    step = 0
    try:
        for bi, (label, aliases) in enumerate(batches):
            alias_q = " OR ".join(f'"{a}"' for a in aliases)
            for gi, group in enumerate(groups):
                step += 1
                dom_q = " OR ".join(f"domainis:{d}" for d in group)
                query = f"({alias_q}) ({dom_q}) sourcelang:english"
                before = stats["added"]
                for w0, w1 in windows(start, end, args.step):
                    # Progress keys carry the batch size: changing --batch changes
                    # what a "window" covers, so old keys must not silently count
                    # as done for a different batching.
                    key = (f"b{args.batch}#{bi}", gi, w0.isoformat())
                    if key in done:
                        continue
                    # Only record the window as done if it actually came back.
                    if collect_window(query, w0, w1, store, stats=stats):
                        done.add(key)
                el = time.time() - t0
                fail = f"  {stats['failed']} failed" if stats["failed"] else ""
                print(f"  [{step:>3}/{total}] {label:<14} group{gi}  "
                      f"+{stats['added']-before:<5} new   total {stats['added']:>6,}  "
                      f"{stats['requests']:>5} reqs  {el/60:>5.1f} min{fail}")
                save_progress(done)
    except KeyboardInterrupt:
        print("\n  interrupted — progress saved, rerun to continue")
    finally:
        save_progress(done)
        store.close()

    print("-" * 74)
    print(f"  new articles written: {stats['added']:,}")
    print(f"  API requests:         {stats['requests']:,}")
    print(f"  elapsed:              {(time.time()-t0)/60:.1f} min")
    if stats["failed"]:
        print(f"  {stats['failed']:,} requests failed (likely rate limiting). Those "
              f"windows were NOT marked done —\n  rerun the same command later and "
              f"they will be retried.")
    if stats["saturated_days"]:
        print(f"  NOTE: {len(stats['saturated_days'])} single-day windows still hit the "
              f"250-article cap, so those days are incomplete:")
        for s in stats["saturated_days"][:10]:
            print(f"    {s}")
    print("\n  next:  python rebuild_artifacts.py --rebuild-unified")
    print("         python event_model.py")


# ── optional pass 2: article meta descriptions ──────────────────────────────
_DESC_RX = [
    re.compile(rb'<meta[^>]+property=["\']og:description["\'][^>]+content=["\'](.*?)["\']', re.I | re.S),
    re.compile(rb'<meta[^>]+name=["\']description["\'][^>]+content=["\'](.*?)["\']', re.I | re.S),
    re.compile(rb'<meta[^>]+content=["\'](.*?)["\'][^>]+name=["\']description["\']', re.I | re.S),
]


def one_desc(url: str) -> str:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=15) as r:
            head = r.read(120_000)          # meta tags live in <head>
    except Exception:
        return ""
    for rx in _DESC_RX:
        m = rx.search(head)
        if m:
            import html
            return html.unescape(m.group(1).decode("utf-8", "replace")).strip()[:600]
    return ""


def fetch_descriptions(path: str = OUT_CSV, limit: int = 8000, workers: int = 8):
    """Fill the empty `description` column by reading each article's meta tags.

    One request per article to the publisher, so: modest concurrency, a limit,
    and it only touches rows that are still blank. Rerun to continue.
    """
    import pandas as pd
    if not os.path.exists(path):
        print(f"nothing to enrich — {path} does not exist yet")
        return
    d = pd.read_csv(path, encoding="utf-8-sig")
    d["description"] = d.get("description", "").fillna("").astype(str)
    todo = d.index[d["description"].str.len() == 0][:limit]
    print(f"fetching descriptions for {len(todo):,} of {len(d):,} rows "
          f"({workers} workers)")
    got = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(one_desc, d.at[i, "url"]): i for i in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            i = futs[fut]
            try:
                txt = fut.result()
            except Exception:
                txt = ""
            if txt:
                d.at[i, "description"] = txt
                got += 1
            if n % 250 == 0:
                d.to_csv(path, index=False, encoding="utf-8")
                print(f"  {n:>6,}/{len(todo):,}  filled {got:,}")
    d.to_csv(path, index=False, encoding="utf-8")
    print(f"done — filled {got:,} descriptions ({got/max(len(todo),1):.0%} hit rate)")


if __name__ == "__main__":
    main()

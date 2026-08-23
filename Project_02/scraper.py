# =============================================================================
#  MULTI-SOURCE NEWS SCRAPER v2 — Full text, 1 year, top high-traffic outlets
#
#  What's new vs v1:
#   - Phase 2 headless-browser fallback (Playwright) for URLs plain requests
#     couldn't get (JS-heavy pages, light bot protection).
#   - Bulletproof resume/dedup: checkpoint file + existing CSV are BOTH read
#     on startup, so re-running never produces duplicate rows even if one of
#     the two files is missing or stale.
#   - Crash resilience: each source is isolated in its own try/except, rows
#     are written to CSV the moment they're produced (no buffering to lose),
#     and the status checkpoint is written atomically (temp file + rename) so
#     a crash mid-save can't corrupt it.
#   - Automatic source swap: if a source's real success rate stays too low
#     after both phases, it's replaced with the next backup outlet so you
#     still end up with 10 usable sources instead of 9 good ones + 1 dud.
#
#  Setup:
#     pip install trafilatura feedparser requests lxml python-dateutil playwright
#     playwright install chromium
#
#  Run:
#     python news_scraper_full_v2.py
#  Re-run any time (even after a crash / Colab disconnect) — it resumes.
# =============================================================================

import csv
import gzip
import json
import os
import random
import re
import sys
import threading
import time
import traceback
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import requests
from dateutil import parser as dateparser

try:
    import feedparser
except ImportError:
    feedparser = None  # RSS fallback tier just gets skipped if this is missing

try:
    import trafilatura
except ImportError:
    sys.exit("Missing dependency. Run: pip install trafilatura feedparser requests lxml python-dateutil")

# ─── CONFIG ──────────────────────────────────────────────────────────────────
NY = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

DAYS_BACK = 365
BEFORE_DATE = datetime.now(UTC)
AFTER_DATE = BEFORE_DATE - timedelta(days=DAYS_BACK)

MAX_PER_SOURCE = 4000           # cap per source for reasonable runtime
                                # source's sitemap yields for the 1-year
                                # window (see note below on why this rarely
                                # means literally 4000/source in practice)
SOURCE_PARALLELISM = 3         # how many sources to scrape simultaneously
DISCOVERY_WORKERS = 8
ENRICH_WORKERS = 30            # PER SOURCE. With SOURCE_PARALLELISM=3 that's
                                # ~75 concurrent HTTP requests total.
DISCOVERY_TIMEOUT = 8          # sitemap/robots.txt requests should be fast; fail
                                # quickly on dead guesses instead of waiting 15s each
REQUEST_TIMEOUT = 15           # article page fetch timeout (needs to be longer)
REQUEST_RETRIES = 2            # quick retries before a URL is sent to the browser fallback
SAVE_EVERY = 25                # flush status checkpoint every N processed URLs
CSV_WRITE_RETRIES = 8          # transient Windows file-lock (OneDrive sync,
                                # antivirus scan, file briefly open in Excel)
                                # retries before giving up on ONE row -- this
                                # is what used to crash the entire source
CSV_WRITE_BACKOFF_BASE = 0.25  # seconds; exponential backoff w/ jitter, capped
REQUEST_JITTER = (0.05, 0.25)  # small random delay before each article fetch —
                                # looks less bot-like, cheap insurance against
                                # simple rate-limit blocks

PHASE2_ENABLED = True          # headless-browser retry for requests-failures
PHASE2_BROWSERS = 2            # PER SOURCE. With SOURCE_PARALLELISM=3 that's up
                                # to 6 browsers running at once across sources.
TABS_PER_BROWSER = 4
PHASE2_NAV_TIMEOUT_MS = 25000

MIN_SUCCESS_RATE = 0.15        # if a source's ok/attempted ratio (after both phases)
                                # stays below this, swap it out — rate-based so it
                                # works correctly whether MAX_PER_SOURCE is 30 or 3000
MAX_SWAPS_PER_SLOT = 2         # don't chain-swap forever if backups are also bad

DEBUG_FAILURES_PER_SOURCE = 3  # print the actual error for the first N phase-1
                                # failures per source, so you can see *why* (403,
                                # timeout, no content extracted, etc.) not just a count

CSV_FILE = "news_dataset.csv"
STATUS_FILE = "url_status.json"    # url -> "done" | "failed_final"
STATUS_TMP_FILE = "url_status.json.tmp"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
}

# Shared connection-pooled session for OUR OWN requests (sitemap/robots.txt
# discovery). Reusing TCP/TLS connections across threads is meaningfully
# faster than a fresh handshake per request. Note: trafilatura manages its
# own HTTP client internally for article fetches, so this pool is used for
# discovery only.
# Retry strategy: sitemap/robots.txt fetches previously had ZERO retries
# (max_retries=0) -- a single transient ConnectionReset (seen repeatedly on
# Deutsche Welle) took a source straight to "0 candidates found" with no
# second attempt. urllib3's Retry now retries connect AND read failures
# (backoff: 0.5s, 1s, 2s) plus 429/5xx responses, at the connection-pool
# level -- transparent to every SESSION.get() call, discovery included.
SESSION = requests.Session()
_retry_strategy = requests.adapters.Retry(
    total=3, connect=3, read=3,
    backoff_factor=0.5,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=frozenset(["GET", "HEAD"]),
)
_adapter = requests.adapters.HTTPAdapter(pool_connections=50, pool_maxsize=50, max_retries=_retry_strategy)
SESSION.mount("https://", _adapter)
SESSION.mount("http://", _adapter)
SESSION.headers.update(HEADERS)

# Proven-strong primaries only — Reuters, Al Jazeera, ABC News, and USA Today
# were tested twice and either got 0% through both plain requests AND the
# headless browser (Reuters), or failed to even reach the sitemap at all
# (ConnectionReset on every attempt — Al Jazeera, ABC News). That's a verdict,
# not noise, so they're demoted to backups (last resort) rather than kept as
# primaries that auto-swap-and-waste-time on every single run.
PRIMARY_SOURCES = {
    "BBC":              "https://www.bbc.com",
    "CNN":              "https://www.cnn.com",
    "NPR":              "https://www.npr.org",
    "Fox News":         "https://www.foxnews.com",
    "CNBC":             "https://www.cnbc.com",
    "The Guardian":     "https://www.theguardian.com",
    "Sky News":         "https://news.sky.com",
    "Associated Press": "https://apnews.com",
    "NBC News":         "https://www.nbcnews.com",
    "The Independent":  "https://www.independent.co.uk",
}

# Ranked backups. The proven-hard sites are kept at the very end as a last
# resort rather than deleted outright, in case it was transient — but they
# won't be tried until everything better is exhausted.
BACKUP_SOURCES = [
    ("Deutsche Welle",  "https://www.dw.com"),
    ("France24",        "https://www.france24.com"),
    ("New York Post",   "https://nypost.com"),
    ("Politico",        "https://www.politico.com"),
    ("The Hill",        "https://thehill.com"),
    ("Axios",           "https://www.axios.com"),
    ("Reuters",         "https://www.reuters.com"),
    ("Al Jazeera",      "https://www.aljazeera.com"),
    ("ABC News",        "https://abcnews.go.com"),
    ("USA Today",       "https://www.usatoday.com"),
]

# Last-resort discovery tier: if a source's sitemap can't be reached at all
# (blocked, empty, whatever), try its public RSS feed instead. RSS endpoints
# tend to be far less bot-protected than full sitemaps, even on sites whose
# sitemap is locked down. Only gives recent articles (not a full year), but
# that's still much better than 0.
RSS_FALLBACKS = {
    "Al Jazeera":    "https://www.aljazeera.com/xml/rss/all.xml",
    "ABC News":      "https://feeds.abcnews.com/abcnews/topstories",
    "USA Today":     "https://rssfeeds.usatoday.com/usatoday-NewsTopStories",
    "Reuters":       "https://www.reutersagency.com/feed/?best-topics=all&post_type=best",
    "NBC News":      "https://feeds.nbcnews.com/nbcnews/public/news",
    "Deutsche Welle":"https://rss.dw.com/xml/rss-en-all",
    "France24":      "https://www.france24.com/en/rss",
    "New York Post": "https://nypost.com/feed/",
    "The Hill":      "https://thehill.com/feed",
}

PAYWALL_MARKERS = [
    "subscribe to continue reading", "this content is not available in your region",
    "sign in to continue reading", "to continue reading this article",
    "you have reached your limit of free articles",
]

FIELDNAMES = ["source", "title", "publish_time_ny", "author", "content", "url"]

CSV_LOCK = threading.Lock()
STATUS_LOCK = threading.Lock()

# ─── BBC ENGLISH-ONLY FILTER ─────────────────────────────────────────────────
# BBC's sitemap includes every World Service language edition (Arabic,
# Russian, Mundo, etc.) — 300k+ URLs. We filter to English-only so the
# run finishes in hours, not days.
BBC_NON_ENGLISH = frozenset({
    "afrique", "amharic", "arabic", "azeri", "bengali", "burmese", "cebuano",
    "cymrufyw", "gahuza", "gujarati", "hausa", "hindi", "igbo", "indonesia",
    "japanese", "kyrgyz", "korean", "marathi", "mundo", "naidheachdan", "nepali",
    "oromo", "pashto", "persian", "pidgin", "punjabi", "russian", "serbian",
    "sinhala", "somali", "swahili", "tajik", "tamil", "telugu", "thai", "tigrinya",
    "turkce", "turkish", "ukrainian", "urdu", "uzbek", "vietnamese", "yoruba",
    "zhongwen",
})


def is_bbc_english(url):
    """Returns True for BBC URLs that are NOT a known non-English service."""
    path = urlparse(url).path.strip("/")
    if not path:
        return True
    first_seg = path.split("/")[0].lower()
    return first_seg not in BBC_NON_ENGLISH


# ─── DATE HELPERS ────────────────────────────────────────────────────────────
def parse_any_date(text):
    if not text:
        return None
    try:
        dt = dateparser.parse(text)
    except Exception:
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def to_ny_str(dt):
    if dt is None:
        return ""
    dt_ny = dt.astimezone(NY)
    abbr = "EDT" if dt_ny.dst() and dt_ny.dst().total_seconds() != 0 else "EST"
    return dt_ny.strftime(f"%Y-%m-%d %I:%M:%S %p {abbr}")


def in_range(dt):
    if dt is None:
        return True
    return AFTER_DATE <= dt <= BEFORE_DATE


def looks_like_paywall(content):
    low = content[:600].lower()
    return any(marker in low for marker in PAYWALL_MARKERS)


# ─── STATUS CHECKPOINT (atomic) ──────────────────────────────────────────────
def load_status():
    if os.path.exists(STATUS_FILE):
        try:
            with open(STATUS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            print("  ⚠️ Status file unreadable, starting fresh for it (CSV dedup still applies).")
    return {}


def set_status(status, url, value):
    """The ONLY way any thread should write into the shared status dict.
    With SOURCE_PARALLELISM > 1, multiple sources' threads write to this
    same dict concurrently -- without this lock, save_status_atomic's
    json.dump() (which walks the dict key by key) can crash with
    'dictionary changed size during iteration' if another thread inserts a
    key mid-walk. That's exactly what killed the CNBC run last time."""
    with STATUS_LOCK:
        status[url] = value


def save_status_atomic(status):
    # Take the dict snapshot under the SAME lock used by set_status, so it's
    # impossible for another thread's write to land mid-iteration. The slow
    # disk I/O then happens outside the lock so it doesn't block other
    # threads from recording their progress while this write is in flight.
    with STATUS_LOCK:
        snapshot = dict(status)
    # Unique temp filename per call (thread id + high-res counter) -- with
    # SOURCE_PARALLELISM > 1, multiple threads call this function at
    # overlapping times. A single shared temp filename would let them race
    # on the same path and crash with FileNotFoundError on os.replace.
    tmp_path = f"{STATUS_TMP_FILE}.{threading.get_ident()}.{time.perf_counter_ns()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, STATUS_FILE)  # atomic on POSIX and Windows


def load_urls_already_in_csv():
    urls = set()
    if os.path.exists(CSV_FILE):
        try:
            with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    u = row.get("url")
                    if u:
                        urls.add(u)
        except Exception as e:
            print(f"  ⚠️ Could not fully read existing CSV for dedup: {e}")
    return urls


def append_row_immediately(row):
    """Writes one row to the CSV, retrying with backoff on transient
    OS-level write failures (PermissionError / WinError 32 sharing
    violation -- the classic OneDrive-sync / antivirus-scan / file-open-in-
    Excel case on Windows). Raises only after CSV_WRITE_RETRIES straight
    failures, so the caller can decide not to mark the URL as done rather
    than silently losing the article.

    IMPORTANT: the write_header check happens INSIDE the lock and INSIDE
    each retry attempt (not once, outside, before acquiring CSV_LOCK) --
    checking it outside the lock is itself a race: two threads could both
    see 'file doesn't exist yet' and both try to write a header row."""
    last_err = None
    for attempt in range(1, CSV_WRITE_RETRIES + 1):
        try:
            with CSV_LOCK:
                write_header = not os.path.exists(CSV_FILE)
                with open(CSV_FILE, "a", encoding="utf-8-sig", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                    if write_header:
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    os.fsync(f.fileno())
            return
        except (PermissionError, OSError) as e:
            last_err = e
            if attempt < CSV_WRITE_RETRIES:
                backoff = min(CSV_WRITE_BACKOFF_BASE * (2 ** (attempt - 1)), 5.0)
                time.sleep(backoff + random.uniform(0, 0.2))
    # Every retry failed -- surface it. The caller must NOT mark this URL as
    # "done" in that case, or the article is lost forever (dedup would skip
    # it on every future re-run even though it was never actually saved).
    raise last_err


# ─── ROBOTS.TXT -> SITEMAP DISCOVERY (tiered) ────────────────────────────────
def get_robots_sitemaps(homepage):
    """Tier 1: sitemap URLs explicitly listed in robots.txt -- the reliable,
    correct way most sites advertise their sitemap."""
    domain = f"{urlparse(homepage).scheme}://{urlparse(homepage).netloc}"
    roots = []
    try:
        resp = SESSION.get(f"{domain}/robots.txt", timeout=DISCOVERY_TIMEOUT)
        if resp.ok:
            for line in resp.text.splitlines():
                if line.lower().startswith("sitemap:"):
                    roots.append(line.split(":", 1)[1].strip())
    except Exception:
        pass
    return roots


def get_guess_sitemaps(homepage):
    """Tier 2: common sitemap paths, only tried if robots.txt didn't already
    give us something that worked -- avoids burning 5+ requests (each up to
    DISCOVERY_TIMEOUT seconds on a dead URL) on sources where tier 1 was
    already sufficient, which was most of them last run."""
    domain = f"{urlparse(homepage).scheme}://{urlparse(homepage).netloc}"
    return [
        f"{domain}/sitemap.xml", f"{domain}/sitemap_index.xml",
        f"{domain}/sitemaps/news.xml", f"{domain}/news-sitemap.xml",
        f"{domain}/sitemap-news.xml",
    ]


def discover_via_rss(rss_url):
    """Tier 3: RSS feed, tried only if both sitemap tiers came up empty.
    RSS endpoints tend to be far less bot-protected than sitemaps even on
    sites that lock the sitemap down hard -- gives us a shot at otherwise-
    dead sources, at the cost of only recent articles (not a full year)."""
    if feedparser is None:
        return []
    try:
        feed = feedparser.parse(rss_url, request_headers=HEADERS)
        out = []
        for e in feed.entries:
            link = e.get("link")
            if not link:
                continue
            published = e.get("published") or e.get("updated") or e.get("pubDate")
            out.append((link, parse_any_date(published) if published else None))
        return out
    except Exception:
        return []


# Words that mean "this is a hub/listing/video/gallery/paywall-section page,
# not an article" -- matched as whole path TOKENS (split on / - _ .), not raw
# substrings, so e.g. "pro" catches "/pro/analysis/" but a legitimate slug
# like "professional-athletes-story" is untouched.
HUB_WORDS = {
    "topics", "topic", "tag", "tags", "video", "videos", "gallery", "galleries",
    "pictures", "live", "newsletter", "newsletters", "playbook", "playbooks",
    "profile", "profiles", "author", "authors", "interactive", "podcast",
    "podcasts", "pro", "info", "about", "contact", "subscribe", "signin",
    "login", "account",
}

DATE_IN_PATH_RE = re.compile(r"\d{4}[-/]\d{2}[-/]\d{2}")
DATE_IN_FILENAME_RE = re.compile(r"(20\d{2})[-_]?(\d{2})")  # e.g. ap-sitemap-200804.xml


def url_tokens(url):
    path = urlparse(url).path.lower()
    return set(t for t in re.split(r"[/\-_.]+", path) if t)


def is_probably_article_url(url):
    """Positive+negative filtering: reject known hub-word pages, reject bare
    homepage, reject short 'section' paths like /world or /politics that
    have no article-like slug -- these can NEVER yield article content, so
    filtering them here (not after wasting a fetch) is pure win."""
    path = urlparse(url).path.strip("/")
    if not path:
        return False  # bare homepage

    if url_tokens(url) & HUB_WORDS:
        return False

    segments = [s for s in path.split("/") if s]
    last = segments[-1]

    if DATE_IN_PATH_RE.search(path):
        return True
    if len(last) >= 10 and any(ch.isdigit() for ch in last):
        return True  # numeric/alphanumeric article ID, e.g. BBC's c1234567890o
    if len(last) >= 15 and last.count("-") >= 3:
        return True  # long hyphenated title slug

    # Nothing article-like matched. Short section pages (/world, /politics,
    # /news/uk) fall through to here and get correctly rejected.
    return False


def infer_date_from_sitemap_filename(url):
    """Some sitemap indexes (e.g. AP's) don't include <lastmod> per entry,
    which defeated date-based pruning entirely -- crawling literally
    attempted 2008 archives before timing out on them. Filenames like
    'ap-sitemap-200804.xml' or 'sitemap-2026-08.xml' encode the date in the
    URL itself; extract it so pruning still works without an explicit tag."""
    m = DATE_IN_FILENAME_RE.search(url)
    if not m:
        return None
    year, month = int(m.group(1)), int(m.group(2))
    if not (1 <= month <= 12):
        return None
    try:
        return datetime(year, month, 1, tzinfo=UTC)
    except Exception:
        return None


def fetch_xml(url, timeout=None, verbose=True):
    try:
        resp = SESSION.get(url, timeout=timeout or DISCOVERY_TIMEOUT)
        if not resp.ok:
            if verbose:
                print(f"      [sitemap] {url[:90]} -> HTTP {resp.status_code}")
            return None
        content = resp.content
        # Detect gzip by magic bytes, not just URL/.gz or Content-Type -- a lot
        # of sites serve gzip-compressed sitemaps at a plain .xml URL, which
        # silently broke parsing before.
        if content[:2] == b"\x1f\x8b":
            try:
                content = gzip.decompress(content)
            except Exception:
                pass
        return ET.fromstring(content)
    except ET.ParseError:
        if verbose:
            print(f"      [sitemap] {url[:90]} -> fetched but not valid XML (likely blocked/redirected to an HTML page)")
        return None
    except Exception as e:
        if verbose:
            print(f"      [sitemap] {url[:90]} -> {type(e).__name__}: {e}")
        return None


def local_tag(elem):
    return elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag


def crawl_sitemap(url, depth=0, max_depth=3, collected=None, target_count=None):
    """target_count: once `collected` reaches this many URLs, stop descending
    into further sub-sitemaps. None = no limit (used for uncapped full runs)."""
    if collected is None:
        collected = []
    if depth > max_depth:
        return collected
    if target_count and len(collected) >= target_count:
        return collected

    root = fetch_xml(url)
    if root is None:
        return collected

    tag = local_tag(root)
    if tag == "sitemapindex":
        for sm in root:
            if target_count and len(collected) >= target_count:
                break
            loc, lastmod = None, None
            for child in sm:
                ct = local_tag(child)
                if ct == "loc":
                    loc = child.text.strip() if child.text else None
                elif ct == "lastmod":
                    lastmod = parse_any_date(child.text)
            if not loc:
                continue
            # If the index doesn't give an explicit lastmod, try to infer one
            # from the filename (e.g. year/month embedded in the URL) so
            # obviously-ancient sub-sitemaps still get pruned instead of
            # wasting a full timeout on each one.
            if not lastmod:
                lastmod = infer_date_from_sitemap_filename(loc)
            if lastmod and lastmod < AFTER_DATE - timedelta(days=31):
                continue
            crawl_sitemap(loc, depth + 1, max_depth, collected, target_count)
    elif tag == "urlset":
        for u in root:
            if target_count and len(collected) >= target_count:
                break
            loc, lastmod = None, None
            for child in u:
                ct = local_tag(child)
                if ct == "loc":
                    loc = child.text.strip() if child.text else None
                elif ct in ("lastmod", "publication_date"):
                    lastmod = parse_any_date(child.text)
                elif ct == "news":
                    for nc in child.iter():
                        if local_tag(nc) == "publication_date":
                            lastmod = parse_any_date(nc.text)
            if loc:
                collected.append((loc, lastmod))
    return collected


def crawl_roots(roots, target):
    all_urls = []
    with ThreadPoolExecutor(max_workers=DISCOVERY_WORKERS) as ex:
        futures = [ex.submit(crawl_sitemap, r, 0, 3, None, target) for r in roots]
        for f in as_completed(futures):
            try:
                all_urls.extend(f.result())
            except Exception:
                pass
    return all_urls


def discover_source_urls(name, homepage):
    print(f"  🔎 [{name}] discovering article URLs...")
    # BBC's sitemap mixes every language edition; collect all then filter
    # so we don't accidentally cap ourselves to only 20% English URLs.
    if name == "BBC":
        target = None
    else:
        target = (MAX_PER_SOURCE * 5) if MAX_PER_SOURCE else None

    tier = "robots.txt sitemap"
    all_urls = crawl_roots(get_robots_sitemaps(homepage), target)

    if not all_urls:
        tier = "common-path sitemap guesses"
        all_urls = crawl_roots(get_guess_sitemaps(homepage), target)

    if not all_urls and name in RSS_FALLBACKS:
        tier = "RSS feed (last resort)"
        all_urls = discover_via_rss(RSS_FALLBACKS[name])

    # ── BBC English-only filter ──────────────────────────────────────────
    if name == "BBC":
        before = len(all_urls)
        all_urls = [(url, lastmod) for url, lastmod in all_urls if is_bbc_english(url)]
        print(f"    [BBC] filtered {before - len(all_urls)} non-English URLs, kept {len(all_urls)} English")

    seen, filtered = set(), []
    for url, lastmod in all_urls:
        if url in seen:
            continue
        seen.add(url)
        if not is_probably_article_url(url):
            continue
        if lastmod is None or in_range(lastmod):
            filtered.append((url, lastmod))

    filtered.sort(key=lambda x: x[1] or AFTER_DATE, reverse=True)
    if not filtered:
        print(f"  ⚠️ [{name}] 0 candidate URLs found across all discovery tiers "
              f"(see [sitemap] lines above) — last tier tried: {tier}")
    else:
        print(f"  ✅ [{name}] {len(filtered)} candidate article URLs in date range (via {tier})")
    return filtered


# ─── PHASE 1: PLAIN-REQUESTS EXTRACTION ──────────────────────────────────────
def extract_from_html(html, url):
    try:
        result = trafilatura.extract(
            html, url=url, output_format="json", with_metadata=True,
            include_comments=False, favor_precision=True,
        )
        if not result:
            return None
        data = json.loads(result)
        content = (data.get("text") or "").strip()
        if len(content) < 200 or looks_like_paywall(content):
            return None
        return {
            "title": data.get("title") or "",
            "author": data.get("author") or "",
            "content": content,
            "date": parse_any_date(data.get("date")),
        }
    except Exception:
        return None


def fetch_and_extract_requests(url):
    """Returns (data_or_None, reason_str). reason_str is only meaningful when
    data is None -- used for the debug failure printout."""
    last_reason = "unknown"
    for attempt in range(REQUEST_RETRIES + 1):
        time.sleep(random.uniform(*REQUEST_JITTER))  # look less bot-like, cheap insurance
        try:
            downloaded = trafilatura.fetch_url(url)
            if not downloaded:
                last_reason = "no response / fetch_url returned nothing (often 403/blocked or timeout)"
                time.sleep(0.5 * (attempt + 1))
                continue
            data = extract_from_html(downloaded, url)
            if data is None:
                last_reason = "page fetched OK but no usable article content extracted (too short, paywall, or non-article page)"
                return None, last_reason
            return data, None
        except Exception as e:
            last_reason = f"{type(e).__name__}: {e}"
        time.sleep(0.5 * (attempt + 1))
    return None, last_reason


# ─── PHASE 2: HEADLESS BROWSER FALLBACK ──────────────────────────────────────
def run_browser_fallback(urls):
    """Retries a list of URLs with a real headless browser. Returns
    {url: extracted_dict_or_None}. Isolated so a Playwright crash can't take
    down the whole scraper -- caller wraps this in try/except too."""
    if not urls:
        return {}
    try:
        import asyncio
        from playwright.async_api import async_playwright
    except ImportError:
        print("  ⚠️ Playwright not installed — skipping browser fallback for this batch. "
              "Run: pip install playwright && playwright install chromium")
        return {}

    results = {}

    async def process(context, url):
        page = await context.new_page()
        try:
            await page.goto(url, timeout=PHASE2_NAV_TIMEOUT_MS, wait_until="domcontentloaded")
            await page.wait_for_timeout(1500)
            html = await page.content()
            results[url] = extract_from_html(html, url)
        except Exception:
            results[url] = None
        finally:
            await page.close()

    async def worker(chunk, playwright):
        browser = None
        try:
            browser = await playwright.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-blink-features=AutomationControlled"],
            )
            context = await browser.new_context(user_agent=HEADERS["User-Agent"], locale="en-US")
            sem = asyncio.Semaphore(TABS_PER_BROWSER)

            async def bound(u):
                async with sem:
                    await process(context, u)

            await asyncio.gather(*[bound(u) for u in chunk])
        except Exception as e:
            print(f"    ⚠️ browser worker error: {e}")
        finally:
            if browser:
                try:
                    await browser.close()
                except Exception:
                    pass

    async def main():
        async with async_playwright() as p:
            chunk_size = max(1, (len(urls) // PHASE2_BROWSERS) + 1)
            chunks = [urls[i:i + chunk_size] for i in range(0, len(urls), chunk_size)]
            await asyncio.gather(*[worker(c, p) for c in chunks if c])

    try:
        asyncio.run(main())
    except Exception as e:
        print(f"  ⚠️ Browser fallback phase failed entirely: {e}")
    return results


# ─── PER-SOURCE PIPELINE ─────────────────────────────────────────────────────
def run_source(name, homepage, seen_urls, status):
    """Runs discovery + phase 1 + phase 2 for one source. Returns (ok_count,
    attempted_count). Never raises -- internal errors are caught and logged
    so one bad source can't kill the whole run."""
    ok = 0
    attempted = 0
    try:
        candidates = discover_source_urls(name, homepage)
    except Exception as e:
        print(f"  ❌ [{name}] discovery failed entirely: {e}")
        return 0, 0

    todo = [u for u, _ in candidates if u not in seen_urls]
    if MAX_PER_SOURCE:
        todo = todo[:MAX_PER_SOURCE]
    attempted = len(todo)
    if not todo:
        print(f"  [{name}] nothing new to do (already scraped or no candidates).")
        return 0, 0

    print(f"  📰 [{name}] Phase 1 (requests): {len(todo)} articles, {ENRICH_WORKERS} workers")
    needs_browser = []
    processed = 0
    debug_shown = 0

    with ThreadPoolExecutor(max_workers=ENRICH_WORKERS) as ex:
        futures = {ex.submit(fetch_and_extract_requests, u): u for u in todo}
        for future in as_completed(futures):
            url = futures[future]
            processed += 1
            try:
                data, reason = future.result()
            except Exception as e:
                data, reason = None, f"future crashed: {e}"

            if data and (data["date"] is None or in_range(data["date"])):
                try:
                    append_row_immediately({
                        "source": name, "title": data["title"],
                        "publish_time_ny": to_ny_str(data["date"]),
                        "author": data["author"], "content": data["content"], "url": url,
                    })
                    set_status(status, url, "done")
                    seen_urls.add(url)
                    ok += 1
                except Exception as e:
                    # Write failed even after retries -- log it and move on
                    # instead of crashing the whole source. Deliberately do
                    # NOT set_status/seen_urls here: leaving this URL
                    # untouched means the next run will retry it instead of
                    # permanently losing the article.
                    print(f"    ⚠️ [{name}] CSV write failed after retries, will retry next run: {url}\n        reason: {e}")
            elif data:  # extracted fine but date out of range
                set_status(status, url, "done")  # don't retry it, it's just outside our window
                seen_urls.add(url)
            else:
                needs_browser.append(url)
                if debug_shown < DEBUG_FAILURES_PER_SOURCE:
                    print(f"    ⚠️ [{name}] phase1 fail: {url}\n        reason: {reason}")
                    debug_shown += 1

            if processed % SAVE_EVERY == 0:
                save_status_atomic(status)
                print(f"    [{name}] phase1 {processed}/{len(todo)}  ok={ok}  needs_browser={len(needs_browser)}", flush=True)

    save_status_atomic(status)
    print(f"  [{name}] Phase 1 done: ok={ok}  needs_browser={len(needs_browser)}")

    if PHASE2_ENABLED and needs_browser:
        print(f"  🌐 [{name}] Phase 2 (headless browser): retrying {len(needs_browser)} URLs")
        try:
            browser_results = run_browser_fallback(needs_browser)
        except Exception as e:
            print(f"  ❌ [{name}] Phase 2 crashed, treating remaining as failed: {e}")
            browser_results = {}

        for url in needs_browser:
            data = browser_results.get(url)
            wrote_ok = True
            if data and (data["date"] is None or in_range(data["date"])):
                try:
                    append_row_immediately({
                        "source": name, "title": data["title"],
                        "publish_time_ny": to_ny_str(data["date"]),
                        "author": data["author"], "content": data["content"], "url": url,
                    })
                    ok += 1
                except Exception as e:
                    wrote_ok = False
                    print(f"    ⚠️ [{name}] CSV write failed after retries, will retry next run: {url}\n        reason: {e}")
            if wrote_ok:
                set_status(status, url, "done" if data else "failed_final")
                seen_urls.add(url)
            # else: leave URL out of status/seen_urls entirely so the next
            # run retries it rather than treating a lost row as "done".

        save_status_atomic(status)
        print(f"  [{name}] Phase 2 done. Source total: ok={ok}/{attempted}")

    return ok, attempted


BACKUP_QUEUE_LOCK = threading.Lock()


def process_slot(primary_name, primary_home, backup_queue, seen_urls, status):
    """Runs a source; if it underperforms, swaps in backups (up to
    MAX_SWAPS_PER_SLOT times) so this 'slot' still ends up productive.
    Safe to call concurrently for different slots — backup_queue.pop() is
    lock-protected so two slots can never grab the same backup source.

    Returns (final_name, ok_count, tried_names_list) so the caller can
    enforce exactly 10 distinct sources in the final CSV."""
    name, home = primary_name, primary_home
    swaps = 0
    best = (name, 0, 0)
    tried_names = [name]

    while True:
        print(f"\n{'='*70}\n  SOURCE: {name}\n{'='*70}")
        try:
            ok, attempted = run_source(name, home, seen_urls, status)
        except Exception as e:
            print(f"  ❌ [{name}] unexpected error, skipping source: {e}")
            traceback.print_exc()
            ok, attempted = 0, 0

        if ok > best[1]:
            best = (name, ok, attempted)

        success_rate = (ok / attempted) if attempted else 0.0
        underperforming = (attempted == 0) or (success_rate < MIN_SUCCESS_RATE)

        with BACKUP_QUEUE_LOCK:
            can_swap = swaps < MAX_SWAPS_PER_SLOT and bool(backup_queue)
            next_item = backup_queue.pop(0) if (underperforming and can_swap) else None

        if next_item is None:
            if underperforming:
                reason = "found 0 candidate URLs" if attempted == 0 else f"stayed under {MIN_SUCCESS_RATE:.0%} success rate"
                print(f"  ⚠️ [{name}] {reason} even after backups — keeping best result ({best[0]}: {best[1]} articles).")
            return best[0], best[1], tried_names

        next_name, next_home = next_item
        reason = "found 0 candidate URLs" if attempted == 0 else f"only {ok}/{attempted} ({success_rate:.0%}, < {MIN_SUCCESS_RATE:.0%})"
        print(f"  🔁 [{name}] {reason} — swapping in backup source: {next_name}")
        name, home = next_name, next_home
        tried_names.append(name)
        swaps += 1


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 70)
    print(f"  NEWS SCRAPER v2 — {AFTER_DATE.date()} to {BEFORE_DATE.date()} (last {DAYS_BACK} days)")
    print(f"  Primary sources: {', '.join(PRIMARY_SOURCES)}")
    print(f"  Per-source cap: {MAX_PER_SOURCE or 'UNCAPPED'}  |  Phase 2 browser fallback: {PHASE2_ENABLED}")
    print(f"  Running {SOURCE_PARALLELISM} sources in parallel")
    print("=" * 70)

    status = load_status()
    csv_urls = load_urls_already_in_csv()
    seen_urls = set(u for u, s in status.items() if s in ("done",)) | csv_urls
    print(f"  Resuming — {len(seen_urls)} URLs already accounted for (status file + existing CSV).\n")

    backup_queue = list(BACKUP_SOURCES)
    # Keep results keyed by ORIGINAL primary name so the final summary can
    # print in a stable, predictable order even though sources finish in
    # whatever order the parallel run happens to complete them.
    results_map = {}
    results_lock = threading.Lock()

    slot_tried = {}  # primary_name -> list of source names tried in this slot

    def slot_worker(primary_name, primary_home):
        try:
            final_name, ok, tried = process_slot(primary_name, primary_home, backup_queue, seen_urls, status)
        except Exception as e:
            print(f"  ❌ Slot for {primary_name} failed unrecoverably: {e}")
            traceback.print_exc()
            final_name, ok, tried = primary_name, 0, [primary_name]
        with results_lock:
            results_map[primary_name] = (final_name, ok)
            slot_tried[primary_name] = tried

    with ThreadPoolExecutor(max_workers=SOURCE_PARALLELISM) as ex:
        futures = [ex.submit(slot_worker, n, h) for n, h in PRIMARY_SOURCES.items()]
        for f in as_completed(futures):
            pass  # slot_worker handles its own exceptions and result recording

    # ─── Enforce exactly 10 distinct sources in the CSV ─────────────────────
    # If a slot swapped sources, both the primary and backup may have written
    # rows to the CSV during their respective runs. We filter the CSV to keep
    # only rows from the WINNING source of each slot, guaranteeing exactly 10
    # distinct source names in the final dataset.
    winners = {final_name for final_name, _ in results_map.values()}
    all_tried = set()
    for tried_list in slot_tried.values():
        all_tried.update(tried_list)
    losers = all_tried - winners

    if losers:
        print("\n" + "-" * 70)
        print("  CLEANUP: removing rows from swapped-out (loser) sources")
        print("-" * 70)
        removed_counts = {}
        kept_rows = []
        try:
            with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    src = row.get("source", "")
                    if src in losers:
                        removed_counts[src] = removed_counts.get(src, 0) + 1
                    else:
                        kept_rows.append(row)
            with open(CSV_FILE, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerows(kept_rows)
            for src, cnt in sorted(removed_counts.items()):
                print(f"    removed {cnt:4d} rows from '{src}'")
            print(f"    kept {len(kept_rows)} rows from winning sources")
        except Exception as e:
            print(f"    ⚠️ CSV cleanup failed (non-critical): {e}")
        print("-" * 70)

    print("\n" + "=" * 70)
    print("  FINAL SUMMARY")
    print("=" * 70)
    total = 0
    for primary_name in PRIMARY_SOURCES:  # stable, original order
        final_name, ok = results_map.get(primary_name, (primary_name, 0))
        label = final_name if final_name == primary_name else f"{final_name} (replaced {primary_name})"
        print(f"  {label:35s} {ok:6d} articles")
        total += ok
    print(f"  {'TOTAL':35s} {total:6d} articles this run")
    print(f"  CSV file: {CSV_FILE}")
    print("=" * 70)

# =============================================================================
# README / NOTES
# -----------------------------------------------------------------------------
# CRASH SAFETY: rows are written (and fsync'd) to news_dataset.csv the instant
# they're produced -- there is no in-memory buffer that could lose data on a
# crash. The status checkpoint (url_status.json) is written atomically (temp
# file + os.replace), so even a crash mid-save leaves a valid file, never a
# corrupted half-written one. On startup, dedup uses BOTH url_status.json AND
# whatever URLs are already sitting in news_dataset.csv, so you're protected
# even if one of those two files is deleted or out of sync -- re-running the
# script can never produce duplicate rows.
#
# PARALLELISM: SOURCE_PARALLELISM sources run at the same time (each with its
# own ENRICH_WORKERS threads and, if needed, its own Phase 2 browser), which
# is a big wall-clock win over doing all 10 sources one after another. The
# shared backup queue and results dict are lock-protected, so this is safe --
# two sources can never grab the same backup or clobber each other's result.
# If your machine or connection struggles with this, lower SOURCE_PARALLELISM
# to 1 (fully sequential, like before) rather than lowering worker counts.
#
# WHY NO GPU: still pure I/O work (HTTP + a headless browser waiting on page
# loads), not compute. Use a CPU runtime.
#
# PHASE 2 / PLAYWRIGHT: only kicks in for URLs phase 1 (plain requests)
# couldn't extract from -- so it's not run on every article, just the
# stubborn ones. First-time setup needs `playwright install chromium` in
# addition to `pip install playwright`. If Playwright isn't installed, the
# script logs a warning and just accepts phase 1's results rather than
# crashing.
#
# DISCOVERY TIERS: for each source, sitemap-from-robots.txt is tried first;
# only if that comes up empty do we try guessed common sitemap paths; only if
# THAT also comes up empty do we try the source's RSS feed (if one is
# configured in RSS_FALLBACKS). This means sources whose sitemap already
# works (most of them) never waste time on the guessing tier at all.
#
# SOURCE SWAP: after both phases, if a source's ok/attempted success rate is
# below MIN_SUCCESS_RATE (default 15%) -- or it found 0 candidate URLs at all
# -- it's automatically replaced with the next name in BACKUP_SOURCES, up to
# MAX_SWAPS_PER_SLOT times per slot. Reuters, Al Jazeera, ABC News, and USA
# Today were moved out of the primary list entirely after two straight test
# runs showed they don't work even with the browser fallback -- they're kept
# as very-last-resort backups rather than deleted, in case it was transient.
#
# CURRENT CONFIG = FAST PRODUCTION RUN (4000/source cap, BBC English-only).
# BBC's sitemap includes 300k+ URLs across all language editions; the
# is_bbc_english() filter keeps only English content so runtime stays
# under ~2 hours instead of 15+. Each source is capped at 4000 articles
# (uncap by setting MAX_PER_SOURCE = None if you want the full firehose).
# With SOURCE_PARALLELISM=3 and ENRICH_WORKERS=30, expect ~90 concurrent
# HTTP requests during Phase 1, plus up to 6 headless browsers in Phase 2.
# =============================================================================
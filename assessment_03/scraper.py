# =============================================================================
#  AI NEWS PIPELINE v5 – 10 SOURCES, 1,600+ ARTICLES (FINAL FIXED)
#  Table: articles_10src_v5
#  CSV: ai_news.csv
# =============================================================================

import time
import feedparser
import json
import os
import csv
import re
import random
import asyncio
import sys
import io

if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from datetime import datetime
from zoneinfo import ZoneInfo
from typing import List, Dict, Optional, Set
from urllib.parse import urlparse, urljoin
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from bs4 import BeautifulSoup
import psycopg2
from psycopg2.extras import execute_values

# ─── DATABASE ───────────────────────────────────────────────────────────────
DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "news_scraper",
    "user": "ai_user",
    "password": "ai123"
}

TABLE_NAME = "articles_10src_v5"

# ─── CONFIG ─────────────────────────────────────────────────────────────────
AFTER_DATE = "2023-01-01"
BEFORE_DATE = "2026-07-30"

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

ENRICH_WORKERS = 50
REQUEST_TIMEOUT = 15
ENRICH_SAVE_INTERVAL = 100

SKIP_BROWSER = False
PHASE2_BROWSERS = 3
TABS_PER_BROWSER = 4

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
}

RSS_HEADERS = {
    "User-Agent": HEADERS["User-Agent"],
    "Accept": "application/rss+xml, application/xml, text/xml, application/atom+xml, */*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# ─── AI KEYWORD FILTER ──────────────────────────────────────────────────────
AI_KEYWORDS = [
    "ai", "artificial intelligence", "machine learning", "deep learning",
    "neural network", "neural", "llm", "large language model", "gpt", "chatgpt",
    "openai", "anthropic", "claude", "gemini", "bard", "copilot", "grok", "xai",
    "midjourney", "stable diffusion", "dall-e", "dall·e", "generative ai",
    "foundation model", "transformer", "autonomous", "robotics", "nlp",
    "natural language processing", "computer vision", "nvidia", "h100", "a100",
    "singularity", "agi", "agent", "multimodal", "fine-tuning", "inference",
    "training", "dataset", "benchmark", "deepmind", "meta ai", "mistral",
    "cohere", "perplexity", "sora", "runway", "elevenlabs", "hugging face",
    "langchain", "rag", "vector database", "embedding", "prompt engineering",
    "hallucination", "alignment", "rlhf", "synthetic data", "federated learning",
    "edge ai", "on-device", "quantization", "superintelligence", "compute",
    "algorithm", "model", "llama", "mixtral", "palm", "bert", "diffusion",
    "sam altman", "demis hassabis", "yan lecun", "geoffrey hinton", "andrew ng",
    "sundar pichai ai", "satya nadella ai", "elon musk ai", "google ai",
    "amazon ai", "microsoft ai", "apple intelligence", "siri", "alexa",
]

def is_ai_related(text: str) -> bool:
    if not text:
        return False
    text_lower = text.lower()
    return any(kw in text_lower for kw in AI_KEYWORDS)

# ─── EXACTLY 10 SOURCES ─────────────────────────────────────────────────────
# 3 WP API sources (9to5 network - proven working)
# 7 RSS sources (category-specific, skip_ai_filter=True for curated feeds)
SOURCES_CONFIG = {
    # WP API — 9to5 network (proven working, gives 250-300+ articles each)
    "9to5Google": {
        "strategy": "wp_api",
        "api_base": "https://9to5google.com/wp-json/wp/v2/posts",
        "per_page": 100,
        "pages": 40,
        "target": 300,
    },
    "9to5Mac": {
        "strategy": "wp_api",
        "api_base": "https://9to5mac.com/wp-json/wp/v2/posts",
        "per_page": 100,
        "pages": 40,
        "target": 250,
    },
    "Electrek": {
        "strategy": "wp_api",
        "api_base": "https://electrek.co/wp-json/wp/v2/posts",
        "per_page": 100,
        "pages": 35,
        "target": 200,
    },

    # RSS — curated AI feeds (skip_ai_filter=True because feed is already AI-filtered)
    "Ars Technica": {
        "strategy": "rss_wp",
        "feed_url": "https://arstechnica.com/tag/artificial-intelligence/feed/",
        "pages": 5,
        "target": 80,
        "skip_ai_filter": True,  # Feed is AI-tagged
        "backup_strategy": "html_listing",
        "listing_url": "https://arstechnica.com/tag/artificial-intelligence/",
        "listing_pages": 15,
        "url_patterns": ["/20"],
    },
    "The Verge": {
        "strategy": "rss_wp",
        "feed_url": "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml",
        "pages": 5,
        "target": 80,
        "skip_ai_filter": True,  # Feed is AI-tagged
        "backup_strategy": "html_listing",
        "listing_url": "https://www.theverge.com/ai-artificial-intelligence",
        "listing_pages": 15,
        "url_patterns": ["/20", "/ai-artificial-intelligence/"],
    },
    "Wired": {
        "strategy": "rss_wp",
        "feed_url": "https://www.wired.com/feed/tag/ai/latest/rss",
        "pages": 5,
        "target": 60,
        "skip_ai_filter": True,  # Feed is AI-tagged
    },
    "Engadget": {
        "strategy": "rss_wp",
        "feed_url": "https://www.engadget.com/rss.xml",
        "pages": 30,
        "target": 150,
        "skip_ai_filter": False,  # Main feed, needs AI filter
        "backup_strategy": "html_listing",
        "listing_url": "https://www.engadget.com/tag/ai/",
        "listing_pages": 15,
        "url_patterns": ["/20"],
    },
    "Mashable": {
        "strategy": "rss_wp",
        "feed_url": "https://mashable.com/feeds/rss/tech",
        "pages": 30,
        "target": 200,
        "skip_ai_filter": False,  # Tech feed, needs AI filter
        "backup_strategy": "html_listing",
        "listing_url": "https://mashable.com/tech/",
        "listing_pages": 15,
        "url_patterns": ["/20", "/tech/"],
    },
    "The Register": {
        "strategy": "rss_wp",
        "feed_url": "https://www.theregister.com/software/ai_ml/headlines.atom",
        "pages": 5,
        "target": 150,
        "skip_ai_filter": True,  # Feed is AI-tagged
        "backup_strategy": "html_listing",
        "listing_url": "https://www.theregister.com/software/ai_ml/",
        "listing_pages": 20,
        "url_patterns": ["/20"],
    },
    "MarkTechPost": {
        "strategy": "rss_wp",
        "feed_url": "https://www.marktechpost.com/feed/",
        "pages": 30,
        "target": 250,
        "skip_ai_filter": True,  # Entire site is AI-focused
        "backup_strategy": "html_listing",
        "listing_url": "https://www.marktechpost.com/",
        "listing_pages": 15,
        "url_patterns": ["/20"],
    },
}

# ─── DATABASE HELPERS ───────────────────────────────────────────────────────
def get_db_conn():
    return psycopg2.connect(**DB_CONFIG)

def init_db():
    conn = get_db_conn()
    cur = conn.cursor()
    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
            id SERIAL PRIMARY KEY,
            source VARCHAR(255) NOT NULL,
            title TEXT NOT NULL,
            publish_time TEXT,
            description TEXT,
            content TEXT,
            url TEXT UNIQUE NOT NULL,
            google_url TEXT,
            original_published_at TEXT,
            time_source VARCHAR(50),
            time_tier VARCHAR(50),
            enriched BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
            updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
        )
    """)
    cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_source ON {TABLE_NAME}(source)")
    cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_enriched ON {TABLE_NAME}(enriched)")
    cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_url ON {TABLE_NAME}(url)")
    conn.commit()
    cur.close()
    conn.close()
    print(f"  ✅ Table '{TABLE_NAME}' ready.")

def reset_stale_enrichments():
    conn = get_db_conn()
    cur = conn.cursor()
    cur.execute(f"""
        UPDATE {TABLE_NAME}
        SET enriched = FALSE, time_source = 'reset', updated_at = NOW()
        WHERE enriched = TRUE 
          AND (content IS NULL OR TRIM(COALESCE(content, '')) = '' OR LENGTH(COALESCE(content, '')) < 200)
    """)
    reset_count = cur.rowcount
    conn.commit()
    cur.close()
    conn.close()
    if reset_count:
        print(f"  🔄 Reset {reset_count} falsely-enriched rows")
    return reset_count

def get_article_counts():
    conn = get_db_conn()
    cur = conn.cursor()
    cur.execute(f"SELECT COUNT(*), COUNT(*) FILTER (WHERE enriched = TRUE) FROM {TABLE_NAME}")
    total, enriched = cur.fetchone()
    cur.close()
    conn.close()
    return total, enriched

def insert_articles_bulk(articles: List[Dict]):
    if not articles:
        return 0
    conn = get_db_conn()
    cur = conn.cursor()
    values = []
    for art in articles:
        values.append((
            art.get("source", ""),
            art.get("title", ""),
            art.get("publish_time"),
            art.get("description", ""),
            art.get("content", ""),
            art.get("url", ""),
            art.get("google_url", ""),
            art.get("original_published_at", ""),
            art.get("time_source", "rss"),
            art.get("time_tier", "direct"),
            art.get("enriched", False),
        ))
    execute_values(cur, f"""
        INSERT INTO {TABLE_NAME} (source, title, publish_time, description, content, url, google_url,
                              original_published_at, time_source, time_tier, enriched)
        VALUES %s
        ON CONFLICT (url) DO NOTHING
    """, values)
    conn.commit()
    inserted = cur.rowcount
    cur.close()
    conn.close()
    return inserted

def get_unenriched_articles(limit: Optional[int] = None) -> List[Dict]:
    conn = get_db_conn()
    cur = conn.cursor()
    sql = f"""
        SELECT id, source, title, url, original_published_at, description 
        FROM {TABLE_NAME} 
        WHERE enriched = FALSE 
           OR content IS NULL 
           OR TRIM(COALESCE(content, '')) = ''
           OR LENGTH(COALESCE(content, '')) < 200
    """
    if limit:
        sql += f" LIMIT {limit}"
    cur.execute(sql)
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return [
        {
            "id": r[0],
            "source": r[1],
            "title": r[2],
            "url": r[3],
            "original_published_at": r[4],
            "description": r[5],
        }
        for r in rows
    ]

# CRITICAL FIX: Convert datetime to string before passing to TEXT column
def update_article_enriched(article_id: int, published_at, description: str, content: str, time_source: str = "scraped"):
    conn = get_db_conn()
    cur = conn.cursor()
    if content and is_garbage_text(content[:2000]):
        content = ""
    has_content = content and len(content.strip()) >= 200

    if isinstance(published_at, datetime):
        published_at = to_et_str(published_at)

    cur.execute(f"""
        UPDATE {TABLE_NAME} 
        SET publish_time = COALESCE(%s, publish_time),
            description = COALESCE(NULLIF(%s, ''), description),
            content = COALESCE(NULLIF(%s, ''), content),
            time_source = %s,
            time_tier = 'scraped',
            enriched = %s,
            updated_at = NOW()
        WHERE id = %s
    """, (published_at, description, content, time_source, has_content, article_id))
    conn.commit()
    cur.close()
    conn.close()

def mark_article_failed(article_id: int, error: str):
    conn = get_db_conn()
    cur = conn.cursor()
    cur.execute(f"""
        UPDATE {TABLE_NAME} 
        SET time_source = %s,
            updated_at = NOW()
        WHERE id = %s
    """, (f"failed:{error[:100]}", article_id))
    conn.commit()
    cur.close()
    conn.close()

def export_db_to_csv(csv_path: str):
    conn = get_db_conn()
    cur = conn.cursor()
    cur.execute(f"""
        SELECT source, title, 
               COALESCE(publish_time, original_published_at, '') as publish_time,
               COALESCE(description, '') as description,
               COALESCE(content, '') as content,
               url, google_url
        FROM {TABLE_NAME}
        ORDER BY id
    """)
    rows = cur.fetchall()
    cur.close()
    conn.close()

    if not rows:
        print("⚠️ No articles to export.")
        return

    fieldnames = ["source", "title", "publish_time", "description", "content", "url", "google_url"]

    if not os.path.isabs(csv_path):
        script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.getcwd()
        csv_path = os.path.join(script_dir, csv_path)

    def write_to(path):
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fieldnames)
            writer.writerows(rows)
        return path

    try:
        final_path = write_to(csv_path)
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        alt_name = f"ai_news_10src_v5_{ts}.csv"
        alt_path = os.path.join(os.path.expanduser("~"), "Desktop", alt_name)
        print(f"  ⚠️ Permission denied for:\n     {csv_path}")
        print(f"  💾 Saving to Desktop instead:")
        final_path = write_to(alt_path)

    print(f"💾 Exported {len(rows)} articles to:\n   {final_path}")
    with_pub = sum(1 for r in rows if r[2])
    with_desc = sum(1 for r in rows if r[3])
    with_content = sum(1 for r in rows if r[4] and len(r[4]) > 200 and not is_garbage_text(r[4][:500]))
    print(f"\n{'='*60}")
    print(f"  EXPORT SUMMARY")
    print(f"  Total articles    : {len(rows)}")
    print(f"  With publish_time : {with_pub}")
    print(f"  With description  : {with_desc}")
    print(f"  With good content : {with_content}")
    print(f"{'='*60}")

# ─── GARBAGE DETECTION ───────────────────────────────────────────────────────
def is_garbage_text(text: str) -> bool:
    if not text or len(text) < 50:
        return False
    sample = text[:3000]
    if '\x00' in sample:
        return True
    try:
        text_bytes = sample.encode('utf-8', errors='ignore')
        binary_sigs = [b'%PDF', b'\x89PNG', b'GIF8', b'PK\x03\x04', b'\xff\xd8\xff', b'\x1f\x8b\x08']
        for sig in binary_sigs:
            if sig in text_bytes:
                return True
    except Exception:
        pass
    if sample.count('�') > 5:
        return True
    control_chars = sum(1 for c in sample if ord(c) < 32 and c not in '\n\r\t')
    if control_chars > len(sample) * 0.15:
        return True
    return False

def clean_garbage_rows():
    conn = get_db_conn()
    cur = conn.cursor()
    cur.execute(f"SELECT id, content FROM {TABLE_NAME} WHERE content IS NOT NULL AND LENGTH(content) > 0")
    rows = cur.fetchall()
    garbage_ids = [r[0] for r in rows if r[1] and is_garbage_text(r[1])]

    if not garbage_ids:
        print("  ✅ No garbage rows found")
        cur.close()
        conn.close()
        return

    total_rows = len(rows)
    if len(garbage_ids) > total_rows * 0.20:
        print(f"  ⚠️ WARNING: {len(garbage_ids)}/{total_rows} flagged. Aborting cleanup.")
        cur.close()
        conn.close()
        return

    cur.execute(f"""
        UPDATE {TABLE_NAME} 
        SET content = '', enriched = FALSE, time_source = 'garbage_reset', updated_at = NOW()
        WHERE id = ANY(%s)
    """, (garbage_ids,))
    conn.commit()
    print(f"  🗑️ Reset {len(garbage_ids)} garbage rows (content cleared, ready for re-enrichment)")
    cur.close()
    conn.close()

# ─── DATE HELPERS ────────────────────────────────────────────────────────────
def to_et_str(dt):
    if dt is None:
        return None
    dt = dt.astimezone(ET)
    abbr = "EDT" if dt.dst() and dt.dst().total_seconds() != 0 else "EST"
    return dt.strftime(f"%Y-%m-%d %I:%M:%S %p {abbr}")

def parse_dt(text):
    if not text:
        return None
    text = text.strip()
    text = re.sub(r"(\.\d{6})\d+", r"\1", text)
    text = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", text)
    for fmt in [
        "%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M%z", "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S%z", "%Y-%m-%d %H:%M:%S",
        "%a, %d %b %Y %H:%M:%S %z", "%a, %d %b %Y %H:%M:%S %Z",
    ]:
        try:
            dt = datetime.strptime(text, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt
        except Exception:
            pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt
    except Exception:
        pass
    return None

def dt_in_range(dt) -> bool:
    if dt is None:
        return True
    after = datetime.strptime(AFTER_DATE, "%Y-%m-%d").replace(tzinfo=UTC)
    before = datetime.strptime(BEFORE_DATE, "%Y-%m-%d").replace(tzinfo=UTC, hour=23, minute=59, second=59)
    return after <= dt <= before

def clean_html(html_text: str) -> str:
    if not html_text:
        return ""
    soup = BeautifulSoup(html_text, "lxml")
    return soup.get_text(separator=" ", strip=True)

# ─── PHASE 1: COLLECTORS ──────────────────────────────────────────────────────
def fetch_wp_api(source_name: str, config: Dict) -> List[Dict]:
    articles = []
    base_url = config["api_base"]
    per_page = config["per_page"]
    pages = config["pages"]
    target = config.get("target", 200)

    print(f"\n  📡 [{source_name}] WP API (target: {target}, pages: {pages})")

    for page in range(1, pages + 1):
        if len(articles) >= target:
            break

        params = {
            "per_page": per_page,
            "page": page,
            "after": f"{AFTER_DATE}T00:00:00",
            "before": f"{BEFORE_DATE}T23:59:59",
            "_embed": "1"
        }

        try:
            resp = requests.get(base_url, params=params, headers=RSS_HEADERS, timeout=25)
            resp.raise_for_status()
            data = resp.json()

            if not isinstance(data, list):
                print(f"    Page {page}: unexpected response")
                break

            print(f"    Page {page}: {len(data)} posts")

            for post in data:
                title = clean_html(post.get("title", {}).get("rendered", ""))
                link = post.get("link", "")
                date_raw = post.get("date", "")
                excerpt = clean_html(post.get("excerpt", {}).get("rendered", ""))
                content = clean_html(post.get("content", {}).get("rendered", ""))

                if not title or not link:
                    continue

                if not is_ai_related(title + " " + excerpt + " " + content):
                    continue

                dt = parse_dt(date_raw)
                if not dt_in_range(dt):
                    continue

                if content and is_garbage_text(content):
                    content = ""

                articles.append({
                    "source": source_name,
                    "title": title,
                    "url": link,
                    "google_url": link,
                    "publish_time": to_et_str(dt),
                    "description": excerpt,
                    "content": content if len(content) > 200 else "",
                    "original_published_at": date_raw,
                    "time_source": "wp_api",
                    "time_tier": "api_direct",
                    "enriched": bool(content and len(content) > 200),
                })

            if len(data) < per_page:
                print(f"    Undersized page — end of results.")
                break
            time.sleep(random.uniform(0.3, 1.0))

        except Exception as e:
            print(f"    Page {page} failed: {e}")
            break

    print(f"  ✅ [{source_name}] {len(articles)} AI-related from API")
    return articles

def fetch_rss_wp(source_name: str, config: Dict) -> List[Dict]:
    articles = []
    base_url = config["feed_url"]
    pages = config.get("pages", 1)
    target = config.get("target", 160)
    skip_ai_filter = config.get("skip_ai_filter", False)

    print(f"\n  📡 [{source_name}] RSS (target: {target}, max pages: {pages}, skip_ai={skip_ai_filter})")

    seen_urls: Set[str] = set()
    consecutive_empty = 0
    skipped_ai = 0
    skipped_date = 0

    for page in range(1, pages + 1):
        if len(articles) >= target:
            break

        url = f"{base_url}?paged={page}" if page > 1 else base_url
        print(f"    Page {page}: {url[:80]}...")

        try:
            feed = feedparser.parse(url, request_headers=RSS_HEADERS)
            entries = feed.entries

            if not entries:
                consecutive_empty += 1
                print(f"    No entries (consecutive empty: {consecutive_empty})")
                if consecutive_empty >= 2:
                    break
                continue
            else:
                consecutive_empty = 0

            new_entries = [e for e in entries if e.get("link") not in seen_urls]
            dup_rate = 1 - (len(new_entries) / len(entries)) if entries else 0

            if dup_rate > 0.8 and page > 1:
                print(f"    ⚠️ {int(dup_rate*100)}% duplicates — pagination dead.")
                break

            print(f"    Got {len(entries)} entries ({len(new_entries)} new)")

            for entry in new_entries:
                link = entry.get("link", "")
                title = entry.get("title", "")
                published = entry.get("published", "") or entry.get("updated", "") or entry.get("pubDate", "")
                summary = entry.get("summary", "") or entry.get("description", "")

                if not link or not title:
                    continue

                seen_urls.add(link)

                # CRITICAL FIX: Skip AI filter for curated/category feeds
                if not skip_ai_filter:
                    if not is_ai_related(title + " " + summary):
                        skipped_ai += 1
                        continue

                dt = parse_dt(published)
                if not dt_in_range(dt):
                    skipped_date += 1
                    continue

                articles.append({
                    "source": source_name,
                    "title": title,
                    "url": link,
                    "google_url": link,
                    "publish_time": to_et_str(dt),
                    "description": clean_html(summary),
                    "content": "",
                    "original_published_at": published,
                    "time_source": "rss",
                    "time_tier": "direct",
                    "enriched": False,
                })

            time.sleep(random.uniform(0.8, 1.8))

        except Exception as e:
            print(f"    Error: {e}")
            break

    print(f"  ✅ [{source_name}] {len(articles)} from RSS (skipped_ai={skipped_ai}, skipped_date={skipped_date})")
    return articles

def fetch_html_listing(source_name: str, config: Dict) -> List[Dict]:
    listing_url = config.get("listing_url")
    listing_pages = config.get("listing_pages", 8)
    target = config.get("target", 160)
    url_patterns = config.get("url_patterns", [])
    skip_ai_filter = config.get("skip_ai_filter", False)

    if not listing_url:
        return []

    articles = []
    seen: Set[str] = set()
    base_domain = get_domain(listing_url)

    print(f"\n  🌐 [{source_name}] HTML listing (target: {target})")

    for page in range(1, listing_pages + 1):
        if len(articles) >= target:
            break

        urls_to_try = []
        if page == 1:
            urls_to_try.append(listing_url)
        else:
            urls_to_try.append(f"{listing_url}?page={page}")
            urls_to_try.append(f"{listing_url}page/{page}/")
            urls_to_try.append(f"{listing_url}p/{page}/")
            urls_to_try.append(f"{listing_url}{page}/")

        page_found = False
        for url in urls_to_try:
            try:
                resp = requests.get(url, headers=HEADERS, timeout=15)
                resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "lxml")

                count_before = len(articles)

                link_candidates = []

                for h in soup.find_all(["h2", "h3", "h4"]):
                    a = h.find("a", href=True)
                    if a:
                        link_candidates.append(a)

                for art in soup.find_all("article"):
                    for a in art.find_all("a", href=True):
                        link_candidates.append(a)

                for a in soup.find_all("a", attrs={"data-testid": True}):
                    if "title" in a.get("data-testid", "").lower() or "card" in a.get("data-testid", "").lower():
                        link_candidates.append(a)

                if not link_candidates:
                    link_candidates = soup.find_all("a", href=True)

                for a in link_candidates:
                    href = a.get("href", "")
                    title_text = a.get_text(strip=True)

                    if not title_text or len(title_text) < 15 or len(title_text) > 150:
                        continue

                    href = urljoin(url, href)

                    if base_domain not in get_domain(href):
                        continue

                    is_article = False
                    for pattern in url_patterns:
                        if pattern in href.lower():
                            is_article = True
                            break

                    if not is_article:
                        if re.search(r'/\d{4}/\d{2}/\d{2}/', href) or \
                           re.search(r'/\d{4}/\d{2}/', href) or \
                           (len(href) > 50 and href.count("-") > 2 and not href.endswith((".jpg", ".png", ".pdf", ".css", ".js"))):
                            is_article = True

                    if not is_article:
                        continue

                    if not skip_ai_filter:
                        if not is_ai_related(title_text + " " + href):
                            continue

                    if href in seen:
                        continue
                    seen.add(href)

                    dt = None
                    m = re.search(r'/(20\d{2})/(\d{2})/(\d{2})/', href)
                    if not m:
                        m = re.search(r'/(20\d{2})/(\d{2})/', href)
                    if m:
                        try:
                            if len(m.groups()) == 3:
                                dt = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=UTC)
                            else:
                                dt = datetime(int(m.group(1)), int(m.group(2)), 1, tzinfo=UTC)
                            if not dt_in_range(dt):
                                continue
                        except:
                            pass

                    articles.append({
                        "source": source_name,
                        "title": title_text,
                        "url": href,
                        "google_url": href,
                        "publish_time": to_et_str(dt) if dt else None,
                        "description": "",
                        "content": "",
                        "original_published_at": None,
                        "time_source": "html_listing",
                        "time_tier": "listing",
                        "enriched": False,
                    })

                if len(articles) > count_before:
                    page_found = True
                    print(f"    Page {page} ({url[-30:]}): +{len(articles) - count_before} articles")
                    break

            except Exception as e:
                continue

        if not page_found:
            print(f"    Page {page}: no new articles")

        time.sleep(random.uniform(1.5, 3.0))

    print(f"  ✅ [{source_name}] {len(articles)} from HTML listing")
    return articles

def collect_all_articles():
    total_before, _ = get_article_counts()
    print(f"📊 Table '{TABLE_NAME}' currently has {total_before} articles")
    print(f"🚀 Collecting from {len(SOURCES_CONFIG)} sources...")
    print("=" * 70)

    for name, cfg in SOURCES_CONFIG.items():
        arts = []

        if cfg["strategy"] == "wp_api":
            arts = fetch_wp_api(name, cfg)
        elif cfg["strategy"] == "rss_wp":
            arts = fetch_rss_wp(name, cfg)

        if cfg.get("backup_strategy") == "html_listing" and len(arts) < cfg.get("target", 160) * 0.5:
            print(f"  ↪️ RSS under-delivered ({len(arts)}), trying HTML listing...")
            backup_arts = fetch_html_listing(name, cfg)
            arts.extend(backup_arts)

        if arts:
            inserted = insert_articles_bulk(arts)
            print(f"     💾 Inserted {inserted} new to DB")

    total_after, enriched_after = get_article_counts()
    print(f"\n{'='*70}")
    print(f"📊 COLLECTION DONE")
    print(f"  Total in DB: {total_after} (new: {total_after - total_before})")
    print(f"  Pre-enriched: {enriched_after}")
    print(f"{'='*70}")

# ─── PHASE 2: ENRICHMENT ─────────────────────────────────────────────────────
CF_SIGNATURES = [
    "just a moment", "checking your browser", "cf-browser-verification",
    "challenge-platform", "enable javascript and cookies to continue",
]

def is_blocked(html):
    if not html:
        return True
    low = html.lower()[:3000]
    return any(s in low for s in CF_SIGNATURES)

def get_domain(url):
    try:
        return urlparse(url).netloc.lstrip("www.")
    except Exception:
        return ""

SKIP_SOURCES = {
    "wsj.com", "bloomberg.com", "msn.com", "bizjournals.com",
    "kiplinger.com", "livemint.com", "business-standard.com",
    "stocktwits.com", "mlq.ai",
}

def should_skip(source, domain=""):
    s = source.lower()
    d = domain.lower()
    return any(skip in s or skip in d for skip in SKIP_SOURCES)

def extract_from_jsonld(soup):
    result = {"date": None, "description": "", "body": ""}
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            if not script.string:
                continue
            data = json.loads(script.string)
            items = data if isinstance(data, list) else [data]
            for item in items:
                if not isinstance(item, dict):
                    continue
                nodes = [item] + item.get("@graph", [])
                for node in nodes:
                    if not isinstance(node, dict):
                        continue
                    if not result["date"]:
                        for key in ("datePublished", "dateCreated", "uploadDate"):
                            if node.get(key):
                                result["date"] = parse_dt(node[key])
                                if result["date"]:
                                    break
                    if not result["description"] and node.get("description"):
                        result["description"] = node["description"][:500]
                    if not result["body"] and node.get("articleBody"):
                        result["body"] = node["articleBody"][:800]
        except Exception:
            continue
        if result["date"] and result["description"]:
            break
    return result

def extract_from_meta(soup):
    props = [
        "article:published_time", "og:published_time", "datePublished",
        "pubdate", "publish_date", "date", "DC.date.issued", "sailthru.date",
    ]
    for prop in props:
        tag = soup.find("meta", property=prop) or soup.find("meta", attrs={"name": prop})
        if tag and tag.get("content"):
            d = parse_dt(tag["content"])
            if d:
                return d
    return None

def extract_from_time_tags(soup):
    for tag in soup.find_all("time"):
        raw = tag.get("datetime") or tag.get_text(strip=True)
        if raw:
            d = parse_dt(raw)
            if d:
                return d
    return None

def extract_from_classes(soup):
    selectors = [
        "[class*='publish']", "[class*='posted']", "[class*='date']",
        "[class*='timestamp']", "[class*='byline']",
        "span[data-testid*='date']", "div[data-testid*='date']",
    ]
    for sel in selectors:
        try:
            for tag in soup.select(sel):
                raw = tag.get("datetime") or tag.get("content") or tag.get_text(strip=True)
                if raw and 4 < len(raw) < 100:
                    d = parse_dt(raw)
                    if d:
                        return d
        except Exception:
            continue
    return None

def extract_description_fallback(soup):
    tag = soup.find("meta", property="og:description")
    if tag and tag.get("content"):
        return tag["content"][:500]
    tag = soup.find("meta", attrs={"name": "description"})
    if tag and tag.get("content"):
        return tag["content"][:500]
    article = soup.find("article")
    if article:
        paras = [p.get_text(strip=True) for p in article.find_all("p")[:6]]
        text = " ".join(p for p in paras if p)
        if text:
            return text[:500]
    return ""

def extract_content_from_soup(soup):
    article = soup.find("article")
    if not article:
        article = soup.find("div", class_=re.compile(
            r"article-body|story-body|post-body|entry-content|article__body|story__body|story-content", re.I))
    if article:
        paras = [p.get_text(strip=True) for p in article.find_all("p")]
    else:
        paras = [p.get_text(strip=True) for p in soup.find_all("p")]
    clean = [p for p in paras if len(p) > 30 and not any(
        w in p.lower() for w in ["cookie", "privacy policy", "terms of service", "all rights reserved", "subscribe"])]
    return "\n\n".join(clean)

def parse_html(html, domain=""):
    if not html or is_blocked(html):
        return None
    if isinstance(html, bytes):
        try:
            html = html.decode('utf-8', errors='replace')
        except:
            return None
    if is_garbage_text(html):
        return None
    soup = BeautifulSoup(html, "lxml")
    ld = extract_from_jsonld(soup)
    date = ld["date"]
    description = ld["description"] or ld["body"]

    if not date:
        date = extract_from_meta(soup)
    if not date:
        date = extract_from_time_tags(soup)
    if not date:
        date = extract_from_classes(soup)

    if not description:
        description = extract_description_fallback(soup)

    content = extract_content_from_soup(soup)
    if content and is_garbage_text(content):
        content = ""
    return {"date": date, "description": description, "content": content}

# ─── ENRICHMENT WORKERS ───────────────────────────────────────────────────────
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

def enrich_worker(item: Dict):
    article_id = item["id"]
    url = item["url"]
    source = item["source"]
    title = item["title"]

    if should_skip(source):
        return {"status": "skip", "id": article_id, "source": source, "title": title}

    domain = get_domain(url)

    try:
        r = SESSION.get(url, timeout=REQUEST_TIMEOUT, allow_redirects=True)
        if r.status_code == 200:
            try:
                html = r.content.decode('utf-8', errors='replace')
            except:
                html = r.text
            if is_garbage_text(html[:2000]):
                return {"status": "error", "id": article_id, "source": source, "title": title, "error": "garbage_encoding"}
            extracted = parse_html(html, domain)
            if extracted:
                return {
                    "status": "ok",
                    "id": article_id,
                    "source": source,
                    "title": title,
                    "extracted": extracted
                }
            return {"status": "needs_browser", "id": article_id, "source": source, "title": title, "url": url}
        if r.status_code in (403, 429, 503):
            return {"status": "needs_browser", "id": article_id, "source": source, "title": title, "url": url}
    except requests.exceptions.Timeout:
        return {"status": "needs_browser", "id": article_id, "source": source, "title": title, "url": url}
    except Exception as e:
        return {"status": "error", "id": article_id, "source": source, "title": title, "error": str(e)}

    return {"status": "needs_browser", "id": article_id, "source": source, "title": title, "url": url}

# ─── PHASE 2B: NODRIVER BROWSER FALLBACK ────────────────────────────────────
async def browser_fallback(items: List[Dict]):
    if not items:
        return

    try:
        import nodriver as uc
    except ImportError:
        print("  [browser] nodriver not installed — skipping")
        for item in items:
            mark_article_failed(item["id"], "nodriver_missing")
        return

    n_browsers = min(PHASE2_BROWSERS, max(1, (len(items) + TABS_PER_BROWSER - 1) // TABS_PER_BROWSER))
    chunks = [[] for _ in range(n_browsers)]
    for i, item in enumerate(items):
        chunks[i % n_browsers].append(item)

    results = {"ok": 0, "no_date": 0, "blocked": 0, "error": 0}
    counter = {"i": 0}
    total = len(items)
    lock = asyncio.Lock()

    async def open_tab_with_retry(browser, url, max_attempts=3, delay=2):
        for attempt in range(max_attempts):
            try:
                tab = await browser.get(url, new_tab=True)
                return tab
            except Exception:
                await asyncio.sleep(delay)
        return None

    async def process_one(browser, item, bid):
        url = item["url"]
        article_id = item["id"]
        source = item["source"]
        title = item["title"][:45]
        domain = get_domain(url)

        async with lock:
            counter["i"] += 1
            idx = counter["i"]

        print(f"  [B{bid}] [{idx}/{total}] {title[:30]}...", end=" ", flush=True)

        try:
            tab = await open_tab_with_retry(browser, url)
            if tab is None:
                raise Exception("Failed to open tab")

            await asyncio.sleep(random.uniform(3, 6))
            await tab.scroll_down(random.randint(200, 500))
            await asyncio.sleep(random.uniform(0.5, 1.5))
            html = await tab.get_content()
            await tab.close()

            if is_blocked(html):
                await asyncio.sleep(10)
                tab2 = await open_tab_with_retry(browser, url, max_attempts=2)
                if tab2 is None:
                    print("⚠️ BLOCKED")
                    async with lock:
                        results["blocked"] += 1
                    mark_article_failed(article_id, "cloudflare_blocked")
                    return
                await asyncio.sleep(4)
                html = await tab2.get_content()
                await tab2.close()
                if is_blocked(html):
                    print("⚠️ BLOCKED")
                    async with lock:
                        results["blocked"] += 1
                    mark_article_failed(article_id, "cloudflare_blocked")
                    return

            extracted = parse_html(html, domain)
            if extracted:
                update_article_enriched(
                    article_id,
                    extracted.get("date"),
                    extracted.get("description", ""),
                    extracted.get("content", ""),
                    "browser"
                )
                desc = extracted.get("description", "")[:60]
                print(f"✓ {extracted['date'] or 'no-date'}  {desc}")
                async with lock:
                    results["ok"] += 1
            else:
                print("✗ no content")
                async with lock:
                    results["no_date"] += 1
                mark_article_failed(article_id, "no_content_in_html")

        except Exception as e:
            print(f"✗ {str(e)[:50]}")
            async with lock:
                results["error"] += 1
            mark_article_failed(article_id, f"browser_error: {str(e)[:80]}")

    async def run_browser(chunk, bid):
        browser = None
        try:
            browser = await uc.start(
                headless=True,
                browser_args=[
                    "--window-size=1280,800",
                    "--disable-blink-features=AutomationControlled",
                    "--lang=en-US",
                    "--no-sandbox",
                ],
            )
            await asyncio.sleep(2)

            for attempt in range(3):
                try:
                    await browser.get("https://www.google.com")
                    break
                except Exception:
                    await asyncio.sleep(2)

            for i in range(0, len(chunk), TABS_PER_BROWSER):
                batch = chunk[i:i + TABS_PER_BROWSER]
                tasks = [process_one(browser, item, bid) for item in batch]
                await asyncio.gather(*tasks)
                await asyncio.sleep(random.uniform(1, 2))

        finally:
            if browser:
                browser.stop()
                await asyncio.sleep(0.5)

    await asyncio.gather(*[run_browser(chunk, bid + 1) for bid, chunk in enumerate(chunks) if chunk])
    print(f"\n  [browser] ok={results['ok']}  no_date={results['no_date']}  "
          f"blocked={results['blocked']}  error={results['error']}")

# ─── ENRICHMENT ORCHESTRATOR ────────────────────────────────────────────────
def run_enrichment():
    print("=" * 80)
    print("  STARTING ENRICHMENT")
    print("=" * 80)

    total_db, enriched_db = get_article_counts()
    print(f"  DB: {total_db} total | {enriched_db} already enriched")

    all_articles = get_unenriched_articles()
    if not all_articles:
        print("  Nothing to enrich.")
        return 0

    print(f"\n  {len(all_articles)} articles need enrichment")

    print(f"\n{'─'*80}")
    print(f"  PHASE 1: HTTP Requests ({ENRICH_WORKERS} workers)")
    print(f"{'─'*80}\n")

    p1_ok = p1_skip = 0
    browser_queue = []
    processed = 0

    ex = ThreadPoolExecutor(max_workers=ENRICH_WORKERS)
    try:
        futures = {ex.submit(enrich_worker, item): item for item in all_articles}
        for future in as_completed(futures):
            processed += 1
            try:
                result = future.result()
                status = result["status"]
                article_id = result["id"]

                if status == "ok":
                    ext = result["extracted"]
                    update_article_enriched(
                        article_id,
                        ext.get("date"),
                        ext.get("description", ""),
                        ext.get("content", ""),
                        "requests"
                    )
                    p1_ok += 1
                    if processed % 20 == 0:
                        print(f"  [{processed}/{len(all_articles)}] ✓ enriched", flush=True)

                elif status == "skip":
                    p1_skip += 1

                elif status == "needs_browser":
                    browser_queue.append({
                        "id": article_id,
                        "url": result.get("url"),
                        "source": result.get("source"),
                        "title": result.get("title"),
                    })

                elif status == "error":
                    mark_article_failed(article_id, result.get("error", "unknown"))

            except Exception as e:
                print(f"  [{processed}] thread error: {e}", flush=True)

            if processed % ENRICH_SAVE_INTERVAL == 0:
                print(f"  💾 Checkpoint {processed}/{len(all_articles)}", flush=True)

    except KeyboardInterrupt:
        print("\n  ⚡ Interrupted")
        ex.shutdown(wait=False, cancel_futures=True)
        sys.exit(0)
    else:
        ex.shutdown(wait=True)

    print(f"\n  Phase 1 done: ok={p1_ok}  skip={p1_skip}  browser_queue={len(browser_queue)}")

    if browser_queue and not SKIP_BROWSER:
        print(f"\n{'─'*80}")
        print(f"  PHASE 2: Browser Fallback ({PHASE2_BROWSERS} browsers)")
        print(f"{'─'*80}\n")
        try:
            asyncio.run(browser_fallback(browser_queue))
        except KeyboardInterrupt:
            print("\n  ⚡ Interrupted")
            sys.exit(0)
    elif SKIP_BROWSER and browser_queue:
        for item in browser_queue:
            mark_article_failed(item["id"], "browser_skipped")

    total_final, enriched_final = get_article_counts()
    print(f"\n{'='*80}")
    print(f"  ENRICHMENT COMPLETE")
    print(f"  Total: {total_final} | Enriched: {enriched_final}")
    print(f"{'='*80}")
    return enriched_final

# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    random.seed(42)

    print("🔌 Connecting to PostgreSQL...")
    init_db()

    print("\n🧹 Cleaning garbage rows...")
    clean_garbage_rows()

    print("\n🔄 Resetting stale enrichments from previous runs...")
    reset_stale_enrichments()

    collect_all_articles()

    prev_enriched = -1
    iteration = 0
    while True:
        iteration += 1
        total, enriched = get_article_counts()
        if enriched == prev_enriched:
            print(f"\n⏹️ No progress since last run. Stopping enrichment.")
            break
        prev_enriched = enriched
        remaining = total - enriched
        if remaining <= 0:
            print(f"\n✅ All {total} articles enriched.")
            break
        if iteration > 5:
            print(f"\n⏹️ Max enrichment iterations reached.")
            break
        print(f"\n🔄 Enrichment pass {iteration}: {remaining} articles remaining...")
        run_enrichment()

    print("\n📦 Exporting to CSV...")
    export_db_to_csv("ai_news_10src_v5.csv")

    total, enriched = get_article_counts()
    print(f"\n{'='*70}")
    print(f"  FINAL STATS")
    print(f"  Total articles collected : {total}")
    print(f"  Enriched with content    : {enriched}")
    print(f"  Remaining to enrich      : {total - enriched}")
    print(f"  CSV File                 : ai_news_10src_v5.csv (or Desktop fallback)")
    print(f"{'='*70}")
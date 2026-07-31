# =============================================================================
#  NEWS SCRAPER- TOPIC: AI / Artificial Intelligence
#  Saves to JSON (progress) + CSV (final export)
#  10 Sources, targets ~1,600 articles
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

# ─── CONFIG ─────────────────────────────────────────────────────────────────
AFTER_DATE = "2023-01-01"
BEFORE_DATE = "2026-07-30"

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

ENRICH_WORKERS = 50
REQUEST_TIMEOUT = 15
ENRICH_SAVE_INTERVAL = 50

SKIP_BROWSER = False
PHASE2_BROWSERS = 3
TABS_PER_BROWSER = 4

# File paths
JSON_FILE = "ai_news_data.json"
CSV_FILE = "ai_news_final.csv"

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
SOURCES_CONFIG = {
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
    "Ars Technica": {
        "strategy": "rss_wp",
        "feed_url": "https://arstechnica.com/tag/artificial-intelligence/feed/",
        "pages": 5,
        "target": 80,
        "skip_ai_filter": True,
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
        "skip_ai_filter": True,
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
        "skip_ai_filter": True,
    },
    "Engadget": {
        "strategy": "rss_wp",
        "feed_url": "https://www.engadget.com/rss.xml",
        "pages": 30,
        "target": 150,
        "skip_ai_filter": False,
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
        "skip_ai_filter": False,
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
        "skip_ai_filter": True,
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
        "skip_ai_filter": True,
        "backup_strategy": "html_listing",
        "listing_url": "https://www.marktechpost.com/",
        "listing_pages": 15,
        "url_patterns": ["/20"],
    },
}

# ─── JSON PERSISTENCE ────────────────────────────────────────────────────────
def load_json_data() -> List[Dict]:
    if os.path.exists(JSON_FILE):
        try:
            with open(JSON_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"  ⚠️ Could not load {JSON_FILE}: {e}")
    return []

def save_json_data(data: List[Dict]):
    with open(JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  💾 Saved {len(data)} articles to {JSON_FILE}")

def dedupe_by_url(articles: List[Dict]) -> List[Dict]:
    seen = set()
    result = []
    for art in articles:
        url = art.get("url", "")
        if url and url not in seen:
            seen.add(url)
            result.append(art)
    return result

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
def fetch_wp_api(source_name: str, config: Dict, existing_urls: Set[str]) -> List[Dict]:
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
                if link in existing_urls:
                    continue

                if not is_ai_related(title + " " + excerpt + " " + content):
                    continue

                dt = parse_dt(date_raw)
                if not dt_in_range(dt):
                    continue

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
                existing_urls.add(link)

            if len(data) < per_page:
                print(f"    Undersized page — end of results.")
                break
            time.sleep(random.uniform(0.3, 1.0))

        except Exception as e:
            print(f"    Page {page} failed: {e}")
            break

    print(f"  ✅ [{source_name}] {len(articles)} AI-related from API")
    return articles

def fetch_rss_wp(source_name: str, config: Dict, existing_urls: Set[str]) -> List[Dict]:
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
                if link in existing_urls:
                    continue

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
                existing_urls.add(link)

            time.sleep(random.uniform(0.8, 1.8))

        except Exception as e:
            print(f"    Error: {e}")
            break

    print(f"  ✅ [{source_name}] {len(articles)} from RSS (skipped_ai={skipped_ai}, skipped_date={skipped_date})")
    return articles

def fetch_html_listing(source_name: str, config: Dict, existing_urls: Set[str]) -> List[Dict]:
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

                    if href in seen or href in existing_urls:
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
                    existing_urls.add(href)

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
    all_articles = load_json_data()
    existing_urls = {art["url"] for art in all_articles if art.get("url")}

    print(f"📊 Loaded {len(all_articles)} articles from {JSON_FILE}")
    print(f"🚀 Collecting from {len(SOURCES_CONFIG)} sources...")
    print("=" * 70)

    for name, cfg in SOURCES_CONFIG.items():
        arts = []

        if cfg["strategy"] == "wp_api":
            arts = fetch_wp_api(name, cfg, existing_urls)
        elif cfg["strategy"] == "rss_wp":
            arts = fetch_rss_wp(name, cfg, existing_urls)

        if cfg.get("backup_strategy") == "html_listing" and len(arts) < cfg.get("target", 160) * 0.5:
            print(f"  ↪️ RSS under-delivered ({len(arts)}), trying HTML listing...")
            backup_arts = fetch_html_listing(name, cfg, existing_urls)
            arts.extend(backup_arts)

        if arts:
            all_articles.extend(arts)
            all_articles = dedupe_by_url(all_articles)
            save_json_data(all_articles)
            print(f"     💾 Total in JSON: {len(all_articles)}")

    print(f"\n{'='*70}")
    print(f"📊 COLLECTION DONE")
    print(f"  Total articles: {len(all_articles)}")
    print(f"{'='*70}")
    return all_articles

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
    soup = BeautifulSoup(html, "lxml")
    ld = extract_from_jsonld(soup)
    date = ld["date"]
    description = ld["description"] or ld["body"]
    if not date:
        date = extract_from_meta(soup)
    if not date:
        date = extract_from_time_tags(soup)
    if not description:
        description = extract_description_fallback(soup)
    content = extract_content_from_soup(soup)
    return {"date": date, "description": description, "content": content}

# ─── ENRICHMENT WORKERS ───────────────────────────────────────────────────────
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

def enrich_worker(item: Dict):
    article_id = item.get("id", 0)
    url = item["url"]
    title = item["title"]
    domain = get_domain(url)

    try:
        r = SESSION.get(url, timeout=REQUEST_TIMEOUT, allow_redirects=True)
        if r.status_code == 200:
            try:
                html = r.content.decode('utf-8', errors='replace')
            except:
                html = r.text
            extracted = parse_html(html, domain)
            if extracted:
                return {
                    "status": "ok",
                    "id": article_id,
                    "extracted": extracted
                }
            return {"status": "needs_browser", "id": article_id, "url": url, "title": title}
        if r.status_code in (403, 429, 503):
            return {"status": "needs_browser", "id": article_id, "url": url, "title": title}
    except requests.exceptions.Timeout:
        return {"status": "needs_browser", "id": article_id, "url": url, "title": title}
    except Exception as e:
        return {"status": "error", "id": article_id, "error": str(e)}
    return {"status": "needs_browser", "id": article_id, "url": url, "title": title}

# ─── BROWSER FALLBACK ───────────────────────────────────────────────────────
async def browser_fallback(items: List[Dict], all_articles: List[Dict]):
    if not items:
        return
    try:
        import nodriver as uc
    except ImportError:
        print("  [browser] nodriver not installed — skipping")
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
                    async with lock: results["blocked"] += 1
                    return
                await asyncio.sleep(4)
                html = await tab2.get_content()
                await tab2.close()
                if is_blocked(html):
                    print("⚠️ BLOCKED")
                    async with lock: results["blocked"] += 1
                    return

            extracted = parse_html(html, domain)
            if extracted:
                # Update in all_articles
                for art in all_articles:
                    if art.get("url") == url:
                        if extracted.get("date"):
                            art["publish_time"] = to_et_str(extracted["date"]) if isinstance(extracted["date"], datetime) else extracted["date"]
                        if extracted.get("description"):
                            art["description"] = extracted["description"]
                        if extracted.get("content") and len(extracted["content"].strip()) >= 200:
                            art["content"] = extracted["content"]
                            art["enriched"] = True
                        break
                print("✓ ok")
                async with lock: results["ok"] += 1
            else:
                print("✗ no content")
                async with lock: results["no_date"] += 1
        except Exception as e:
            print(f"✗ {str(e)[:50]}")
            async with lock: results["error"] += 1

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
    print(f"\n  [browser] ok={results['ok']}  no_date={results['no_date']}  blocked={results['blocked']}  error={results['error']}")

# ─── ENRICHMENT ORCHESTRATOR ────────────────────────────────────────────────
def run_enrichment(all_articles: List[Dict]):
    print("=" * 70)
    print("  STARTING ENRICHMENT")
    print("=" * 70)

    # Find unenriched articles
    unenriched = [art for art in all_articles if not art.get("enriched") or not art.get("content") or len(art.get("content", "")) < 200]

    print(f"  Total articles: {len(all_articles)}")
    print(f"  Need enrichment: {len(unenriched)}\n")

    if not unenriched:
        print("  Nothing to enrich.")
        return all_articles

    p1_ok = 0
    browser_queue = []
    processed = 0

    ex = ThreadPoolExecutor(max_workers=ENRICH_WORKERS)
    try:
        futures = {ex.submit(enrich_worker, item): item for item in unenriched}
        for future in as_completed(futures):
            processed += 1
            try:
                result = future.result()
                status = result["status"]
                url = result.get("url", "")

                if status == "ok":
                    ext = result["extracted"]
                    for art in all_articles:
                        if art.get("url") == url:
                            if ext.get("date"):
                                art["publish_time"] = to_et_str(ext["date"]) if isinstance(ext["date"], datetime) else ext["date"]
                            if ext.get("description"):
                                art["description"] = ext["description"]
                            if ext.get("content") and len(ext["content"].strip()) >= 200:
                                art["content"] = ext["content"]
                                art["enriched"] = True
                            break
                    p1_ok += 1
                    if processed % 20 == 0:
                        print(f"  [{processed}/{len(unenriched)}] ✓ enriched", flush=True)

                elif status == "needs_browser":
                    browser_queue.append({
                        "id": result.get("id"),
                        "url": url,
                        "title": result.get("title", ""),
                    })

                elif status == "error":
                    pass  # Skip failed

            except Exception as e:
                print(f"  [{processed}] thread error: {e}", flush=True)

            if processed % ENRICH_SAVE_INTERVAL == 0:
                save_json_data(all_articles)
                print(f"  💾 Checkpoint {processed}/{len(unenriched)}", flush=True)

    except KeyboardInterrupt:
        print("\n  ⚡ Interrupted")
        ex.shutdown(wait=False, cancel_futures=True)
        save_json_data(all_articles)
        sys.exit(0)
    else:
        ex.shutdown(wait=True)

    print(f"\n  Phase 1 done: ok={p1_ok}  browser_queue={len(browser_queue)}")
    save_json_data(all_articles)

    if browser_queue and not SKIP_BROWSER:
        print(f"\n  PHASE 2: Browser Fallback ({PHASE2_BROWSERS} browsers)\n")
        try:
            asyncio.run(browser_fallback(browser_queue, all_articles))
            save_json_data(all_articles)
        except KeyboardInterrupt:
            print("\n  ⚡ Interrupted")
            save_json_data(all_articles)
            sys.exit(0)

    enriched_count = sum(1 for a in all_articles if a.get("enriched") and a.get("content") and len(a["content"]) > 200)
    print(f"\n{'='*70}")
    print(f"  ENRICHMENT DONE")
    print(f"  Total: {len(all_articles)} | Enriched: {enriched_count}")
    print(f"{'='*70}")
    return all_articles

# ─── CSV EXPORT ─────────────────────────────────────────────────────────────
def export_to_csv(articles: List[Dict], csv_path: str):
    if not articles:
        print("⚠️ No articles to export.")
        return

    fieldnames = ["source", "title", "publish_time", "description", "content", "url", "google_url"]

    def write_to(path):
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fieldnames)
            for art in articles:
                writer.writerow([
                    art.get("source", ""),
                    art.get("title", ""),
                    art.get("publish_time", ""),
                    art.get("description", ""),
                    art.get("content", ""),
                    art.get("url", ""),
                    art.get("google_url", ""),
                ])
        return path

    try:
        final_path = write_to(csv_path)
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        alt_name = f"ai_news_{ts}.csv"
        alt_path = os.path.join(os.path.expanduser("~"), "Desktop", alt_name)
        print(f"  ⚠️ Permission denied. Saving to Desktop.")
        final_path = write_to(alt_path)

    with_pub = sum(1 for a in articles if a.get("publish_time"))
    with_desc = sum(1 for a in articles if a.get("description"))
    with_content = sum(1 for a in articles if a.get("content") and len(a["content"]) > 200)

    print(f"\n{'='*60}")
    print(f"  EXPORT SUMMARY")
    print(f"  Total articles    : {len(articles)}")
    print(f"  With publish_time : {with_pub}")
    print(f"  With description  : {with_desc}")
    print(f"  With good content : {with_content}")
    print(f"  CSV File          : {final_path}")
    print(f"{'='*60}")

# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    random.seed(42)

    # Phase 1: Collect
    print("🔌 Starting collection (no database)...")
    all_articles = collect_all_articles()

    # Phase 2: Enrichment loop
    prev_enriched = -1
    iteration = 0
    while True:
        iteration += 1
        enriched_count = sum(1 for a in all_articles if a.get("enriched") and a.get("content") and len(a["content"]) > 200)
        if enriched_count == prev_enriched:
            print(f"\n⏹️ No progress since last run. Stopping enrichment.")
            break
        prev_enriched = enriched_count
        remaining = len(all_articles) - enriched_count
        if remaining <= 0:
            print(f"\n✅ All {len(all_articles)} articles enriched.")
            break
        if iteration > 5:
            print(f"\n⏹️ Max enrichment iterations reached.")
            break
        print(f"\n🔄 Enrichment pass {iteration}: {remaining} articles remaining...")
        all_articles = run_enrichment(all_articles)
        save_json_data(all_articles)

    # Phase 3: Export
    print("\n📦 Exporting to CSV...")
    export_to_csv(all_articles, CSV_FILE)

    enriched_count = sum(1 for a in all_articles if a.get("enriched") and a.get("content") and len(a["content"]) > 200)
    print(f"\n{'='*70}")
    print(f"  FINAL STATS")
    print(f"  Total articles collected : {len(all_articles)}")
    print(f"  Enriched with content    : {enriched_count}")
    print(f"  Remaining to enrich      : {len(all_articles) - enriched_count}")
    print(f"  JSON File                : {JSON_FILE}")
    print(f"  CSV File                 : {CSV_FILE}")
    print(f"{'='*70}")
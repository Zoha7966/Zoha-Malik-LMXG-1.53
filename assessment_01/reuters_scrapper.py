import logging
from datetime import datetime
import zoneinfo
import feedparser
from bs4 import BeautifulSoup

NEW_YORK_TZ = zoneinfo.ZoneInfo("America/New_York")

# Google News RSS specifically fetching top Reuters articles
REUTERS_GOOGLE_RSS = "https://news.google.com/rss/search?q=site:reuters.com+when:1d&hl=en-US&gl=US&ceid=US:en"

def parse_to_ny_time(entry_published):
    if not entry_published:
        return datetime.now(NEW_YORK_TZ).isoformat()
    try:
        dt = datetime(*entry_published[:6])
        dt = dt.replace(tzinfo=zoneinfo.ZoneInfo("UTC"))
        return dt.astimezone(NEW_YORK_TZ).isoformat()
    except Exception:
        return datetime.now(NEW_YORK_TZ).isoformat()

def clean_title(title):
    """Removes trailing '- Reuters' branding from Google News titles."""
    if " - Reuters" in title:
        return title.split(" - Reuters")[0].strip()
    return title.strip()

def scrape_reuters():
    print("\n[+] Fetching Reuters news (via Reuters Feed)...")
    logging.info("Starting Reuters scraper...")
    data = []

    try:
        parsed_feed = feedparser.parse(REUTERS_GOOGLE_RSS)
        entries = parsed_feed.entries[:10]

        for i, entry in enumerate(entries, 1):
            url = entry.get('link', '')
            raw_title = entry.get('title', '')
            title = clean_title(raw_title)
            pub_date = parse_to_ny_time(entry.get('published_parsed'))
            
            # Clean HTML tags out of summary snippet
            summary_raw = entry.get('summary', '')
            summary_clean = BeautifulSoup(summary_raw, 'html.parser').get_text(strip=True)
            
            first_p = summary_clean if len(summary_clean) > 20 else title

            print(f"   ({i}/10) Scraped: {title[:55]}...")
            data.append({
                "news_url": url,
                "publish_date_new_york_time": pub_date,
                "title": title,
                "first_paragraph": first_p
            })

    except Exception as e:
        logging.error(f"Reuters scraping error: {e}")
        print(f"   [!] Error fetching Reuters: {e}")

    return data
import csv

if __name__ == "__main__":
    articles = scrape_reuters()

    with open("reuters_news.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=articles[0].keys())
        writer.writeheader()
        writer.writerows(articles)

    print("\nReuters CSV created successfully")
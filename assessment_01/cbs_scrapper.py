import logging
import time
from datetime import datetime
import zoneinfo

import feedparser
import pandas as pd
import requests
from bs4 import BeautifulSoup


# ==========================================================
# CONFIGURATION
# ==========================================================

CBS_RSS = "https://www.cbsnews.com/latest/rss/main"

NEW_YORK_TZ = zoneinfo.ZoneInfo("America/New_York")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/138 Safari/537.36"
    )
}


logging.basicConfig(
    filename="scraper.log",
    level=logging.ERROR,
    format="%(asctime)s %(levelname)s %(message)s"
)


# ==========================================================
# DATE CONVERSION
# ==========================================================

def parse_to_ny_time(published):

    if not published:
        return datetime.now(NEW_YORK_TZ).isoformat()

    try:
        dt = datetime(*published[:6])
        dt = dt.replace(
            tzinfo=zoneinfo.ZoneInfo("UTC")
        )

        return dt.astimezone(
            NEW_YORK_TZ
        ).isoformat()

    except Exception:
        return datetime.now(NEW_YORK_TZ).isoformat()



# ==========================================================
# PARAGRAPH FILTER
# ==========================================================

def extract_first_paragraph(url):

    try:

        response = requests.get(
            url,
            headers=HEADERS,
            timeout=15
        )

        response.raise_for_status()

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )


        paragraphs = soup.find_all("p")


        for p in paragraphs:

            text = p.get_text(
                " ",
                strip=True
            )

            if len(text) > 60:
                return text


    except Exception as e:

        logging.error(
            f"{url} : {e}"
        )


    return ""



# ==========================================================
# CBS SCRAPER
# ==========================================================

def scrape_cbs():

    print("\nFetching CBS News...\n")

    articles = []


    try:

        feed = feedparser.parse(
            CBS_RSS
        )


        print(
            "Feed entries:",
            len(feed.entries)
        )


        # Take extra because some are skipped
        entries = feed.entries[:20]


        print(
            "Checking:",
            len(entries)
        )


        for entry in entries:


            title = entry.get(
                "title",
                ""
            ).strip()


            url = entry.get(
                "link",
                ""
            )


            # skip unwanted pages

            if (
                "/video/" in url
                or "/live-updates/" in url
            ):
                continue


            print(
                f"{len(articles)+1} Saved: {title}"
            )


            publish_time = parse_to_ny_time(
                entry.get(
                    "published_parsed"
                )
            )


            paragraph = extract_first_paragraph(
                url
            )


            if not paragraph:

                paragraph = BeautifulSoup(
                    entry.get(
                        "summary",
                        ""
                    ),
                    "html.parser"
                ).get_text(
                    " ",
                    strip=True
                )


            articles.append(
                {
                    "news_url": url,

                    "publish_date_new_york_time":
                        publish_time,

                    "title": title,

                    "first_paragraph":
                        paragraph
                }
            )


            time.sleep(1)


            # stop after 10 good articles

            if len(articles) == 10:
                break



    except Exception as e:

        logging.error(e)

        print(
            "Error:",
            e
        )


    return articles



# ==========================================================
# SAVE CSV
# ==========================================================

if __name__ == "__main__":


    data = scrape_cbs()


    df = pd.DataFrame(
        data
    )


    if not df.empty:

        df.to_csv(
            "cbs_news.csv",
            index=False,
            encoding="utf-8-sig"
        )


    print("\nFinished.")
    print(
        "Total articles:",
        len(df)
    )


    print(df)
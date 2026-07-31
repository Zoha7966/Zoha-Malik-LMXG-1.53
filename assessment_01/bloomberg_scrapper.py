# =====================================================
# BLOOMBERG NEWS SCRAPER
# =====================================================

import requests
import feedparser
import pandas as pd
import logging
from bs4 import BeautifulSoup
from datetime import datetime
import zoneinfo


# =====================================================
# CONFIGURATION
# =====================================================

NEW_YORK_TZ = zoneinfo.ZoneInfo(
    "America/New_York"
)


BLOOMBERG_RSS = (
    "https://feeds.bloomberg.com/"
    "markets/news.rss"
)


HEADERS = {

    "User-Agent":
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"

}


MAX_ARTICLES = 10



# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(

    filename="bloomberg_scraper.log",

    level=logging.INFO,

    format="%(asctime)s - %(levelname)s - %(message)s"

)



# =====================================================
# DATE CONVERSION
# =====================================================

def convert_to_new_york_time(date):


    try:

        dt = datetime(

            *date[:6],

            tzinfo=zoneinfo.ZoneInfo(
                "UTC"
            )

        )


        return dt.astimezone(
            NEW_YORK_TZ
        ).isoformat()



    except Exception:


        return datetime.now(
            NEW_YORK_TZ
        ).isoformat()




# =====================================================
# GET FIRST PARAGRAPH
# =====================================================

def get_first_paragraph(url, fallback):


    try:


        response = requests.get(

            url,

            headers=HEADERS,

            timeout=10

        )


        if response.status_code == 200:


            soup = BeautifulSoup(

                response.text,

                "html.parser"

            )


            paragraphs = soup.find_all(
                "p"
            )


            for p in paragraphs:


                text = p.get_text(

                    " ",

                    strip=True

                )



                if len(text) > 50:


                    bad_words = [

                        "subscribe",

                        "sign in",

                        "copyright",

                        "all rights reserved"

                    ]



                    if not any(

                        word in text.lower()

                        for word in bad_words

                    ):


                        return text



    except Exception as e:


        logging.error(

            f"Bloomberg paragraph error {url}: {e}"

        )



    # fallback to RSS summary

    return fallback





# =====================================================
# SCRAPE BLOOMBERG
# =====================================================

def scrape_bloomberg():


    articles = []


    print(
        "\nFetching Bloomberg News..."
    )


    try:


        feed = feedparser.parse(

            BLOOMBERG_RSS

        )



        for entry in feed.entries[:MAX_ARTICLES]:


            url = entry.get(

                "link",

                ""

            )



            title = entry.get(

                "title",

                ""

            ).strip()



            published = convert_to_new_york_time(

                entry.get(

                    "published_parsed"

                )

            )



            summary = BeautifulSoup(

                entry.get(

                    "summary",

                    ""

                ),

                "html.parser"

            ).get_text(

                " ",

                strip=True

            )



            first_paragraph = get_first_paragraph(

                url,

                summary

            )



            print(

                "Scraped:",

                title[:60]

            )



            articles.append({

                "news_url":

                url,


                "publish_date_new_york_time":

                published,


                "title":

                title,


                "first_paragraph":

                first_paragraph

            })



    except Exception as e:


        logging.error(

            f"Bloomberg scraper failed: {e}"

        )



    return articles





# =====================================================
# SAVE CSV
# =====================================================

def save_csv(data):


    df = pd.DataFrame(
        data
    )


    df.drop_duplicates(

        subset=["news_url"],

        inplace=True

    )



    df.to_csv(

        "bloomberg_news.csv",

        index=False,

        encoding="utf-8"

    )



    print(

        "\nSaved:",

        len(df),

        "articles"

    )





# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":


    data = scrape_bloomberg()


    save_csv(
        data
    )


    print(
        "\nBloomberg scraping completed."
    )
# =====================================================
# COMBINE NEWS CSV FILES
# =====================================================

import pandas as pd
import logging


# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(
    filename="combine.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# =====================================================
# CSV FILES
# =====================================================

files = [

    "reuters_news.csv",

    "cbs_news.csv",

    "bloomberg_news.csv"

]


# =====================================================
# COMBINE DATA
# =====================================================

all_news = []


for file in files:

    try:

        df = pd.read_csv(file)

        all_news.append(df)

        print(
            file,
            "loaded:",
            len(df),
            "articles"
        )


    except Exception as e:

        logging.error(
            f"Error reading {file}: {e}"
        )



# =====================================================
# CREATE FINAL DATASET
# =====================================================

final_df = pd.concat(
    all_news,
    ignore_index=True
)



# Remove duplicate URLs

final_df.drop_duplicates(

    subset=["news_url"],

    inplace=True

)



# Save final CSV

final_df.to_csv(

    "final_news_dataset.csv",

    index=False,

    encoding="utf-8"

)



print("\nFinal dataset created")

print(
    "Total articles:",
    len(final_df)
)
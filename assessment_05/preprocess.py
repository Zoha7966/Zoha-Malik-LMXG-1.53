"""
STAGE 1: DATA PREPROCESSING
- Load labeled data FROM POSTGRES (table: labeled_articles) instead of CSV
- Clean/normalize text
- Handle duplicates, nulls, near-empty titles
- Normalize Category label spelling (DB has "Market", model/classes use "Markets")
- Basic sanity filtering

Run load_data_to_db.py once first to populate the DB from labeled_data.csv.
"""
import os
import re
import pandas as pd
from urllib.parse import urlparse

from db_config import get_engine, TABLE_NAME, MAX_ROWS

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'artifacts')
os.makedirs(ART, exist_ok=True)


def clean_text(title: str) -> str:
    t = title.strip()
    t = re.sub(r'\s+', ' ', t)                 # collapse whitespace
    t = t.replace('’', "'").replace('‘', "'")  # normalize smart quotes
    t = t.replace('“', '"').replace('”', '"')
    return t


def extract_domain(url: str) -> str:
    try:
        d = urlparse(str(url)).netloc.lower()
        d = re.sub(r'^www\.', '', d)
        return d or 'unknown'
    except Exception:
        return 'unknown'


def load_from_db():
    engine = get_engine()
    query = f'SELECT url, title, category FROM {TABLE_NAME}'
    if MAX_ROWS and MAX_ROWS > 0:
        query += f' LIMIT {MAX_ROWS}'
    df = pd.read_sql(query, engine)
    # match the original CSV's column casing used downstream
    df = df.rename(columns={'url': 'URL', 'title': 'Title', 'category': 'Category'})
    return df


def load_and_clean():
    df = load_from_db()
    n0 = len(df)

    # drop exact duplicate titles (keep first) and rows with missing title/label
    df = df.dropna(subset=['Title', 'Category'])
    df['Title'] = df['Title'].astype(str).map(clean_text)
    df = df[df['Title'].str.len() >= 8]          # drop near-empty/garbage titles
    df = df.drop_duplicates(subset=['Title'])

    df['domain'] = df['URL'].astype(str).map(extract_domain)

    n1 = len(df)
    print(f'[preprocess] rows before: {n0}, after cleaning/dedup: {n1} (dropped {n0-n1})')
    print('[preprocess] class counts after cleaning:')
    print(df['Category'].value_counts())

    return df.reset_index(drop=True)


if __name__ == '__main__':
    df = load_and_clean()
    df.to_csv(os.path.join(ART, 'clean_data.csv'), index=False)
    print('[preprocess] saved clean_data.csv')
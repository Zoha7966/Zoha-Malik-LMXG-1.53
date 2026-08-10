"""
Shared Postgres connection helper.
Reads credentials from a .env file (same folder, or path via ENV_PATH env var)
so DB_HOST / DB_PORT / DB_NAME / DB_USER / DB_PASSWORD / MAX_ROWS never get
hard-coded into the pipeline scripts.
"""
import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine

ENV_PATH = os.environ.get('ENV_PATH', str(Path(__file__).with_name('.env')))
load_dotenv(ENV_PATH)

DB_HOST = os.environ.get('DB_HOST', 'localhost')
DB_PORT = os.environ.get('DB_PORT', '5432')
DB_NAME = os.environ.get('DB_NAME', 'news_scraper')
DB_USER = os.environ.get('DB_USER', 'ai_user')
DB_PASSWORD = os.environ.get('DB_PASSWORD', '')

# 0 (or unset) => no row limit
MAX_ROWS = int(os.environ.get('MAX_ROWS', '0') or 0)

TABLE_NAME = 'labeled_articles'


def get_engine():
    url = f'postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}'
    return create_engine(url)

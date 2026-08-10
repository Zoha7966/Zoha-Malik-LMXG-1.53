"""
One-time migration: load labeled_data.csv into Postgres (labeled_articles table).
Run this once (or whenever the CSV is refreshed) before running preprocess.py,
which now reads from the DB instead of the CSV.
"""
import os
import pandas as pd
from sqlalchemy import text

from db_config import get_engine, TABLE_NAME

# Looks for labeled_data.csv next to this script by default. Override with
# an environment variable if the CSV lives elsewhere:
#   set CSV_PATH=C:\path\to\labeled_data.csv   (Windows)
#   export CSV_PATH=/path/to/labeled_data.csv  (Mac/Linux)
CSV_PATH = os.environ.get(
    'CSV_PATH',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'labeled_data.csv')
)


def main():
    engine = get_engine()

    schema_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'schema.sql')
    with open(schema_path) as f:
        ddl = f.read()
    with engine.begin() as conn:
        for stmt in ddl.split(';'):
            # strip comment-only lines so a trailing "-- note" chunk
            # doesn't get sent to postgres as an empty statement
            lines = [l for l in stmt.splitlines() if not l.strip().startswith('--')]
            stmt = '\n'.join(lines).strip()
            if stmt:
                conn.execute(text(stmt))
    print(f'[load_data_to_db] ensured table "{TABLE_NAME}" exists')

    df = pd.read_csv(CSV_PATH)
    df = df.rename(columns={
        'URL': 'url', 'Title': 'title', 'Category': 'category',
    })
    df = df[['url', 'title', 'category']]

    with engine.begin() as conn:
        conn.execute(text(f'TRUNCATE TABLE {TABLE_NAME} RESTART IDENTITY'))
        df.to_sql(TABLE_NAME, conn, if_exists='append', index=False)

    print(f'[load_data_to_db] loaded {len(df)} rows -> {TABLE_NAME}')


if __name__ == '__main__':
    main()
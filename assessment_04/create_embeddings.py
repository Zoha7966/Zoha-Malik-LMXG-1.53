#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
News Embeddings Generator v2
----------------------------
- Source table se (source, title, description, content, publish_time, url) fetch
- Combined text ki embedding generate
- publish_time aur url bhi new table mein store
"""

import os
import sys
import psycopg2
from psycopg2.extras import execute_values

# ==================== CONFIGURATION ====================
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432"),
    "dbname": os.getenv("DB_NAME", "news_scraper"),
    "user": os.getenv("DB_USER", "ai_user"),
    "password": os.getenv("DB_PASSWORD", "ai123"),
}

SOURCE_TABLE = os.getenv("SOURCE_TABLE", "articles_10src_v5")
TARGET_TABLE = os.getenv("TARGET_TABLE", "news_embeddings")
MAX_ROWS = int(os.getenv("MAX_ROWS", "0"))

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "64"))
# =======================================================


def get_connection():
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        conn.autocommit = False
        print(f"[OK] Database '{DB_CONFIG['dbname']}' se connect ho gaya.")
        return conn
    except Exception as e:
        print(f"[ERROR] Database connect nahi ho saka: {e}")
        sys.exit(1)


def ensure_target_table(cursor):
    sql = f"""
    CREATE TABLE IF NOT EXISTS {TARGET_TABLE} (
        id SERIAL PRIMARY KEY,
        original_id INTEGER,
        source TEXT,
        title TEXT,
        description TEXT,
        content TEXT,
        publish_time TIMESTAMP,
        url TEXT,
        combined_text TEXT,
        embedding REAL[],
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """
    cursor.execute(sql)
    print(f"[OK] Table '{TARGET_TABLE}' ready hai.")


def fetch_source_data(cursor):
    limit_clause = f"LIMIT {MAX_ROWS}" if MAX_ROWS > 0 else ""
    if MAX_ROWS > 0:
        print(f"[INFO] Sirf pehle {MAX_ROWS} rows process hongi.")
    else:
        print("[INFO] Saari rows process hongi (MAX_ROWS=0).")

    sql = f"""
    SELECT 
        id,
        COALESCE(source, '') AS source,
        COALESCE(title, '') AS title,
        COALESCE(description, '') AS description,
        COALESCE(content, '') AS content,
        publish_time,
        url
    FROM {SOURCE_TABLE}
    ORDER BY id
    {limit_clause};
    """
    cursor.execute(sql)
    rows = cursor.fetchall()
    print(f"[OK] {len(rows)} rows fetch hui '{SOURCE_TABLE}' se.")
    return rows


def combine_text(source, title, description, content):
    parts = []
    if source.strip():
        parts.append(f"Source: {source.strip()}")
    if title.strip():
        parts.append(f"Title: {title.strip()}")
    if description.strip():
        parts.append(f"Description: {description.strip()}")
    if content.strip():
        parts.append(f"Content: {content.strip()}")
    return "\n".join(parts)


def main():
    print("=" * 60)
    print("News Embeddings Generator v2")
    print("=" * 60)

    print(f"[INFO] Model load ho raha hai: {MODEL_NAME} ...")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL_NAME)
        print("[OK] Model load ho gaya.")
    except Exception as e:
        print(f"[ERROR] Model load nahi ho saka: {e}")
        sys.exit(1)

    conn = get_connection()
    cursor = conn.cursor()

    try:
        ensure_target_table(cursor)
        conn.commit()

        rows = fetch_source_data(cursor)
        if not rows:
            print("[WARN] Koi data nahi mila. Exiting.")
            return

        total = len(rows)
        print(f"[INFO] Embeddings generate hona shuru... (Batch: {BATCH_SIZE})")

        for i in range(0, total, BATCH_SIZE):
            batch = rows[i : i + BATCH_SIZE]
            
            combined_texts = []
            meta_data = []
            for row in batch:
                original_id, source, title, description, content, publish_time, url = row
                combined = combine_text(source, title, description, content)
                combined_texts.append(combined)
                meta_data.append((original_id, source, title, description, content, publish_time, url, combined))

            embeddings = model.encode(
                combined_texts,
                show_progress_bar=False,
                convert_to_numpy=True
            )

            insert_values = []
            for meta, emb in zip(meta_data, embeddings):
                original_id, source, title, description, content, publish_time, url, combined = meta
                embedding_list = emb.tolist()
                insert_values.append(
                    (original_id, source, title, description, content, publish_time, url, combined, embedding_list)
                )

            insert_sql = f"""
            INSERT INTO {TARGET_TABLE}
            (original_id, source, title, description, content, publish_time, url, combined_text, embedding)
            VALUES %s;
            """
            execute_values(cursor, insert_sql, insert_values)
            conn.commit()

            print(f"[PROGRESS] {min(i + BATCH_SIZE, total)} / {total} rows done.")

        print("=" * 60)
        print("[DONE] Sab kuch successfully complete ho gaya!")
        print(f"[SUMMARY] {total} rows -> '{TARGET_TABLE}' me store hui.")
        print("=" * 60)

    except Exception as e:
        conn.rollback()
        print(f"[ERROR] Process fail ho gaya: {e}")
        raise
    finally:
        cursor.close()
        conn.close()
        print("[OK] Database connection band ho gaya.")


if __name__ == "__main__":
    main()
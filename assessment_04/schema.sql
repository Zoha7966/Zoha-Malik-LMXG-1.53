-- ============================================================
-- News Scraper Database Schema 
-- Database: news_scraper
-- Source Table: articles_10src_v5
-- ============================================================

-- Step 1: Drop old table if exists
DROP TABLE IF EXISTS news_embeddings;

-- Step 2: Create embeddings table with JSONB (no array brackets needed)
CREATE TABLE news_embeddings (
    id SERIAL PRIMARY KEY,
    original_id INTEGER NOT NULL,
    source TEXT,
    title TEXT,
    description TEXT,
    content TEXT,
    publish_time TIMESTAMP,
    url TEXT,
    combined_text TEXT NOT NULL,
    embedding JSONB,           -- JSONB stores arrays perfectly, no REAL[] needed
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Step 3: Foreign key to your source table
ALTER TABLE news_embeddings
    ADD CONSTRAINT fk_original_article
    FOREIGN KEY (original_id)
    REFERENCES articles_10src_v5(id)
    ON DELETE CASCADE;

-- Step 4: Indexes
CREATE INDEX idx_news_embeddings_original_id ON news_embeddings(original_id);
CREATE INDEX idx_news_embeddings_source ON news_embeddings(source);
CREATE INDEX idx_news_embeddings_publish_time ON news_embeddings(publish_time);
CREATE INDEX idx_news_embeddings_created_at ON news_embeddings(created_at);
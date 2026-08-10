-- Table to store the labeled news dataset (mirrors labeled_data.csv columns:
-- URL, Title, Category only — no Description/text in this dataset).
CREATE TABLE IF NOT EXISTS labeled_articles (
    id          SERIAL PRIMARY KEY,
    url         TEXT,
    title       TEXT NOT NULL,
    category    TEXT NOT NULL,
    created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_labeled_articles_category ON labeled_articles (category);
-- No unique constraint on title: raw source data has ~420 duplicate titles by
-- design (same story re-syndicated across domains) — dedup happens in
-- preprocess.py, not at the DB layer.
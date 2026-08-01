News Embeddings Generator
A Python tool that fetches news articles from PostgreSQL, generates semantic embeddings using Sentence Transformers, and stores them back in the database.
Features
Fetch news data from PostgreSQL (source, title, description, content)
Combine columns into meaningful text for embedding generation
Generate 384-dimensional embeddings using all-MiniLM-L6-v2
Store embeddings in a dedicated table with full metadata
Batch processing for memory efficiency
Database Schema
See schema.sql for full database setup.
Tables
Table
Table	Purpose
ai_news	Original news articles imported from CSV
news_embeddings	Articles + AI-generated embeddings
Setup
1. Install Dependencies
bash
pip install -r requirements.txt
2. Configure Database
Create a .env file (see .env.example):
bash
cp .env.example .env
# Edit .env with your database credentials
3. Setup Database Schema
bash
psql -U ai_user -d news_scraper -f schema.sql
4. Import CSV Data (if needed)
bash
psql -U ai_user -d news_scraper -c "COPY ai_news(source, title, publish_time, description, content, url, google_url) FROM 'ai_news.csv' DELIMITER ',' CSV HEADER;"
5. Run Embeddings Generator
bash
python create_embeddings.py
Environment Variables
Table
Variable	Default	Description
DB_HOST	localhost	PostgreSQL host
DB_PORT	5432	PostgreSQL port
DB_NAME	news_scraper	Database name
DB_USER	ai_user	Database user
DB_PASSWORD	your password	Database password
SOURCE_TABLE	ai_news	Table to read from
TARGET_TABLE	news_embeddings	Table to write to
MAX_ROWS	0	0 = all rows, N = limit
EMBEDDING_MODEL	all-MiniLM-L6-v2	Sentence Transformer model
BATCH_SIZE	64	Rows per batch
Project Structure
plain
.
├── create_embeddings.py    # Main script
├── schema.sql              # Database schema
├── requirements.txt        # Python dependencies
├── .env.example            # Environment template
└── README.md               # This file
Model Info
Model: sentence-transformers/all-MiniLM-L6-v2
Dimensions: 384
Storage: PostgreSQL REAL[] array

Author
Zoha Malik
LMXG 1.53
AI/ML Pre Internship
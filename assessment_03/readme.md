AI News Pipeline — 10 Sources, 1,600+ Articles
A Python-based news scraper that collects AI-related articles from 10 tech sources, stores them in PostgreSQL, enriches them with full content, and exports to CSV.
📦 Requirements
Python 3.11+
PostgreSQL 14+
Windows / Linux / macOS
🚀 Setup
1. Clone / Download
Place all files in one folder.
2. Create Virtual Environment
bash
python -m venv .venv
3. Activate
Windows (PowerShell):
powershell
.venv\Scripts\Activate.ps1
Windows (CMD):
cmd
.venv\Scripts\activate.bat
Linux / macOS:
bash
source .venv/bin/activate
4. Install Dependencies
bash
pip install -r requirements.txt
5. Setup PostgreSQL
Create database and user:
sql
CREATE DATABASE news_scraper;
CREATE USER ai_user WITH PASSWORD 'your password';
GRANT ALL PRIVILEGES ON DATABASE news_scraper TO ai_user;
Update DB_CONFIG in the script if your credentials differ.
▶️ Run
bash
python scraper.py
The script will:
Collect articles from 10 sources
Enrich them with full content (HTTP + Browser fallback)
Export to ai_news.csv
📊 Output
ai_news_10sources.csv	Final exported data
PostgreSQL table articles_10src_v5	Structured database storage
🔧 Configuration
Edit these variables at the top of scraper.py:
Python
AFTER_DATE = "2023-01-01"   # Start date
BEFORE_DATE = "2026-07-30"  # End date

DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "news_scraper",
    "user": "ai_user",
    "password": "your password"
}
📡 Sources (10)
Table
#	Source	Strategy
1	9to5Google	WordPress API
2	9to5Mac	WordPress API
3	Electrek	WordPress API
4	Ars Technica	RSS (AI-tagged)
5	The Verge	RSS (AI-tagged)
6	Wired	RSS (AI-tagged)
7	Engadget	RSS + AI Filter
8	Mashable	RSS + AI Filter
9	The Register	RSS (AI-tagged)
10	MarkTechPost	RSS (AI-focused)
🛡️ Data Safety
Deduplication: ON CONFLICT (url) DO NOTHING — no duplicate articles
Resume: Re-runs safely add only new articles
Garbage Detection: Binary files and corrupted content are auto-detected
⚠️ Notes
First run takes 30–35 minutes (enrichment is slow)
Browser fallback requires Chrome/Chromium (auto-downloaded by nodriver)
Timeouts are normal — the script handles them gracefully

Author
Zoha Malik
LMXG 1.53
Pre AI/ML internship
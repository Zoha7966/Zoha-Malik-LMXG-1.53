AI News Scraper — (JSON + CSV)
A lightweight Python scraper that collects AI-related articles from 10 tech sources, stores progress in JSON, and exports the final dataset to CSV.
📦 Requirements
Python 3.11+
Windows / Linux / macOS
🚀 Setup
1. Place Files
Put ai_scraper.py and requirements.txt in the same folder.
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
▶️ Run
bash
python ai_scraper.py
The script will:
Collect articles from 10 sources
Save progress to ai_news_data.json (auto-resume if interrupted)
Enrich articles with full content (HTTP + Browser fallback)
Export final results to ai_news_final.csv
📊 Output Files
Table
File	Description
ai_news_data.json	Progress / raw data (auto-saved every 50 articles)
ai_news_final.csv	Final enriched dataset
🔧 Configuration
Edit these variables at the top of ai_scraper.py:
Python
AFTER_DATE = "2023-01-01"   # Start date (go back to 2022 for more articles)
BEFORE_DATE = "2026-07-30"  # End date

JSON_FILE = "ai_news_data.json"   # Progress file
CSV_FILE  = "ai_news_final.csv"    # Export file
📡 Sources (10)
Table
#	Source	Type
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
🛡️ Features
Auto-resume: JSON file saves progress — safe to stop and restart
Deduplication: No duplicate URLs in final dataset
Garbage Detection: Corrupted / binary content is auto-skipped
Browser Fallback: Cloudflare-protected sites handled via headless Chrome
⚠️ Notes
First run takes 30–35 minutes 
Browser fallback requires Chrome/Chromium (auto-downloaded by nodriver)
Timeouts are normal — handled gracefully
Delete ai_news_data.json if you want a completely fresh start
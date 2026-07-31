# News Web Scraping Project

## Overview

This project collects news articles from multiple news sources using RSS feeds and web scraping techniques. It extracts article information, cleans the collected data, and combines it into a single dataset for further analysis or machine learning applications.

## Features

- Scrapes news from multiple sources
  - Reuters
  - CBS News
  - Bloomberg
- Uses RSS feeds for efficient article collection
- Extracts:
  - News Title
  - News URL
  - Publication Date (New York Time)
  - First Paragraph / Description
- Cleans extracted content
- Removes duplicate articles
- Saves source-wise CSV files
- Combines all CSV files into one dataset

---

## Project Structure

```
WebScrapping/
│
├── reuters_scrapper.py
├── cbs_scrapper.py
├── bloomberg_scrapper.py
├── combine_csv.py
│
├── reuters_news.csv
├── cbs_news.csv
├── bloomberg_news.csv
├── combined_news.csv
│
├── scraper.log
├── combine.log
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Technologies Used

- Python 3.11
- Requests
- BeautifulSoup4
- Feedparser
- Pandas

---

## Installation

Clone the repository

```bash
git clone <repository-url>
```

Create virtual environment

```bash
python -m venv .venv
```

Activate environment

### Windows

```bash
.venv\Scripts\activate
```

### Linux / Mac

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

Run individual scrapers

```bash
python reuters_scrapper.py
```

```bash
python cbs_scrapper.py
```

```bash
python bloomberg_scrapper.py
```

Combine all generated CSV files

```bash
python combine_csv.py
```

---

## Output

Each scraper generates its own CSV file containing:

- Title
- URL
- Publish Date
- Description / First Paragraph

The combine script merges all CSV files into a single dataset.

---

## Logging

The project automatically generates log files to monitor scraping progress and errors.

- scraper.log
- combine.log

---

## Future Improvements

- Selenium support for JavaScript websites
- Automatic scheduling
- Database integration
- Multi-threaded scraping
- NLP preprocessing
- Sentiment Analysis
- News Classification

---

## Author

Zoha Malik
LMXG 1.53
AI/ML Pre Internship

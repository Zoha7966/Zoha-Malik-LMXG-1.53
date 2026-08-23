"""
pipeline_lib.py
================
Core, reusable logic for the News -> Market-Impact (Spike / Neutral / Crash)
pipeline. The Jupyter notebook (`news_impact_pipeline.ipynb`) imports these
functions and drives them step by step; keeping them here means the logic is
testable and the notebook stays readable.

This module is intentionally split from network code: fetching OHLCV lives in
`fetch_ohlcv.py` (which you run with your Massive key). Everything here is
offline and deterministic.

Sections
--------
 0. Config & paths
 1. Text cleaning helpers
 2. CSV streaming loader + cleaning + dedup + true-publish-date recovery
 3. Company alias -> ticker dictionary + robust matcher
 4. Trading-calendar helpers (NYSE / America-New_York)
 5. Event building (article -> event trading day; dedupe to ticker-day)
 6. Feature engineering from daily OHLCV (added after market data arrives)
 7. Clustering -> Spike / Neutral / Crash label assignment
"""
from __future__ import annotations

import os
import re
import csv
import html
import unicodedata
from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# ────────────────────────────────────────────────────────────────────────────
# 0. CONFIG & PATHS
# ────────────────────────────────────────────────────────────────────────────
NY_TZ = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(PROJECT_DIR, "artifacts")
MARKET_CACHE_DIR = os.path.join(PROJECT_DIR, "market_cache")
RAW_CSV = os.path.join(PROJECT_DIR, "news_dataset.csv")

for _d in (ARTIFACTS_DIR, MARKET_CACHE_DIR):
    os.makedirs(_d, exist_ok=True)

# Only rows whose `source` is one of these are trusted; everything else is a
# CSV-corruption fragment (leaked article text parsed as a new row).
KNOWN_SOURCES = {
    "BBC", "CNBC", "Fox News", "NPR", "CNN", "The Guardian", "Deutsche Welle",
    "Associated Press", "The Independent", "NBC News", "New York Post",
    "Sky News", "France24", "Reuters", "Al Jazeera", "Bloomberg",
}

# Articles shorter than this (after cleaning) are treated as index/teaser pages,
# not real articles, and dropped.
MIN_CONTENT_CHARS = 250
# Only the first N characters of the body are scanned for company mentions
# ("the lead"); a company named in the lead is what the story is about.
LEAD_CHARS = 700

# How many calendar days of OHLCV to pad around the news window so we can
# compute the 20-day volume baseline (before) and t+5 forward returns (after).
OHLCV_PAD_BEFORE = 45
OHLCV_PAD_AFTER = 15

RANDOM_STATE = 42

# Broad-market proxy used when a news item names no company in its headline.
# "Which news moved THE STOCK MARKET" -> measured on SPY (S&P 500 ETF).
MARKET_PROXY = "SPY"
# If True, a company is attributed only when it appears in the TITLE; otherwise
# the article is treated as market-wide news -> SPY. (Your instruction.)
COMPANY_REQUIRES_TITLE = True

# ────────────────────────────────────────────────────────────────────────────
# 1. TEXT CLEANING
# ────────────────────────────────────────────────────────────────────────────
_WS_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

# Titles that are obviously section landing pages / homepages, not articles.
_INDEX_TITLE_RE = re.compile(
    r"(breaking news, video and the latest|latest news & updates|"
    r"^home\b|section front|- bbc news$|top stories)",
    re.IGNORECASE,
)


def clean_text(s: str) -> str:
    """Normalise unicode, unescape HTML entities, strip control chars & collapse
    whitespace. Safe on None."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    s = html.unescape(s)
    s = _CTRL_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s)
    return s.strip()


def looks_like_index_page(title: str, content: str, url: str) -> bool:
    """Heuristic: is this a section/landing page rather than a real article?"""
    if _INDEX_TITLE_RE.search(title or ""):
        return True
    if len(content or "") < MIN_CONTENT_CHARS:
        return True
    # URL that is just a site/section root (very short path) with a homepage-y title
    path = re.sub(r"^https?://[^/]+", "", url or "").strip("/")
    if path == "" or path in {"news", "world", "business", "markets"}:
        return True
    return False


# ────────────────────────────────────────────────────────────────────────────
# 2. LOAD + CLEAN + DEDUP + RECOVER TRUE PUBLISH DATE
# ────────────────────────────────────────────────────────────────────────────
# publish_time_ny looks like: "2026-08-17 08:00:00 PM EDT"
_TS_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}) (AM|PM) (E[SD]T)$"
)


def recover_publish_date(publish_time_ny: str) -> date | None:
    """The scraper stored a *date-only* value as UTC-midnight, then converted to
    New York time — so every timestamp is 7pm/8pm NY and the NY calendar date is
    shifted one day earlier than the true publish date.

    We recover the true publish date by localising the stored NY timestamp back
    to America/New_York and converting to UTC (which lands exactly on the
    original UTC-midnight), then taking that date.

    Returns a `datetime.date` in the New-York-anchored sense, or None if unparsable.
    """
    if not publish_time_ny:
        return None
    m = _TS_RE.match(publish_time_ny.strip())
    if not m:
        return None
    d_str, t_str, ampm, _abbr = m.groups()
    try:
        naive = datetime.strptime(f"{d_str} {t_str} {ampm}", "%Y-%m-%d %I:%M:%S %p")
    except ValueError:
        return None
    ny_dt = naive.replace(tzinfo=NY_TZ)          # localise to New York
    utc_dt = ny_dt.astimezone(UTC)               # back to the original UTC midnight
    return utc_dt.date()                         # == true publish date


def stream_load_clean(csv_path: str = RAW_CSV, verbose: bool = True) -> pd.DataFrame:
    """Stream the (large, partially-corrupted) scraped CSV row by row, keep only
    valid article rows, clean text, recover the true publish date, and dedupe.

    Robust to: BOM, 39 trailing empty columns, embedded newlines, and the
    ~4.5% of rows that are leaked-content fragments.

    Returns a tidy DataFrame with columns:
        source, title, author, content, url, publish_date (datetime.date)
    """
    csv.field_size_limit(10 ** 8)
    rows = []
    total = kept = 0
    with open(csv_path, encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        # map the 6 real columns by name (ignore the trailing empties)
        idx = {name: i for i, name in enumerate(header[:6])}
        need = ("source", "title", "publish_time_ny", "author", "content", "url")
        if not all(n in idx for n in need):
            raise ValueError(f"Unexpected header: {header[:8]}")

        for row in reader:
            total += 1
            if len(row) < 6:
                continue
            source = (row[idx["source"]] or "").strip()
            url = (row[idx["url"]] or "").strip()
            pt = (row[idx["publish_time_ny"]] or "").strip()

            # ---- validity gate: filters out corruption fragments ----
            if source not in KNOWN_SOURCES:
                continue
            if not url.startswith("http"):
                continue
            pub_date = recover_publish_date(pt)
            if pub_date is None:
                continue

            title = clean_text(row[idx["title"]])
            content = clean_text(row[idx["content"]])
            author = clean_text(row[idx["author"]])

            if looks_like_index_page(title, content, url):
                continue

            rows.append(
                dict(source=source, title=title, author=author,
                     content=content, url=url, publish_date=pub_date)
            )
            kept += 1

    df = pd.DataFrame(rows)
    if verbose:
        print(f"  rows read: {total:,}   passed validity+content gate: {kept:,}")

    # ---- dedup: exact URL, then (source, title) ----
    before = len(df)
    df = df.drop_duplicates(subset=["url"], keep="first")
    df = df.drop_duplicates(subset=["source", "title"], keep="first")
    df = df.reset_index(drop=True)
    df["article_id"] = df.index.map(lambda i: f"A{i:06d}")
    if verbose:
        print(f"  after dedup (url, then source+title): {len(df):,}  "
              f"(removed {before - len(df):,})")
        print(f"  publish_date range: {df['publish_date'].min()} -> "
              f"{df['publish_date'].max()}")
    return df


# ────────────────────────────────────────────────────────────────────────────
# 3. COMPANY ALIAS -> TICKER DICTIONARY + MATCHER
# ────────────────────────────────────────────────────────────────────────────
# Curated large-caps most likely to appear in general/business news. Each ticker
# maps to a list of surface aliases. Extend freely.
TICKER_ALIASES: dict[str, list[str]] = {
    "AAPL": ['Apple', 'iPhone', 'iPad', 'Tim Cook'],
    "MSFT": ['Microsoft', 'Satya Nadella'],
    "GOOGL": ['Google', 'Alphabet', 'Sundar Pichai', 'YouTube'],
    "AMZN": ['Amazon', 'AWS', 'Andy Jassy'],
    "META": ['Meta', 'Facebook', 'Instagram', 'WhatsApp', 'Mark Zuckerberg'],
    "NVDA": ['Nvidia', 'NVIDIA', 'Jensen Huang'],
    "TSLA": ['Tesla', 'Elon Musk'],
    "NFLX": ['Netflix'],
    "AMD": ['AMD', 'Advanced Micro Devices'],
    "INTC": ['Intel'],
    "AVGO": ['Broadcom'],
    "QCOM": ['Qualcomm'],
    "ORCL": ['Oracle'],
    "CRM": ['Salesforce'],
    "ADBE": ['Adobe'],
    "IBM": ['IBM'],
    "CSCO": ['Cisco'],
    "PLTR": ['Palantir'],
    "UBER": ['Uber'],
    "ABNB": ['Airbnb'],
    "SHOP": ['Shopify'],
    "PYPL": ['PayPal'],
    "COIN": ['Coinbase'],
    "SNAP": ['Snapchat'],
    "SPOT": ['Spotify'],
    "JPM": ['JPMorgan', 'JP Morgan', 'Jamie Dimon'],
    "GS": ['Goldman Sachs', 'Goldman'],
    "BAC": ['Bank of America'],
    "WFC": ['Wells Fargo'],
    "MS": ['Morgan Stanley'],
    "C": ['Citigroup', 'Citibank'],
    "BRK-B": ['Berkshire Hathaway', 'Berkshire', 'Warren Buffett'],
    "V": ['Visa Inc'],
    "MA": ['Mastercard'],
    "BA": ['Boeing'],
    "GE": ['General Electric'],
    "CAT": ['Caterpillar'],
    "F": ['Ford Motor', 'Ford'],
    "GM": ['General Motors'],
    "WMT": ['Walmart'],
    "TGT": ['Target Corp'],
    "COST": ['Costco'],
    "HD": ['Home Depot'],
    "NKE": ['Nike'],
    "SBUX": ['Starbucks'],
    "MCD": ["McDonald's", 'McDonald'],
    "KO": ['Coca-Cola', 'Coca Cola'],
    "PEP": ['PepsiCo', 'Pepsi'],
    "DIS": ['Disney'],
    "CMCSA": ['Comcast'],
    "T": ['AT&T'],
    "VZ": ['Verizon'],
    "PFE": ['Pfizer'],
    "MRNA": ['Moderna'],
    "JNJ": ['Johnson & Johnson'],
    "LLY": ['Eli Lilly'],
    "UNH": ['UnitedHealth'],
    "XOM": ['ExxonMobil', 'Exxon'],
    "CVX": ['Chevron'],
    "BP": ['BP plc'],
    "SHEL": ['Shell plc'],
    "DAL": ['Delta Air Lines'],
    "UAL": ['United Airlines'],
    "AAL": ['American Airlines'],
    "RIVN": ['Rivian'],
    "LCID": ['Lucid Motors'],
    "NIO": ['Nio'],
    "MU": ['Micron'],
    "TSM": ['TSMC', 'Taiwan Semiconductor'],
    "SONY": ['Sony'],
    "TM": ['Toyota'],
    "BABA": ['Alibaba'],
    "DELL": ['Dell'],
    "HPQ": ['Hewlett-Packard', 'HP Inc'],
    "ROKU": ['Roku'],

    # ── added from S&P 500 constituents ──
    "A": ['Agilent Technologies'],
    "ABBV": ['AbbVie'],
    "ABT": ['Abbott Laboratories'],
    "ACGL": ['Arch Capital Group'],
    "ACN": ['Accenture'],
    "ADI": ['Analog Devices'],
    "ADM": ['Archer Daniels Midland'],
    "ADP": ['Automatic Data Processing'],
    "ADSK": ['Autodesk'],
    "AEE": ['Ameren'],
    "AEP": ['American Electric Power'],
    "AES": ['AES Corporation', 'AES'],
    "AFL": ['Aflac'],
    "AIG": ['American International Group'],
    "AIZ": ['Assurant'],
    "AJG": ['Arthur J. Gallagher & Co.', 'Arthur J. Gallagher &'],
    "AKAM": ['Akamai Technologies'],
    "ALB": ['Albemarle Corporation', 'Albemarle'],
    "ALGN": ['Align Technology'],
    "ALL": ['Allstate'],
    "ALLE": ['Allegion'],
    "AMAT": ['Applied Materials'],
    "AMCR": ['Amcor'],
    "AME": ['Ametek'],
    "AMGN": ['Amgen'],
    "AMP": ['Ameriprise Financial'],
    "AMT": ['American Tower'],
    "ANET": ['Arista Networks'],
    "AON": ['Aon plc', 'Aon'],
    "AOS": ['A. O. Smith'],
    "APA": ['APA Corporation', 'APA'],
    "APD": ['Air Products'],
    "APH": ['Amphenol'],
    "APO": ['Apollo Global Management'],
    "APP": ['AppLovin'],
    "APTV": ['Aptiv'],
    "ARE": ['Alexandria Real Estate Equities'],
    "ARES": ['Ares Management'],
    "ATO": ['Atmos Energy'],
    "AVY": ['Avery Dennison'],
    "AWK": ['American Water Works'],
    "AXON": ['Axon Enterprise'],
    "AXP": ['American Express'],
    "AZO": ['AutoZone'],
    "BALL": ['Ball Corporation', 'Ball'],
    "BAX": ['Baxter International'],
    "BBY": ['Best Buy'],
    "BDX": ['Becton Dickinson'],
    "BEN": ['Franklin Resources'],
    "BF-B": ['Brown–Forman'],
    "BG": ['Bunge Global'],
    "BIIB": ['Biogen'],
    "BKNG": ['Booking Holdings'],
    "BKR": ['Baker Hughes'],
    "BLDR": ['Builders FirstSource'],
    "BLK": ['BlackRock'],
    "BMY": ['Bristol Myers Squibb'],
    "BNY": ['BNY Mellon'],
    "BR": ['Broadridge Financial Solutions'],
    "BRO": ['Brown & Brown'],
    "BSX": ['Boston Scientific'],
    "BX": ['Blackstone Inc.', 'Blackstone'],
    "BXP": ['BXP, Inc.', 'BXP'],
    "CAH": ['Cardinal Health'],
    "CARR": ['Carrier Global'],
    "CASY": ["Casey's"],
    "CB": ['Chubb Limited'],
    "CBOE": ['Cboe Global Markets'],
    "CBRE": ['CBRE Group'],
    "CCI": ['Crown Castle'],
    "CCL": ['Carnival Corporation', 'Carnival'],
    "CDNS": ['Cadence Design Systems'],
    "CDW": ['CDW Corporation', 'CDW'],
    "CEG": ['Constellation Energy'],
    "CF": ['CF Industries'],
    "CFG": ['Citizens Financial Group'],
    "CHD": ['Church & Dwight'],
    "CHRW": ['C.H. Robinson'],
    "CHTR": ['Charter Communications'],
    "CI": ['Cigna'],
    "CIEN": ['Ciena'],
    "CINF": ['Cincinnati Financial'],
    "CL": ['Colgate-Palmolive'],
    "CLX": ['Clorox'],
    "CME": ['CME Group'],
    "CMG": ['Chipotle Mexican Grill'],
    "CMI": ['Cummins'],
    "CMS": ['CMS Energy'],
    "CNC": ['Centene Corporation', 'Centene'],
    "CNP": ['CenterPoint Energy'],
    "COF": ['Capital One'],
    "COHR": ['Coherent Corp.', 'Coherent'],
    "COO": ['Cooper Companies (The)'],
    "COP": ['ConocoPhillips'],
    "COR": ['Cencora'],
    "CPAY": ['Corpay'],
    "CPRT": ['Copart'],
    "CPT": ['Camden Property Trust'],
    "CRH": ['CRH plc', 'CRH'],
    "CRL": ['Charles River Laboratories'],
    "CRWD": ['CrowdStrike'],
    "CSGP": ['CoStar Group'],
    "CSX": ['CSX Corporation', 'CSX'],
    "CTAS": ['Cintas'],
    "CTSH": ['Cognizant'],
    "CTVA": ['Corteva'],
    "CVNA": ['Carvana'],
    "CVS": ['CVS Health'],
    "D": ['Dominion Energy'],
    "DASH": ['DoorDash'],
    "DD": ['DuPont'],
    "DDOG": ['Datadog'],
    "DE": ['Deere & Company', 'Deere &'],
    "DECK": ['Deckers Brands'],
    "DG": ['Dollar General'],
    "DGX": ['Quest Diagnostics'],
    "DHI": ['D. R. Horton'],
    "DHR": ['Danaher Corporation', 'Danaher'],
    "DLR": ['Digital Realty'],
    "DLTR": ['Dollar Tree'],
    "DOC": ['Healthpeak Properties'],
    "DOV": ['Dover Corporation', 'Dover'],
    "DOW": ['Dow Inc.', 'Dow'],
    "DPZ": ["Domino's"],
    "DRI": ['Darden Restaurants'],
    "DTE": ['DTE Energy'],
    "DUK": ['Duke Energy'],
    "DVA": ['DaVita'],
    "DVN": ['Devon Energy'],
    "DXCM": ['Dexcom'],
    "EBAY": ['eBay Inc.', 'eBay'],
    "ECHO": ['EchoStar'],
    "ECL": ['Ecolab'],
    "ED": ['Consolidated Edison'],
    "EFX": ['Equifax'],
    "EG": ['Everest Group'],
    "EIX": ['Edison International'],
    "EL": ['Estée Lauder Companies (The)'],
    "ELV": ['Elevance Health'],
    "EME": ['Emcor'],
    "EMR": ['Emerson Electric'],
    "EOG": ['EOG Resources'],
    "EQIX": ['Equinix'],
    "EQT": ['EQT Corporation', 'EQT'],
    "ERIE": ['Erie Indemnity'],
    "ES": ['Eversource Energy'],
    "ESS": ['Essex Property Trust'],
    "ETN": ['Eaton Corporation', 'Eaton'],
    "ETR": ['Entergy'],
    "EVRG": ['Evergy'],
    "EW": ['Edwards Lifesciences'],
    "EXC": ['Exelon'],
    "EXE": ['Expand Energy'],
    "EXPD": ['Expeditors International'],
    "EXPE": ['Expedia Group'],
    "EXR": ['Extra Space Storage'],
    "FANG": ['Diamondback Energy'],
    "FAST": ['Fastenal'],
    "FCX": ['Freeport-McMoRan'],
    "FDS": ['FactSet'],
    "FDX": ['FedEx'],
    "FDXF": ['FedEx Freight'],
    "FE": ['FirstEnergy'],
    "FERG": ['Ferguson Enterprises'],
    "FFIV": ['F5, Inc.', 'F5'],
    "FICO": ['Fair Isaac'],
    "FIS": ['Fidelity National Information Services'],
    "FISV": ['Fiserv'],
    "FITB": ['Fifth Third Bancorp'],
    "FIX": ['Comfort Systems USA'],
    "FLEX": ['Flex Ltd.', 'Flex'],
    "FOX": ['Fox Corporation (Class B)'],
    "FOXA": ['Fox Corporation (Class A)'],
    "FRT": ['Federal Realty Investment Trust'],
    "FSLR": ['First Solar'],
    "FTNT": ['Fortinet'],
    "FTV": ['Fortive'],
    "GD": ['General Dynamics'],
    "GDDY": ['GoDaddy'],
    "GEHC": ['GE HealthCare'],
    "GEN": ['Gen Digital'],
    "GEV": ['GE Vernova'],
    "GILD": ['Gilead Sciences'],
    "GIS": ['General Mills'],
    "GL": ['Globe Life'],
    "GLW": ['Corning Inc.', 'Corning'],
    "GNRC": ['Generac'],
    "GOOG": ['Alphabet Inc. (Class C)'],
    "GPC": ['Genuine Parts Company', 'Genuine Parts'],
    "GPN": ['Global Payments'],
    "GRMN": ['Garmin'],
    "GWW": ['W. W. Grainger'],
    "HAL": ['Halliburton'],
    "HAS": ['Hasbro'],
    "HBAN": ['Huntington Bancshares'],
    "HCA": ['HCA Healthcare'],
    "HIG": ['Hartford (The)'],
    "HII": ['Huntington Ingalls Industries'],
    "HLT": ['Hilton Worldwide'],
    "HON": ['Honeywell Technologies'],
    "HONA": ['Honeywell Aerospace'],
    "HOOD": ['Robinhood Markets'],
    "HPE": ['Hewlett Packard Enterprise'],
    "HRL": ['Hormel Foods'],
    "HSIC": ['Henry Schein'],
    "HST": ['Host Hotels & Resorts'],
    "HSY": ['Hershey Company (The)'],
    "HUBB": ['Hubbell Incorporated'],
    "HUM": ['Humana'],
    "HWM": ['Howmet Aerospace'],
    "IBKR": ['Interactive Brokers'],
    "ICE": ['Intercontinental Exchange'],
    "IDXX": ['Idexx Laboratories'],
    "IEX": ['IDEX Corporation', 'IDEX'],
    "IFF": ['International Flavors & Fragrances'],
    "INCY": ['Incyte'],
    "INTU": ['Intuit'],
    "INVH": ['Invitation Homes'],
    "IP": ['International Paper'],
    "IQV": ['IQVIA'],
    "IR": ['Ingersoll Rand'],
    "IRM": ['Iron Mountain'],
    "ISRG": ['Intuitive Surgical'],
    "IT": ['Gartner'],
    "ITW": ['Illinois Tool Works'],
    "IVZ": ['Invesco'],
    "J": ['Jacobs Solutions'],
    "JBHT": ['J.B. Hunt'],
    "JBL": ['Jabil'],
    "JCI": ['Johnson Controls'],
    "JKHY": ['Jack Henry & Associates'],
    "KDP": ['Keurig Dr Pepper'],
    "KEY": ['KeyCorp', 'Key'],
    "KEYS": ['Keysight Technologies'],
    "KHC": ['Kraft Heinz'],
    "KIM": ['Kimco Realty'],
    "KKR": ['KKR & Co.', 'KKR &'],
    "KLAC": ['KLA Corporation', 'KLA'],
    "KMB": ['Kimberly-Clark'],
    "KMI": ['Kinder Morgan'],
    "KR": ['Kroger'],
    "KVUE": ['Kenvue'],
    "L": ['Loews Corporation', 'Loews'],
    "LDOS": ['Leidos'],
    "LEN": ['Lennar'],
    "LH": ['Labcorp'],
    "LHX": ['L3Harris'],
    "LII": ['Lennox International'],
    "LIN": ['Linde plc', 'Linde'],
    "LITE": ['Lumentum'],
    "LMT": ['Lockheed Martin'],
    "LNT": ['Alliant Energy'],
    "LOW": ["Lowe's"],
    "LRCX": ['Lam Research'],
    "LULU": ['Lululemon Athletica'],
    "LUV": ['Southwest Airlines'],
    "LVS": ['Las Vegas Sands'],
    "LYB": ['LyondellBasell'],
    "LYV": ['Live Nation Entertainment'],
    "MAA": ['Mid-America Apartment Communities'],
    "MAR": ['Marriott International'],
    "MAS": ['Masco'],
    "MCHP": ['Microchip Technology'],
    "MCK": ['McKesson Corporation', 'McKesson'],
    "MCO": ["Moody's Corporation", "Moody's"],
    "MDLZ": ['Mondelez International'],
    "MDT": ['Medtronic'],
    "MET": ['MetLife'],
    "MGM": ['MGM Resorts'],
    "MKC": ['McCormick & Company', 'McCormick &'],
    "MLM": ['Martin Marietta Materials'],
    "MMM": ['3M'],
    "MNST": ['Monster Beverage'],
    "MO": ['Altria'],
    "MOS": ['Mosaic Company (The)'],
    "MPC": ['Marathon Petroleum'],
    "MPWR": ['Monolithic Power Systems'],
    "MRK": ['Merck & Co.', 'Merck &'],
    "MRSH": ['Marsh McLennan'],
    "MRVL": ['Marvell Technology'],
    "MSCI": ['MSCI'],
    "MSI": ['Motorola Solutions'],
    "MTB": ['M&T Bank'],
    "MTD": ['Mettler Toledo'],
    "NCLH": ['Norwegian Cruise Line Holdings'],
    "NDAQ": ['Nasdaq, Inc.', 'Nasdaq'],
    "NDSN": ['Nordson Corporation', 'Nordson'],
    "NEE": ['NextEra Energy'],
    "NEM": ['Newmont'],
    "NI": ['NiSource'],
    "NOC": ['Northrop Grumman'],
    "NOW": ['ServiceNow'],
    "NRG": ['NRG Energy'],
    "NSC": ['Norfolk Southern'],
    "NTAP": ['NetApp'],
    "NTRS": ['Northern Trust'],
    "NUE": ['Nucor'],
    "NVR": ['NVR, Inc.', 'NVR'],
    "NWS": ['News Corp (Class B)'],
    "NWSA": ['News Corp (Class A)'],
    "NXPI": ['NXP Semiconductors'],
    "O": ['Realty Income'],
    "ODFL": ['Old Dominion'],
    "OKE": ['Oneok'],
    "OMC": ['Omnicom Group'],
    "ON": ['ON Semiconductor'],
    "ORLY": ["O'Reilly Automotive"],
    "OTIS": ['Otis Worldwide'],
    "OXY": ['Occidental Petroleum'],
    "PANW": ['Palo Alto Networks'],
    "PAYX": ['Paychex'],
    "PCAR": ['Paccar'],
    "PCG": ['PG&E Corporation', 'PG&E'],
    "PEG": ['Public Service Enterprise Group'],
    "PFG": ['Principal Financial Group'],
    "PG": ['Procter & Gamble'],
    "PGR": ['Progressive Corporation', 'Progressive'],
    "PH": ['Parker Hannifin'],
    "PHM": ['PulteGroup'],
    "PKG": ['Packaging Corporation of America'],
    "PLD": ['Prologis'],
    "PM": ['Philip Morris International'],
    "PNC": ['PNC Financial Services'],
    "PNR": ['Pentair'],
    "PNW": ['Pinnacle West Capital'],
    "PODD": ['Insulet Corporation', 'Insulet'],
    "PPG": ['PPG Industries'],
    "PPL": ['PPL Corporation', 'PPL'],
    "PRU": ['Prudential Financial'],
    "PSA": ['Public Storage'],
    "PSKY": ['Paramount Skydance Corporation', 'Paramount Skydance'],
    "PSX": ['Phillips 66'],
    "PTC": ['PTC Inc.', 'PTC'],
    "PWR": ['Quanta Services'],
    "Q": ['Qnity Electronics'],
    "RCL": ['Royal Caribbean Group'],
    "RDDT": ['Reddit'],
    "REG": ['Regency Centers'],
    "REGN": ['Regeneron Pharmaceuticals'],
    "RF": ['Regions Financial Corporation', 'Regions Financial'],
    "RJF": ['Raymond James Financial'],
    "RL": ['Ralph Lauren Corporation', 'Ralph Lauren'],
    "RMD": ['ResMed'],
    "ROK": ['Rockwell Automation'],
    "ROL": ['Rollins, Inc.', 'Rollins'],
    "ROP": ['Roper Technologies'],
    "ROST": ['Ross Stores'],
    "RSG": ['Republic Services'],
    "RTX": ['RTX Corporation', 'RTX'],
    "RVTY": ['Revvity'],
    "SBAC": ['SBA Communications'],
    "SCHW": ['Charles Schwab Corporation', 'Charles Schwab'],
    "SHW": ['Sherwin-Williams'],
    "SJM": ['J.M. Smucker Company (The)'],
    "SLB": ['Schlumberger'],
    "SMCI": ['Supermicro'],
    "SNA": ['Snap-on'],
    "SNDK": ['Sandisk'],
    "SNPS": ['Synopsys'],
    "SO": ['Southern Company', 'Southern'],
    "SOLV": ['Solventum'],
    "SPG": ['Simon Property Group'],
    "SPGI": ['S&P Global'],
    "SRE": ['Sempra'],
    "STE": ['Steris'],
    "STLD": ['Steel Dynamics'],
    "STT": ['State Street Corporation', 'State Street'],
    "STX": ['Seagate Technology'],
    "STZ": ['Constellation Brands'],
    "SW": ['Smurfit Westrock'],
    "SWK": ['Stanley Black & Decker'],
    "SWKS": ['Skyworks Solutions'],
    "SYF": ['Synchrony Financial'],
    "SYK": ['Stryker Corporation', 'Stryker'],
    "SYY": ['Sysco'],
    "TAP": ['Molson Coors Beverage Company', 'Molson Coors Beverage'],
    "TDG": ['TransDigm Group'],
    "TDY": ['Teledyne Technologies'],
    "TECH": ['Bio-Techne'],
    "TEL": ['TE Connectivity'],
    "TER": ['Teradyne'],
    "TFC": ['Truist Financial'],
    "TJX": ['TJX Companies'],
    "TKO": ['TKO Group Holdings'],
    "TMO": ['Thermo Fisher Scientific'],
    "TMUS": ['T-Mobile US'],
    "TPL": ['Texas Pacific Land Corporation', 'Texas Pacific Land'],
    "TPR": ['Tapestry, Inc.', 'Tapestry'],
    "TRGP": ['Targa Resources'],
    "TRMB": ['Trimble Inc.', 'Trimble'],
    "TROW": ['T. Rowe Price'],
    "TRV": ['Travelers Companies (The)'],
    "TSCO": ['Tractor Supply'],
    "TSN": ['Tyson Foods'],
    "TT": ['Trane Technologies'],
    "TTD": ['Trade Desk (The)'],
    "TTWO": ['Take-Two Interactive'],
    "TXN": ['Texas Instruments'],
    "TXT": ['Textron'],
    "TYL": ['Tyler Technologies'],
    "UDR": ['UDR, Inc.', 'UDR'],
    "UHS": ['Universal Health Services'],
    "ULTA": ['Ulta Beauty'],
    "UNP": ['Union Pacific Corporation', 'Union Pacific'],
    "UPS": ['United Parcel Service'],
    "URI": ['United Rentals'],
    "USB": ['U.S. Bancorp'],
    "VEEV": ['Veeva Systems'],
    "VICI": ['Vici Properties'],
    "VLO": ['Valero Energy'],
    "VLTO": ['Veralto'],
    "VMC": ['Vulcan Materials Company', 'Vulcan Materials'],
    "VMRK": ['Vivmark Residential'],
    "VRSK": ['Verisk Analytics'],
    "VRSN": ['Verisign'],
    "VRT": ['Vertiv'],
    "VRTX": ['Vertex Pharmaceuticals'],
    "VST": ['Vistra Corp.', 'Vistra'],
    "VTR": ['Ventas'],
    "VTRS": ['Viatris'],
    "WAB": ['Wabtec'],
    "WAT": ['Waters Corporation', 'Waters'],
    "WBD": ['Warner Bros. Discovery'],
    "WDAY": ['Workday, Inc.', 'Workday'],
    "WDC": ['Western Digital'],
    "WEC": ['WEC Energy Group'],
    "WELL": ['Welltower'],
    "WM": ['Waste Management'],
    "WMB": ['Williams Companies'],
    "WRB": ['W. R. Berkley Corporation', 'W. R. Berkley'],
    "WSM": ['Williams-Sonoma, Inc.', 'Williams-Sonoma'],
    "WST": ['West Pharmaceutical Services'],
    "WTW": ['Willis Towers Watson'],
    "WY": ['Weyerhaeuser'],
    "WYNN": ['Wynn Resorts'],
    "XEL": ['Xcel Energy'],
    "XYL": ['Xylem Inc.', 'Xylem'],
    "XYZ": ['Block, Inc.', 'Block'],
    "YUM": ['Yum! Brands'],
    "ZBH": ['Zimmer Biomet'],
    "ZBRA": ['Zebra Technologies'],
    "ZTS": ['Zoetis'],
}


AMBIGUOUS_ALIASES = {'Key', 'Meta', 'Block', 'Progressive', 'Shell plc', 'Ford', 'Gap', 'Southern', 'Visa Inc', 'Intel', 'Waters', 'Square', 'Amazon', 'Flex', 'Target Corp', 'Oracle', 'Dow', 'Delta Air Lines'}

FINANCE_CUES = {
    "stock", "stocks", "shares", "share", "earnings", "revenue", "profit",
    "nasdaq", "nyse", "ceo", "quarterly", "guidance", "market cap", "ticker",
    "investors", "dividend", "wall street", "ipo", "valuation", "analyst",
    "rally", "sell-off", "selloff", "trading", "buyback",
}

# Human-readable company names for reports.
TICKER_NAME = {t: als[0] for t, als in TICKER_ALIASES.items()}


def _build_alias_regex():
    """One big word-boundary regex over all aliases (longest first so multi-word
    aliases win)."""
    pairs = []
    for tk, aliases in TICKER_ALIASES.items():
        for a in aliases:
            pairs.append((a, tk))
    pairs.sort(key=lambda p: -len(p[0]))
    alias_to_ticker = {a: tk for a, tk in pairs}
    pattern = "|".join(re.escape(a) for a, _ in pairs)
    rx = re.compile(r"(?<![A-Za-z0-9])(" + pattern + r")(?![A-Za-z0-9])")
    return rx, alias_to_ticker


_ALIAS_RX, _ALIAS2TK = _build_alias_regex()


def _companies_in(text: str, has_cue: bool):
    """Find company tickers mentioned in `text`. Ambiguous aliases only count
    when a finance cue word co-occurs (guards e.g. 'Amazon rainforest' -> AMZN).
    Returns (primary_ticker_or_None, ordered_all_tickers)."""
    scores: dict[str, int] = {}
    for m in _ALIAS_RX.finditer(text or ""):
        alias = m.group(1)
        tk = _ALIAS2TK[alias]
        if alias in AMBIGUOUS_ALIASES and not has_cue:
            continue
        scores[tk] = scores.get(tk, 0) + 1
    if not scores:
        return None, []
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return ordered[0][0], [tk for tk, _ in ordered]


def assign_target(title: str, content: str):
    """Decide the market target for one article:
      1. a company named in the TITLE  -> that company's ticker
      2. (optional) a company in the lead, if COMPANY_REQUIRES_TITLE is False
      3. otherwise: market-wide news    -> SPY proxy
    Returns (primary_ticker, all_tickers, target_type)."""
    title = title or ""
    lead = (content or "")[:LEAD_CHARS]
    has_cue = any(cue in (title + " " + lead).lower() for cue in FINANCE_CUES)

    p, a = _companies_in(title, has_cue)
    if p:
        return p, a, "company_title"

    if not COMPANY_REQUIRES_TITLE:
        p, a = _companies_in(lead, has_cue)
        if p:
            return p, a, "company_lead"

    return MARKET_PROXY, [MARKET_PROXY], "market_spy"


def map_targets(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Add `primary_ticker`, `tickers`, `target_type`. Every article gets a
    target (a company or SPY), so all clean rows are kept."""
    prim, alls, typ = [], [], []
    for t, c in zip(df["title"], df["content"]):
        p, a, ty = assign_target(t, c)
        prim.append(p)
        alls.append(a)
        typ.append(ty)
    out = df.copy()
    out["primary_ticker"] = prim
    out["tickers"] = alls
    out["target_type"] = typ
    if verbose:
        n_company = out["target_type"].str.startswith("company").sum()
        n_spy = int((out["target_type"] == "market_spy").sum())
        n_comp_tk = out.loc[out["target_type"].str.startswith("company"),
                            "primary_ticker"].nunique()
        print("  target breakdown:")
        for k, v in out["target_type"].value_counts().items():
            print(f"    {k:14} {v:,}")
        print(f"  company-specific: {n_company:,}  |  market (SPY): {n_spy:,}")
        print(f"  distinct company tickers: {n_comp_tk}")
    return out


# Backward-compatible alias (older cells may call map_tickers).
def map_tickers(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    return map_targets(df, verbose=verbose)


# ────────────────────────────────────────────────────────────────────────────
# 4. TRADING CALENDAR (NYSE)
# ────────────────────────────────────────────────────────────────────────────
def nyse_sessions(start: date, end: date) -> pd.DatetimeIndex:
    """Valid NYSE trading days in [start, end]. Uses pandas_market_calendars if
    available, else a Mon-Fri fallback (US market holidays approximated)."""
    try:
        import pandas_market_calendars as mcal
        cal = mcal.get_calendar("XNYS")
        sched = cal.schedule(start_date=str(start), end_date=str(end))
        return pd.DatetimeIndex(sched.index.normalize())
    except Exception:
        # Fallback: business days (no holiday removal). Good enough to run.
        return pd.bdate_range(start=start, end=end)


def next_session_on_or_after(d: date, sessions: pd.DatetimeIndex) -> date | None:
    """First trading session >= d (rolls weekends/holidays forward)."""
    ts = pd.Timestamp(d)
    pos = sessions.searchsorted(ts, side="left")
    if pos >= len(sessions):
        return None
    return sessions[pos].date()


# ────────────────────────────────────────────────────────────────────────────
# 5. EVENT BUILDING
# ────────────────────────────────────────────────────────────────────────────
def build_events(mapped: pd.DataFrame, sessions: pd.DatetimeIndex,
                 verbose: bool = True):
    """Attach the NYSE event day (first session >= publish_date) to each article,
    then collapse to unique (ticker, event_date) events. This is how we handle
    'multiple articles about the same company in the same window': they share one
    market event and each article inherits that event's label.

    Returns (articles_with_event, events_df).
    """
    art = mapped.copy()
    art["event_date"] = [
        next_session_on_or_after(d, sessions) for d in art["publish_date"]
    ]
    art = art[art["event_date"].notna()].reset_index(drop=True)

    events = (
        art.groupby(["primary_ticker", "event_date"])
        .agg(n_articles=("article_id", "count"),
             article_ids=("article_id", list))
        .reset_index()
        .rename(columns={"primary_ticker": "ticker"})
    )
    if verbose:
        print(f"  articles with a valid event day: {len(art):,}")
        print(f"  unique (ticker, event_date) events: {len(events):,}")
    return art, events


def needed_ticker_daterange(mapped: pd.DataFrame):
    """Compute the ticker universe (incl. the SPY proxy for market-adjustment)
    and the padded OHLCV date range to fetch."""
    tickers = sorted(set(mapped["primary_ticker"].unique()) | {MARKET_PROXY})
    dmin = mapped["publish_date"].min()
    dmax = mapped["publish_date"].max()
    start = dmin - timedelta(days=OHLCV_PAD_BEFORE)
    end = dmax + timedelta(days=OHLCV_PAD_AFTER)
    return tickers, start, end

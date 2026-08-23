# News → Market Impact (Spike / Neutral / Crash)

An end-to-end machine learning pipeline that reads a news article and predicts how
the market reacted around it: **Spike**, **Neutral**, or **Crash**. Prediction is
per *event* = one (ticker, trading session) pair, where the ticker is the company
named in the **title**, or **SPY** if no company is named — i.e. market-wide news.

Built from scratch: scraping → cleaning → time-alignment → feature engineering →
unsupervised labeling → supervised ensemble modeling → calibration → a served
web dashboard and CLI report generator.

---

## Screenshots

Live predictions from `dashboard.py`, covering all four outcomes the model can
show — including the honest low-confidence case, not just the clean wins.

**Spike** — Oracle among midday movers, 56.1% confidence:
![Spike example](screenshots/spike_ORCL.png)

**Crash** — Accenture guidance cut dragging Indian IT stocks, 76.1% confidence:
![Crash example](screenshots/crash_ACN.png)

**Neutral** — routine FDA approval news, 96.8% confidence:
![Neutral example](screenshots/neutral_PFE.png)

**Uncertain** — Micron sell-off headline, 49.4% confidence, below the 55%
abstain threshold. Shown deliberately: the dashboard flags low-confidence
calls as "no signal" instead of forcing a guess, which is the honest behaviour
the metrics above are built around.
![Uncertain example](screenshots/uncertain_MU.png)

---

## Headline results (honest, validated on a locked holdout — no leakage)

This is the final shipped model: FinBERT sentiment **ON**, prior-corrected decision
rule (**α = 0.35**), trained on 5,285 events built from 50,429 articles,
2025-08-04 → 2026-08-13.

| split | n events | accuracy | majority baseline | macro-F1 | baseline F1 |
|---|---|---|---|---|---|
| Dev, 4-fold expanding CV | 4,086 | 0.8796 | 0.8624 | 0.5646 | 0.3087 (+83%) |
| **Locked holdout** (2026-06-01 → 2026-08-13) | **1,199** | **0.8682** | 0.8757 | **0.5354** | 0.3112 |

Holdout macro-F1 95% CI: **[0.4828, 0.5862]** — clears the baseline with room to
spare, so the signal is real. It is lower than the dev-CV number, which is the
expected, honest direction: dev CV is measured across 4 folds and is naturally a
little optimistic; the holdout is the one true out-of-sample read.

**Per-class picture on the holdout (this is the number that matters most — not
the accuracy):**

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| Crash | 0.512 | 0.244 | 0.331 | 90 |
| Neutral | 0.927 | 0.948 | 0.937 | 1,050 |
| Spike | 0.289 | 0.407 | 0.338 | 59 |

Read plainly: the model catches **1 in 4 real Crashes** and **2 in 5 real
Spikes**, and when it calls Spike it is right **29% of the time**. This is a real,
statistically-validated signal — not noise, not a majority-class trick — but it is
a *developing* signal, not a production-grade trading tool. Every number in this
document is reported next to its baseline for exactly this reason.

**Confidence is well-calibrated**, which matters more than raw accuracy for how
this would actually be used:

| model says | right this often | n |
|---|---|---|
| 50–60% confident | 53.3% | 120 |
| 70–80% confident | 79.0% | 171 |
| 80–90% confident | 87.8% | 263 |
| 90–100% confident | **97.8%** | 1,272 |

**Economic sanity check** (measured on dev; direction, not size, is the claim):
events the model calls Spike went on to realise a mean abnormal return **+6.28
percentage points** above events it calls Crash, 95% CI **[+3.53, +9.17]** —
excludes zero on 4/4 folds. Break-even trading cost is 157 bps, well above a
realistic 5 bps retail fill. This check has **not** been re-run on the holdout
in this cycle, so treat the exact 6.28pp figure as dev-only until confirmed.

**The caveat that must be quoted with any of the numbers above.** All of this is
for *"classify the reaction around this news."* For *"forecast the reaction
before it happens"* the honest number is **macro-F1 0.4419**, measured on
strictly pre-market news with outcome-reporting headlines ("Stocks making the
biggest moves midday…") removed.

**On the holdout window itself:** it has been read twice during development
(see `artifacts/holdout_log.json`). Only the first read was a genuinely blind
test; treat the second read reported here as strong dev confirmation rather than
a pristine blind test, and avoid reading it again before further tuning.

---

## Sanity check on real historical events (not a formal metric)

25 real Crash/Spike events were manually re-scored with `predict_news()`, each
using its **actual historical publish date** (so the model sees the market
context that was real at the time, not "today"): **22/25 correct**, and only
**1/25** defaulted to Neutral — evidence the model actively differentiates
extreme events rather than hiding behind the majority class. Because these
events were drawn from the same pool the model trains on, this is a wiring
sanity-check, not a substitute for the holdout numbers above.

---

## The complete technical pipeline

**1. Raw data.** Two ingestion paths feed the same schema:
   - `scraper.py` — the original scrape that produced `news_dataset.csv` (214 MB,
     provenance only, kept but superseded).
   - `candidates_lib.py` — ingests `filtered_candidates/` (10 GDELT DOC 2.0 CSVs,
     263,676 URLs), which supplies **real publication timestamps** and ~3.8×
     more company-level rows than the original scrape.

**2. Cleaning (`pipeline_lib.py`).** Streams and cleans the raw CSV, drops
   index/homepage pages (`looks_like_index_page()` — catches pages like "BBC
   News — Breaking news" that aren't real articles), dedupes on URL then on
   (source, title), and assigns each article an `article_id`.

**3. Company attribution.** `assign_target()` maps the article title to a
   ticker, or falls back to **SPY** (market-wide) if no company is named. 12
   ambiguous names (Amazon, Intel, Meta, Ford, Oracle, Visa, Delta, Block,
   Square, Gap, Target, Shell) are only attributed when a finance cue word
   ("shares", "stock", "earnings", "revenue", …) co-occurs — otherwise "Amazon
   rainforest" would wrongly become an AMZN event.

**4. Time alignment / session assignment.** Every article gets an NY-local
   `ny_hour` and a session date. If published before 16:00 NY, it belongs to
   *that* trading session (`pre_market` if before 9:30, else `intraday`); after
   16:00 it rolls to the **next** session (`after_hours`). This clock-aware rule
   is what lets the model treat an after-hours earnings beat as driving
   *tomorrow's* reaction, not today's already-closed one.

**5. Market data (`ohlcv_loader.py`, `fetch_ohlcv.py`).** Daily OHLCV bars for
   70 tickers, stored as Parquet (`artifacts/ohlcv_data.parquet`) — ~10× smaller
   and faster to load than CSV, and free of the DD/MM/YYYY corruption that hit
   the CSV twin.

**6. Feature engineering (`feature_engineering.py`).** Two feature families,
   **all built with `.shift(1)`** so the event's own trading bar can never leak
   into its own features:
   - **Pre-event market context (`PRE_COLS`, 15 features)** — trailing 5/20/60-day
     volatility, 1/5/20-day returns, volume surge, position vs 52-week
     high/low, rolling beta vs SPY, plus SPY's own trailing vol/return as market
     regime context. This is the **single biggest lever in the whole project**:
     adding it took macro-F1 from 0.5001 → 0.5455 in isolation (`research/_ablate_pre.py`).
   - **Ticker history (`HIST_COLS`, 4 features)** — each ticker's own prior
     Crash/Neutral/Spike base rate, computed **strictly from earlier events only**
     (`cumsum() - own_row`), with an explicit "unknown" (-1.0) flag for tickers
     with fewer than 3 prior events.
   - **Clock features (`CLOCK_COLS`)** — `ny_hour`, day-of-week.

**7. Text features.**
   - Two separate `TfidfVectorizer`s (word 1–2 grams, sublinear TF): **title**
     (40k features, `min_df=2`) and **body** (60k features, `min_df=3`), kept
     separate so a headline word counts for more than the same word on
     paragraph nine.
   - `TruncatedSVD` (200 components) compresses the sparse text into a dense
     block the tree model can consume (LSA).
   - **FinBERT sentiment** (`semantic_features.py`, optional module) adds
     per-event sentiment scores, cached after first computation. Measured
     effect: Crash recall 15%→33%, Spike recall 39%→58% on dev CV (pooled,
     plain-argmax) after adding it — the largest single win after market
     context.
   - `OneHotEncoder` on source, publication bucket (pre_market / intraday /
     after_hours), and has-body flag.
   - `StandardScaler` on the 22 dense numeric features.

**8. Labeling — unsupervised (`clustering_labels.py`).** `KMeans` (k=3) on
   standardised abnormal-return features, fit **separately per regime**
   (market-wide vs single-company, since a market-wide move and a single-stock
   move are different distributions), then clusters are ranked by mean
   abnormal return and mapped to Crash / Neutral / Spike. Verified: true Crash
   events are 96.4% negative-return, true Spike 98.5% positive — the labels
   themselves are clean.

**9. Model — soft-vote ensemble, 65/35 (`event_model.py`, class `Ensemble`).**
   - `LogisticRegression` (C=2, `class_weight="balanced"`, 3000 iters) on the
     full sparse TF-IDF matrix — strong on text, no feature interactions.
   - `HistGradientBoostingClassifier` (300 iters, lr 0.06, 31 leaves, L2=1.0)
     on the dense SVD + numeric block — captures interactions like "high
     trailing volatility AND a negative headline." No native `class_weight`,
     so `compute_sample_weight` is used instead.
   - sklearn's built-in booster on purpose: XGBoost/LightGBM add ~150 MB of
     dependency for no measured gain at this dataset size.

**10. Evaluation.** Expanding-window time-series CV cut strictly on trading
    date (every test event is published after all of that fold's training
    data — no future leakage), plus one final **locked holdout** (last 75
    calendar days, read-logged in `artifacts/holdout_log.json` to prevent
    silent re-peeking).

**11. Calibration & decision rule.** A temperature scalar (`fit_temperature`,
    T=1.237) rescales probabilities to match measured hit-rate (ECE
    0.0253→0.0212) without changing which class wins — that's a separate,
    optional **prior-corrected decision rule** (`prior_corrected_predict`,
    α=0.35 in the shipped bundle) that trades some accuracy/precision for much
    better Crash/Spike recall. Both the plain-argmax and prior-corrected
    numbers are reported above so the trade-off is visible, not hidden.

**12. Serving.** `dashboard.py` (FastAPI + one vanilla HTML page, zero new
    dependencies) and `generate_report.py` (CLI report with probability bars,
    driving features, and a model card) both call the **same** `explain()` /
    `predict_news()` code path, so the UI and the CLI can never show two
    different numbers for the same headline.

**13. Summarization (`summarize.py`).** Feeds the "what this article said"
    section of the CLI report. Extractive TF-IDF-centroid scoring is the
    **default and the path this project actually runs on** (no download, can't
    hallucinate a number); `facebook/bart-large-cnn` abstractive summarization
    is opt-in (`--backend abstractive`, ~1.6 GB download, ported from the
    internship's `assessment_11` Colab notebook).

---

## Technologies used

Python 3.11.9, Windows, CPU-only. No GPU, no cloud service, no paid API for the
model itself.

| Layer | Technology | What it does here |
|---|---|---|
| Dataframes | pandas 3.0.5 | the entire data layer — candidates, OHLCV, event tables, groupby-into-events |
| Numerics | numpy 2.4.6 | probability arrays, rolling maths, bootstrap CIs |
| Sparse matrices | scipy.sparse 1.17.1 | `hstack`/`csr_matrix` — keeps the 100k-column TF-IDF matrix feasible |
| ML | scikit-learn 1.9.0 | vectorisers, models, CV, metrics |
| Persistence | joblib 1.5.3 | saves `artifacts/event_model.joblib` |
| Columnar storage | pyarrow 25.0.1 | Parquet for OHLCV — ~10× smaller/faster than CSV |
| Web API | FastAPI 0.141.1 + uvicorn 0.52.3 | dashboard's JSON endpoints |
| Validation | pydantic 2.13.4 | rejects malformed input before it reaches the model |
| Front end | vanilla HTML/CSS/JS | one self-contained page — no npm, no build step, works offline |
| Scraping | urllib, BeautifulSoup4, lxml | GDELT DOC 2.0 API + `<meta>` extraction |
| Sentiment (optional) | FinBERT | per-event sentiment scoring, cached |
| Summarization | transformers 5.15.0, torch 2.13.0+cpu | `facebook/bart-large-cnn`, off the critical path |

**Deliberately not used:** sentence-transformers/BERT embeddings (an earlier
MiniLM draft scored *worse* than TF-IDF + market context at this sample size);
XGBoost/LightGBM (no measured gain over `HistGradientBoostingClassifier`);
Streamlit/Flask/Django (FastAPI+uvicorn were already installed); React/npm
(a single form doesn't justify a build toolchain); PostgreSQL/pgvector
(Parquet+CSV is sufficient at this scale); yfinance at train time (OHLCV is
fetched once, training never touches the network).

---

## Files at the root

### The pipeline, in execution order

| file | role |
|---|---|
| `pipeline_lib.py` | Foundation. Streams + cleans `news_dataset.csv`, dedupes, maps company-in-title → ticker (else SPY), builds the NYSE session calendar. Everything imports this. |
| `candidates_lib.py` | Ingests `filtered_candidates/` (GDELT). Real publication timestamps, 3.8× more company rows. Clock-aware session rule. |
| `ohlcv_loader.py` / `fetch_ohlcv.py` | Reads / downloads daily price bars into `market_cache/`. |
| `feature_engineering.py` | Abnormal returns vs SPY, trailing volatility/momentum/volume/beta/52-week position. All `.shift(1)` — no leakage. |
| `clustering_labels.py` | KMeans on abnormal return → Spike/Neutral/Crash. |
| `semantic_features.py` | FinBERT sentiment scoring (optional module, cached). |
| `event_model.py` | **The production model.** Builds features, runs CV + holdout, trains, saves the bundle, serves `explain()`/`predict_news()`. Start here when reading code. |
| `rebuild_artifacts.py` | Regenerates everything in `artifacts/` from raw data. |
| `train_classifier.py` | Older article-level harness. **Do not delete** — `event_model.py` imports `load_training_data()` from it. |

### Serving

| file | role |
|---|---|
| `dashboard.py` | FastAPI + uvicorn + one HTML page. Paste a headline, get a live prediction with drivers and a model card. |
| `generate_report.py` | CLI report: probability bars, what drove the call, summary, model card. |
| `summarize.py` | Article summaries — extractive default, BART opt-in. |

### Data collection

| file | role |
|---|---|
| `scraper.py` | Original scraper, kept as provenance. |
| `gather_more_news.py` | GDELT gatherer. Resumable, rate-limit hardened, `--plan` estimates cost first. |

### The deliverable

| file | what it is |
|---|---|
| `news_impact_pipeline.ipynb` | 11-step notebook, the submission — drives the `.py` modules, does not duplicate their logic. |
| `TECHNOLOGIES.md` | Every library used and why. |
| `requirements.txt` | Pinned dependencies. |

---

## Data and artifact files

| path | what | notes |
|---|---|---|
| `news_dataset.csv` | 214 MB raw scrape | read into memory, cleaned there |
| `filtered_candidates/` | 10 GDELT CSVs, 263,676 URLs | 75% of company training rows come from here |
| `market_cache/` | daily OHLCV, 70 tickers | |
| `artifacts/event_model.joblib` | the trained, saved bundle | model + features + calibration + decision rule |
| `artifacts/event_labels.csv` | labelled events | **never open in Excel** — rewrites dates to DD/MM/YYYY and adds ~300 phantom columns |
| `artifacts/event_features.csv` | pre-clustering features | not the labelled file |
| `artifacts/ohlcv_data.parquet` | clean OHLCV | use this, not the CSV twin |
| `artifacts/holdout_log.json` | read-count log for the locked holdout | prevents silent re-peeking |
| `research/` | every ablation behind the numbers above | not needed to run anything, but is the evidence |

---

## How to run

```bash
python event_model.py --holdout --alpha-mode tune --use-alpha   # train + honest CV + locked holdout
python dashboard.py                                             # web UI at http://127.0.0.1:8000
python generate_report.py --title "Nvidia beats earnings, raises guidance" --content-file article.txt
python rebuild_artifacts.py --rebuild-unified                   # regenerate artifacts/ after new data
python summarize.py --csv news_dataset.csv --limit 20            # extractive summaries, no download
```

Order after gathering new news: `rebuild_artifacts.py --rebuild-unified` **then**
`event_model.py`.

---

## Summarization example

Extractive TF-IDF summary on a real scraped article (used in the CLI report's
"what this article said" section):

> **Title:** _Humanoid robots' 'ChatGPT moment' could be 10 years away, Unitree founder says_
>
> **Summary:** _Humanoid robots may be a decade away from their "ChatGPT moment,"
> Unitree Robotics founder Wang Xingxing has said, following his company's soaring
> market debut. Unitree debuted in Shanghai on Wednesday and soared to close 460%
> above its 150.80 yuan offer price, more than five times the price at which the
> company priced its $905 million initial public offering, amid huge interest in
> humanoid robotics as an emerging sector. The forecast is more cautious than
> Wang's speech at the same conference last year, when he said such a moment
> could come in less than five years._

_(One known artifact: some scraped articles concatenate words without a space at
paragraph joins — e.g. "soaredto" above — a scraper-side issue, not a
summarization bug. Harmless for meaning, cosmetic only.)_

---

## Known limitations (read before quoting any number above)

- **Crash recall is low (24.4% on holdout).** The model misses 3 out of 4 real
  crashes. The prior-corrected rule improves this to 33% at a real cost to
  precision and accuracy — a trade, not a fix.
- **Spike precision is weak on holdout (28.9%).** Roughly 7 in 10 "Spike" calls
  are false alarms.
- **The holdout window has been read twice** during development. Treat the
  numbers reported here as strong confirmation, not a pristine, never-touched
  blind test.
- **~38% of training events are not genuinely forecasting-before-the-fact** —
  intraday articles are attributed to a session already underway, and ~20% of
  headlines report a move that already happened. The honest pre-market-only
  macro-F1 is 0.4419, not 0.5354/0.5646.
- **The economic check (+6.28pp Spike-minus-Crash) is measured on dev, not
  re-confirmed on the holdout** in the current run.
- **Never open `artifacts/*.csv` in Excel** — see the data table above.

---

## What's next

- Re-score the economic sanity check on the holdout specifically.
- Address Spike precision directly — either train-time class weighting instead
  of prediction-time prior correction, or a stricter Spike threshold.
- More Crash/Spike training examples from the in-progress full-year scrape,
  which should tighten the wide confidence intervals on the rare classes.
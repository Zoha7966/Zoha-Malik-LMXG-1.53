# Technologies used

Python 3.11.9 on Windows, CPU only. No GPU, no cloud service, no paid API for the
model itself. Every version below is what is actually installed and running.

For what each *file* does rather than each library, see `README.md`.

## Core stack

| Layer | Technology | Version | What it does here |
|---|---|---|---|
| Language | Python | 3.11.9 | everything |
| Dataframes | **pandas** | 3.0.5 | the entire data layer: candidate news, OHLCV, event tables, group-by aggregation into events |
| Numerics | **numpy** | 2.4.6 | probability arrays, rolling maths, bootstrap resampling |
| Sparse matrices | **scipy.sparse** | 1.17.1 | `hstack` / `csr_matrix` — keeps the 100k-column TF-IDF matrix in memory at all |
| Machine learning | **scikit-learn** | 1.9.0 | all models, vectorisers, metrics, CV (details below) |
| Model persistence | **joblib** | 1.5.3 | saves the trained bundle to `artifacts/event_model.joblib` |
| Columnar storage | **pyarrow** | 25.0.1 | Parquet for OHLCV — ~10x smaller and much faster to load than CSV |
| Web API | **FastAPI** | 0.141.1 | the dashboard's JSON endpoints, with pydantic request validation |
| ASGI server | **uvicorn** | 0.52.3 | serves the dashboard on `127.0.0.1:8000` |
| Validation | **pydantic** | 2.13.4 | `NewsIn` request model — rejects malformed input before it reaches the model |
| Front end | **vanilla HTML + CSS + JavaScript** | — | one self-contained page. No npm, no build step, no CDN, works offline |
| Scraping | **urllib** (stdlib), **BeautifulSoup4** 4.15.0, **lxml** 6.1.1 | — | GDELT DOC 2.0 API calls and `<meta>` description extraction |
| Concurrency | **concurrent.futures.ThreadPoolExecutor** (stdlib) | — | parallel description fetching in the scraper's optional second pass |
| Time zones | **zoneinfo** (stdlib) | — | UTC → America/New_York, which decides the trading session |
| Config | **python-dotenv** | 1.2.2 | reads the API key from `.env` (git-ignored, never in source) |
| Summarization (optional) | **transformers** 5.15.0, **torch** 2.13.0+cpu, **tokenizers** 0.22.2, **safetensors** 0.8.0 | — | `facebook/bart-large-cnn` abstractive summaries in `summarize.py`. Installed, but **off the critical path** — see below |

## Summarization — two backends

`summarize.py` produces the short summary in the News Impact Report. It has two
backends and the **extractive one is the default**:

1. **Extractive (default)** — TF-IDF centroid scoring with scikit-learn, which is
   already a hard dependency. Score = `0.55 * cosine(sentence, doc centroid) +
   0.30 * title-term overlap + 0.15 * lead-position bonus`, and the chosen
   sentences are returned in original document order. Runs on CPU in
   milliseconds, downloads nothing, and **cannot hallucinate a number** — which
   matters more than fluency when the text is an earnings figure.
2. **Abstractive (opt-in, `--backend abstractive`)** — `facebook/bart-large-cnn`,
   ported from `assessment_11/ai_news_summarization_colab.ipynb`: same model, same
   130/30 length settings, same batch size 8, same `Unnamed:` overflow-column
   repair. `sshleifer/distilbart-cnn-12-6` via `--light` is ~3× faster and ~2×
   smaller. Opt-in because it pulls ~1.6 GB of weights on first call.

**One portability gotcha, found the hard way:** transformers 5.x **removed** the
`"summarization"` pipeline task. On the installed 5.15.0,
`pipeline("summarization", ...)` raises `KeyError: Unknown task summarization`, and
there is no `text2text-generation` task to fall back to either. Colab still ships
transformers 4.x, so the notebook's code works *there* and fails *here*.
`summarize.py::_load()` therefore tries `pipeline()` first and falls back to
`AutoTokenizer` + `AutoModelForSeq2SeqLM` + `.generate()`, so the same file runs in
both environments.

## The machine learning specifically

**Feature extraction**
- `TfidfVectorizer` — two separate ones, word 1–2 grams, sublinear TF. Title
  (40k features, `min_df=2`) and body (60k, `min_df=3`) are vectorised
  separately so a headline word counts for more than the same word buried in
  paragraph nine.
- `OneHotEncoder` — source, publication bucket, has-body flag.
- `StandardScaler` — the 22 dense numeric features (trailing volatility,
  momentum, volume surge, beta, 52-week position, ticker label history, clock).
- `TruncatedSVD` (200 components) — LSA compression of the sparse text so the
  tree model can consume it.

**Models — a soft-vote ensemble, 0.65 / 0.35**
- `LogisticRegression` (C=2, `class_weight="balanced"`, 3000 iters) on the full
  sparse matrix. Strong on text, cannot express feature interactions.
- `HistGradientBoostingClassifier` (300 iters, lr 0.06, 31 leaves, L2=1.0) on
  the dense SVD + numeric block. Captures "high trailing volatility AND a
  negative headline". Class balance via `compute_sample_weight`, because this
  estimator has no `class_weight` parameter.
- This is sklearn's built-in gradient booster on purpose — XGBoost and LightGBM
  would add ~150 MB of dependencies for no measured gain on this dataset size.

**Labelling (unsupervised)**
- `KMeans` (k=3) on standardised market-reaction features, fitted **separately
  per regime** (market-wide vs single-company), then clusters are ranked by mean
  abnormal return and mapped to Crash / Neutral / Spike.

**Evaluation**
- Expanding-window time-series CV cut on trading date — every test event is
  published strictly after all its training data.
- `accuracy_score`, `f1_score(average="macro")`, `precision_score`,
  `classification_report`, `confusion_matrix`, always printed next to the
  majority-class baseline.
- A bootstrap (numpy) confidence interval on the economic spread.

## Deliberately NOT used *by the classifier*

| Not used | Why |
|---|---|
| torch / transformers **for prediction** | Both *are* installed (torch 2.13.0+cpu, transformers 5.15.0) and `summarize.py` uses them for optional abstractive summaries — but the classifier does not touch them. On 4,101 events a 400M-parameter encoder overfits; TF-IDF + pre-event market context measured **better** and is the right capacity for this data size. Summarization is presentation, not prediction. |
| sentence-transformers / BERT / FinBERT embeddings | Not installed. An earlier draft embedded articles with MiniLM (384-dim) and trained on those; it scored *worse* than TF-IDF + market context on this sample size, so the whole embeddings + Postgres path was dropped. |
| XGBoost / LightGBM | ~150 MB for no measured gain over `HistGradientBoostingClassifier`. |
| Streamlit / Flask / Django | Neither Streamlit nor Flask was installed; FastAPI + uvicorn already were, so the dashboard adds **zero** new dependencies. |
| React / npm / Vite | A single classify form does not justify a build toolchain. |
| PostgreSQL / pgvector | Parquet + CSV is sufficient and portable at this scale. |
| yfinance at train time | OHLCV is fetched once into Parquet; training never touches the network. |

## Running it

```bash
python event_model.py
```

```bash
python dashboard.py
```

```bash
python generate_report.py --title "Nvidia shares surge on data-center guidance" --source CNBC
```

```bash
python gather_more_news.py --test
```

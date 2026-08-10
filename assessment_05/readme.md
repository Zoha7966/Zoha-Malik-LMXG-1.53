# News Category Classification Pipeline (assessment_05)

End-to-end pipeline that classifies news headlines into 6 categories —
**Business, Energy, Health, Markets, Politics, Technology** — using a
PostgreSQL-backed dataset, TF-IDF + hand-crafted features, and a
`LinearSVC` classifier selected via cross-validation.

## Final Results

| Metric | Validation | Test (held-out) |
|---|---|---|
| Accuracy | 84.9% | **85.5%** |
| Macro-F1 | 0.806 | **0.834** |

- **Model selected:** `LinearSVC` (class_weight='balanced', C=1.0), chosen
  over Logistic Regression and SGD via 5-fold stratified CV on macro-F1.
- **Data:** 5000 labeled headlines → 4558 after cleaning/dedup →
  3190 train / 684 val / 684 test (stratified 70/15/15).

Full metrics are saved in `artifacts/model_meta.json` after every training run.

## Project Structure

```
assessment_06/
├── .env.example              # Template for DB credentials — copy to .env and fill in
├── .env                      # Your real DB credentials (git-ignored, never commit)
├── schema.sql                # Postgres table DDL for labeled_articles
├── labeled_data.csv          # Raw source data (URL, Title, Category — 5000 rows)
│
├── db_config.py              # Loads .env, provides get_engine() / TABLE_NAME / MAX_ROWS
├── load_data_to_db.py        # [Step 1] Loads labeled_data.csv into Postgres
├── preprocess.py             # [Step 2] DB -> clean/dedup/domain-extract -> clean_data.csv
├── features.py                # Module only (imported by train.py) — TF-IDF + meta features
├── data_management.py        # [Step 3] clean_data.csv -> stratified train/val/test split
├── train.py                   # [Step 4] CV model selection, final fit, save model + metrics
├── predict.py                  # [Step 5] Inference on new headlines (single or bulk CSV)
│
└── artifacts/                 # ALL GENERATED OUTPUTS (auto-created by the scripts)
    ├── clean_data.csv          # Output of preprocess.py
    ├── train.csv / val.csv / test.csv   # Stratified splits
    ├── label_classes.json      # Encoded category list
    ├── news_category_model.joblib   # FINAL TRAINED MODEL
    └── model_meta.json         # Model type + val/test accuracy + macro-F1
```

## Setup

1. Install dependencies:
   ```bash
   pip install pandas scikit-learn joblib sqlalchemy psycopg2-binary python-dotenv
   ```

2. Copy `.env.example` to `.env` and fill in your real Postgres credentials:
   ```bash
   cp .env.example .env
   ```

3. Make sure Postgres is running and the database in `.env` (`DB_NAME`) exists.

## Run Sequence

Run these **in order**. Steps 1–4 are the training pipeline; step 5 is inference.

```bash
# 1. One-time: load the CSV into Postgres (rerun only if labeled_data.csv changes)
python load_data_to_db.py

# 2. Pull from DB, clean, dedup
python preprocess.py

# 3. Stratified train/val/test split
python data_management.py

# 4. Train, select best model, evaluate, save
python train.py

# 5. Predict on new headlines
python predict.py "Fed signals rate cuts ahead as inflation eases"
# or bulk:
python predict.py --csv new_titles.csv --url-col URL --title-col Title --out predictions.csv
```

`features.py` is never run directly — it's imported inside `train.py`. (It does
have a small `__main__` block for manually sanity-checking the feature matrix
shape if needed: `python features.py`.)

## Author
Zoha Malik 
LMXG-1.53
AIL/ML Pre Internship

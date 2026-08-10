"""
Inference script for the trained news-category classifier.

Usage:
    python3 predict.py "Some news headline here"
    python3 predict.py --csv new_titles.csv --url-col URL --title-col Title --out predictions.csv

The model expects a DataFrame with columns 'Title' and 'domain' (domain is
extracted from the URL the same way it was during training). If you only
have a title with no URL, 'domain' is set to 'unknown'.
"""
import os
import sys
import argparse
import re
import joblib
import pandas as pd
from urllib.parse import urlparse

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'news_category_model.joblib')


def extract_domain(url: str) -> str:
    try:
        d = urlparse(str(url)).netloc.lower()
        return re.sub(r'^www\.', '', d) or 'unknown'
    except Exception:
        return 'unknown'


def predict_titles(titles, urls=None):
    model = joblib.load(MODEL_PATH)
    df = pd.DataFrame({'Title': titles})
    df['domain'] = [extract_domain(u) for u in urls] if urls is not None else 'unknown'
    preds = model.predict(df)
    return preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('title', nargs='?', help='A single headline to classify')
    parser.add_argument('--csv', help='CSV file with titles to classify in bulk')
    parser.add_argument('--title-col', default='Title')
    parser.add_argument('--url-col', default='URL')
    parser.add_argument('--out', default='predictions.csv')
    args = parser.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv)
        urls = df[args.url_col] if args.url_col in df.columns else None
        preds = predict_titles(df[args.title_col].astype(str), urls)
        df['Predicted_Category'] = preds
        df.to_csv(args.out, index=False)
        print(f'Wrote {len(df)} predictions -> {args.out}')
    elif args.title:
        preds = predict_titles([args.title])
        print(f'{args.title!r} -> {preds[0]}')
    else:
        parser.print_help()


if __name__ == '__main__':
    main()

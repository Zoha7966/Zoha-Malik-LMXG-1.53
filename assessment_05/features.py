"""
STAGE 2: FEATURE ENGINEERING
- TF-IDF (word 1-2grams + char 3-5grams) on title text
- Hand-engineered metadata features (length, punctuation, digits, domain freq)
- Combined via sklearn ColumnTransformer/FeatureUnion so it's part of one pipeline
  (fit only on train data at training time -> no leakage)
"""
import re
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


class MetaFeatures(BaseEstimator, TransformerMixin):
    """Hand-engineered numeric features from the title (and domain)."""

    def fit(self, X, y=None):
        # X is a DataFrame with columns ['Title', 'domain']
        self.domain_freq_ = X['domain'].value_counts(normalize=True).to_dict()
        return self

    def transform(self, X):
        titles = X['Title'].astype(str)
        feats = pd.DataFrame(index=X.index)
        feats['char_len'] = titles.str.len()
        feats['word_count'] = titles.str.split().map(len)
        feats['avg_word_len'] = feats['char_len'] / feats['word_count'].replace(0, 1)
        feats['num_digit_count'] = titles.map(lambda s: sum(c.isdigit() for c in s))
        feats['has_dollar'] = titles.str.contains(r'\$').astype(int)
        feats['has_percent'] = titles.str.contains(r'%').astype(int)
        feats['has_question'] = titles.str.contains(r'\?').astype(int)
        feats['has_colon'] = titles.str.contains(r':').astype(int)
        feats['upper_word_ratio'] = titles.map(
            lambda s: sum(1 for w in s.split() if w.isupper() and len(w) > 1) / max(len(s.split()), 1)
        )
        feats['title_case_ratio'] = titles.map(
            lambda s: sum(1 for w in s.split() if w[:1].isupper()) / max(len(s.split()), 1)
        )
        feats['domain_freq'] = X['domain'].map(lambda d: self.domain_freq_.get(d, 0.0))
        return feats.values

    def get_feature_names_out(self, input_features=None):
        return np.array(['char_len', 'word_count', 'avg_word_len', 'num_digit_count',
                          'has_dollar', 'has_percent', 'has_question', 'has_colon',
                          'upper_word_ratio', 'title_case_ratio', 'domain_freq'])


def build_feature_pipeline():
    """Returns a FeatureUnion-like combined transformer built from a ColumnTransformer
    plus a scaler for the numeric block, wired for use inside an sklearn Pipeline."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline

    word_tfidf = TfidfVectorizer(
        analyzer='word', ngram_range=(1, 2), min_df=2, max_df=0.9,
        sublinear_tf=True, stop_words='english'
    )
    char_tfidf = TfidfVectorizer(
        analyzer='char_wb', ngram_range=(3, 5), min_df=3, max_df=0.95,
        sublinear_tf=True
    )
    meta_pipe = Pipeline([
        ('meta', MetaFeatures()),
        ('scale', StandardScaler())
    ])

    ct = ColumnTransformer(
        transformers=[
            ('word_tfidf', word_tfidf, 'Title'),
            ('char_tfidf', char_tfidf, 'Title'),
            ('meta', meta_pipe, ['Title', 'domain']),
        ],
        sparse_threshold=0.3
    )
    return ct


if __name__ == '__main__':
    import os
    ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'artifacts')
    df = pd.read_csv(os.path.join(ART, 'clean_data.csv'))
    ct = build_feature_pipeline()
    X = ct.fit_transform(df)
    print('[features] combined feature matrix shape:', X.shape)
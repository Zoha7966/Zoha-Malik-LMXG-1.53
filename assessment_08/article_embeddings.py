"""
Article Embedding Engine
Computes TF-IDF + TruncatedSVD (40-dim) embeddings for all news article titles.
Results are cached to disk. Used for content-aware click simulation and two-stage retrieval.
"""

import numpy as np
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

EMBEDDING_CACHE = "saved_models/article_embeddings.pkl"
EMBEDDING_DIM = 40


class ArticleEmbedder:
    """
    Fits TF-IDF + TruncatedSVD on all article titles and produces 40-dim embeddings.
    """
    def __init__(self, embedding_dim: int = EMBEDDING_DIM):
        self.embedding_dim = embedding_dim
        self.vectorizer = TfidfVectorizer(max_features=3000, sublinear_tf=True, ngram_range=(1, 2))
        self.svd = TruncatedSVD(n_components=embedding_dim, random_state=42)
        self.fitted = False
        self.article_embeddings: dict = {}   # key: article_title -> 40-dim np.ndarray
        self.all_titles: list = []

    def fit(self, all_articles: list):
        """
        Fits the TF-IDF + SVD pipeline on all article titles.
        all_articles: list of dicts with keys 'title', 'category', 'url'
        """
        self.all_titles = [a["title"] for a in all_articles]
        tfidf_matrix = self.vectorizer.fit_transform(self.all_titles)
        latent_matrix = self.svd.fit_transform(tfidf_matrix)
        latent_matrix = normalize(latent_matrix, norm="l2")   # unit-norm

        for i, article in enumerate(all_articles):
            self.article_embeddings[article["title"]] = latent_matrix[i].astype(np.float32)

        self.fitted = True
        print(f"[ArticleEmbedder] Fitted {len(all_articles)} articles -> {self.embedding_dim}-dim SVD embeddings.")
        print(f"[ArticleEmbedder] TF-IDF vocab size: {len(self.vectorizer.vocabulary_)}")

    def get_embedding(self, title: str) -> np.ndarray:
        """Returns 40-dim embedding for a given article title. Falls back to zeros if unseen."""
        if title in self.article_embeddings:
            return self.article_embeddings[title]
        # Out-of-vocabulary: transform on the fly
        if self.fitted:
            tfidf_vec = self.vectorizer.transform([title])
            latent = self.svd.transform(tfidf_vec)
            return normalize(latent, norm="l2")[0].astype(np.float32)
        return np.zeros(self.embedding_dim, dtype=np.float32)

    def cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Fast cosine similarity between two unit-normed vectors."""
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a < 1e-8 or norm_b < 1e-8:
            return 0.0
        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

    def save(self, path: str = EMBEDDING_CACHE):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "vectorizer": self.vectorizer,
                "svd": self.svd,
                "article_embeddings": self.article_embeddings,
                "embedding_dim": self.embedding_dim,
                "fitted": self.fitted
            }, f)
        print(f"[ArticleEmbedder] Saved embedding cache to '{path}'.")

    def load(self, path: str = EMBEDDING_CACHE) -> bool:
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.vectorizer = data["vectorizer"]
        self.svd = data["svd"]
        self.article_embeddings = data["article_embeddings"]
        self.embedding_dim = data["embedding_dim"]
        self.fitted = data["fitted"]
        print(f"[ArticleEmbedder] Loaded {len(self.article_embeddings)} article embeddings from cache.")
        return True


# Singleton instance used throughout the system
_EMBEDDER_SINGLETON: ArticleEmbedder = None


def get_embedder(all_articles: list = None, force_refit: bool = False) -> ArticleEmbedder:
    """
    Returns the global ArticleEmbedder singleton.
    - If cache exists and force_refit=False: loads from cache.
    - Otherwise: fits from scratch on all_articles and saves cache.
    """
    global _EMBEDDER_SINGLETON
    if _EMBEDDER_SINGLETON is not None and not force_refit:
        return _EMBEDDER_SINGLETON

    embedder = ArticleEmbedder(embedding_dim=EMBEDDING_DIM)

    if not force_refit and embedder.load(EMBEDDING_CACHE):
        _EMBEDDER_SINGLETON = embedder
        return _EMBEDDER_SINGLETON

    # Fit from scratch
    if all_articles is None:
        raise ValueError("all_articles must be provided when fitting from scratch.")
    embedder.fit(all_articles)
    embedder.save(EMBEDDING_CACHE)
    _EMBEDDER_SINGLETON = embedder
    return _EMBEDDER_SINGLETON


if __name__ == "__main__":
    # Quick test
    from data_loader import NewsRepository
    repo = NewsRepository()
    all_arts = [a for arts in repo.articles_by_cat.values() for a in arts]
    emb = get_embedder(all_arts, force_refit=True)
    print(f"Sample embedding shape: {emb.get_embedding(all_arts[0]['title']).shape}")

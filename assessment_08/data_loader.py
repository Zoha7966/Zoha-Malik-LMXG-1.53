"""
Data Loader Module
Loads news dataset from labeled_data.csv and extended categories.
Now supports article embedding attachment and top-k content-aware candidate retrieval.
"""

import pandas as pd
import numpy as np
import os
from user_profiles import CATEGORIES, NUM_CATEGORIES
from config import CONFIG

EXTENDED_ARTICLES = {
    "Entertainment": [
        "Summer Blockbuster Breaks All-Time Box Office Records Worldwide",
        "Famous Director Announces Surprise Sequel to Award-Winning Sci-Fi Epic",
        "Music Streaming Giant Unveils AI-Powered Playlist Recommendations",
        "Behind the Scenes: Inside the Making of Year's Biggest Hit Series",
        "Celebrity Gala Raises Millions for Global Children's Education"
    ],
    "Finance": [
        "Central Bank Holds Interest Rates Steady Amid Inflation Signals",
        "Global Banking Sector Reports Record Quarterly Earnings Surplus",
        "Personal Finance Guide: 5 Strategies to Optimize Portfolio Yields",
        "Venture Capital Investments Surpass $50 Billion in Q3 Surge",
        "Mortgage Rates Drop to Lowest Level in 18 Months"
    ],
    "Sports": [
        "Championship Finals: Underdog Team Pulls Off Stunning Victory",
        "Olympic Sprinter Breaks World Record in Thrilling 100m Final",
        "Star Player Signs Record-Breaking Contract Extension",
        "Tactical Analysis: How Modern Data Analytics Changed Football Strategy",
        "Tennis Major Tournament Delivers Shocking Upset in Semifinals"
    ],
    "Science": [
        "Astronomers Discover Earth-Sized Exoplanet in Habitable Zone",
        "Breakthrough Quantum Computing Algorithm Solves Decades-Old Math Problem",
        "Deep Sea Expedition Uncovers Dozens of Previously Unknown Species",
        "James Webb Space Telescope Captures Stunning Image of Early Galaxy Cluster",
        "Fusion Energy Experiment Achieves Net Energy Gain Milestone"
    ],
    "Lifestyle": [
        "The Rise of Mindful Living: 10 Daily Habits for Better Mental Clarity",
        "Top Architectural Trends Transforming Modern Urban Living Spaces",
        "Sustainable Gastronomy: How Farm-to-Table Dining is Evolving",
        "Remote Work Travel: Top 5 Destinations for Digital Nomads",
        "The Science of Sleep: Simple Routine Hacks for Peak Energy"
    ]
}


class NewsRepository:
    """Stores and queries news articles by category. Supports content-aware candidate retrieval."""
    
    def __init__(self, csv_path: str = CONFIG.dataset_path):
        self.csv_path = csv_path
        self.articles_by_cat = {cat: [] for cat in CATEGORIES}
        self._load_data()
        self._embedder = None  # Lazy-loaded after embedder is ready

    def _load_data(self):
        if os.path.exists(self.csv_path):
            df = pd.read_csv(self.csv_path)
            for _, row in df.iterrows():
                cat = row["Category"]
                if cat in self.articles_by_cat:
                    self.articles_by_cat[cat].append({
                        "title": str(row["Title"]),
                        "url": str(row["URL"]),
                        "category": cat,
                        "embedding": None   # filled in by attach_embeddings()
                    })

        # Populate extended categories
        for cat, titles in EXTENDED_ARTICLES.items():
            for idx, title in enumerate(titles):
                self.articles_by_cat[cat].append({
                    "title": title,
                    "url": f"https://example.com/news/{cat.lower()}/{idx+1}",
                    "category": cat,
                    "embedding": None
                })

    def attach_embeddings(self, embedder):
        """Attach pre-computed embeddings to all article dicts."""
        self._embedder = embedder
        total = 0
        for cat, articles in self.articles_by_cat.items():
            for article in articles:
                article["embedding"] = embedder.get_embedding(article["title"])
                total += 1
        print(f"[NewsRepository] Attached embeddings to {total} articles.")

    def get_all_articles(self) -> list:
        """Returns flat list of all article dicts."""
        all_arts = []
        for arts in self.articles_by_cat.values():
            all_arts.extend(arts)
        return all_arts

    def sample_article(self, category_name: str, rng: np.random.RandomState = None) -> dict:
        """Random sample from a category (fallback when no interest vector available)."""
        articles = self.articles_by_cat.get(category_name, [])
        if not articles:
            return {"title": f"Latest news in {category_name}", "url": "https://example.com",
                    "category": category_name, "embedding": np.zeros(CONFIG.embedding_dim, dtype=np.float32)}
        idx = rng.randint(0, len(articles)) if rng is not None else np.random.randint(0, len(articles))
        return articles[idx]

    def get_top_k_candidates(
        self,
        category_name: str,
        user_interest_vec: np.ndarray,
        top_k: int = CONFIG.top_k_candidates,
        rng: np.random.RandomState = None
    ) -> list:
        """
        Two-Stage Candidate Retrieval:
        Returns top-k articles from the chosen category ranked by cosine similarity
        to the user's current interest vector. If interest vector is zero (cold start),
        falls back to random sampling.
        """
        articles = self.articles_by_cat.get(category_name, [])
        if not articles:
            return [self.sample_article(category_name, rng)]

        # Cold-start: interest vector is zero → sample randomly
        if np.linalg.norm(user_interest_vec) < 1e-6:
            n = min(top_k, len(articles))
            if rng is not None:
                idxs = rng.choice(len(articles), size=n, replace=False)
            else:
                idxs = np.random.choice(len(articles), size=n, replace=False)
            return [articles[i] for i in idxs]

        # Score each article by cosine similarity to interest vector
        scores = []
        for article in articles:
            emb = article.get("embedding")
            if emb is not None and np.linalg.norm(emb) > 1e-6:
                sim = float(np.dot(user_interest_vec, emb) /
                            (np.linalg.norm(user_interest_vec) * np.linalg.norm(emb) + 1e-8))
            else:
                sim = 0.0
            scores.append(sim)

        # Top-k by similarity
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [articles[i] for i in top_indices]

    def get_summary_stats(self) -> dict:
        return {cat: len(arts) for cat, arts in self.articles_by_cat.items()}


if __name__ == "__main__":
    repo = NewsRepository()
    print("Dataset stats:", repo.get_summary_stats())
    print("Total articles:", sum(repo.get_summary_stats().values()))

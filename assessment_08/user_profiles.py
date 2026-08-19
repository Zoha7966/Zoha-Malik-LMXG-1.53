"""
User Profiles and Demographic Grouping Module
10 Training Users + 3 Held-Out Test Users across 4 Demographic Groups and 11 Categories.
Now with article-aware UserState: 40-dim running interest vector and clicked_article tracking.
"""

import numpy as np
from config import CONFIG

# 11 Total Categories
CATEGORIES = [
    "Business",       # 0
    "Markets",        # 1
    "Politics",       # 2
    "Technology",     # 3
    "Energy",         # 4
    "Health",         # 5
    "Entertainment",  # 6
    "Finance",        # 7
    "Sports",         # 8
    "Science",        # 9
    "Lifestyle"       # 10
]

NUM_CATEGORIES = len(CATEGORIES)
CAT2IDX = {cat: idx for idx, cat in enumerate(CATEGORIES)}
IDX2CAT = {idx: cat for idx, cat in enumerate(CATEGORIES)}

GROUPS = {
    "Group_1": "Tech & Financial Traders",
    "Group_2": "Policy & Corporate Leaders",
    "Group_3": "Lifestyle, Health & Media",
    "Group_4": "Generalist / High Exploration"
}

# 10 Training Users (0..9) + 3 Unseen Held-Out Test Users (10..12)
USER_PROFILES = {
    # --- TRAINING USERS (0..9) ---
    0: {
        "name": "User_1 (Alice - Tech Enthusiast)",
        "group": "Group_1",
        "preferences": {"Technology": 0.90, "Science": 0.80, "Markets": 0.50, "Business": 0.30, "Health": 0.10}
    },
    1: {
        "name": "User_2 (Bob - Wall Street Trader)",
        "group": "Group_1",
        "preferences": {"Markets": 0.95, "Finance": 0.90, "Business": 0.70, "Energy": 0.40, "Politics": 0.30}
    },
    2: {
        "name": "User_3 (Charlie - Corporate Exec)",
        "group": "Group_2",
        "preferences": {"Business": 0.90, "Politics": 0.85, "Finance": 0.75, "Markets": 0.60, "Technology": 0.20}
    },
    3: {
        "name": "User_4 (Diana - Green Energy Researcher)",
        "group": "Group_2",
        "preferences": {"Energy": 0.95, "Science": 0.85, "Politics": 0.60, "Technology": 0.50, "Business": 0.30}
    },
    4: {
        "name": "User_5 (Ethan - Wellness & Health Coach)",
        "group": "Group_3",
        "preferences": {"Health": 0.90, "Lifestyle": 0.85, "Science": 0.60, "Entertainment": 0.40, "Sports": 0.30}
    },
    5: {
        "name": "User_6 (Fiona - Pop Culture & Sports Fan)",
        "group": "Group_3",
        "preferences": {"Entertainment": 0.95, "Sports": 0.90, "Lifestyle": 0.70, "Technology": 0.30, "Health": 0.20}
    },
    6: {
        "name": "User_7 (George - Macro Economist)",
        "group": "Group_1",
        "preferences": {"Finance": 0.90, "Markets": 0.85, "Business": 0.80, "Politics": 0.70, "Energy": 0.40}
    },
    7: {
        "name": "User_8 (Hannah - Tech Reviewer)",
        "group": "Group_3",
        "preferences": {"Technology": 0.90, "Entertainment": 0.85, "Science": 0.60, "Sports": 0.40, "Lifestyle": 0.30}
    },
    8: {
        "name": "User_9 (Ian - Global Policy Analyst)",
        "group": "Group_2",
        "preferences": {"Politics": 0.95, "Business": 0.70, "Energy": 0.60, "Finance": 0.50, "Markets": 0.40}
    },
    9: {
        "name": "User_10 (Julia - Curious Generalist)",
        "group": "Group_4",
        "preferences": {"Lifestyle": 0.60, "Science": 0.60, "Technology": 0.55, "Entertainment": 0.55, "Health": 0.50}
    },

    # --- HELD-OUT UNSEEN TEST USERS (10..12) ---
    10: {
        "name": "User_11 [HELD-OUT] (Kevin - BioTech & AI Specialist)",
        "group": "Group_1",
        "preferences": {"Health": 0.92, "Technology": 0.88, "Science": 0.85, "Business": 0.40}
    },
    11: {
        "name": "User_12 [HELD-OUT] (Laura - Crypto & Macro Strategist)",
        "group": "Group_1",
        "preferences": {"Finance": 0.95, "Markets": 0.90, "Technology": 0.75, "Politics": 0.50}
    },
    12: {
        "name": "User_13 [HELD-OUT] (Mike - E-Sports & Gaming Streamer)",
        "group": "Group_3",
        "preferences": {"Sports": 0.92, "Entertainment": 0.90, "Technology": 0.85, "Lifestyle": 0.60}
    }
}

TRAIN_USER_IDS = list(range(10))
HELD_OUT_USER_IDS = list(range(10, 13))
ALL_USER_IDS = list(USER_PROFILES.keys())


class UserState:
    """
    Manages dynamic user state during recommendation episodes.
    Now article-aware: tracks a 40-dim running interest vector updated from clicked article embeddings.
    """
    def __init__(self, user_id: int):
        self.user_id = user_id
        self.profile = USER_PROFILES[user_id]
        self.name = self.profile["name"]
        self.group = self.profile["group"]

        # 11-dim base affinity vector (0.05 default for unseen categories)
        self.affinity_vector = np.full(NUM_CATEGORIES, 0.05, dtype=np.float32)
        for cat_name, val in self.profile["preferences"].items():
            if cat_name in CAT2IDX:
                self.affinity_vector[CAT2IDX[cat_name]] = val

        # Dynamic smooth fatigue [0, 1] per category
        self.fatigue = np.zeros(NUM_CATEGORIES, dtype=np.float32)
        
        # Category-level history (last 5 recommended categories)
        self.history = []

        # === ARTICLE-AWARE STATE ===
        # Running mean of clicked article embeddings (40-dim interest vector)
        self.interest_vector = np.zeros(CONFIG.embedding_dim, dtype=np.float32)
        
        # Set of clicked article titles in this session (for repeat-rate metric)
        self.clicked_article_ids: set = set()
        
        # All article titles shown in this session
        self.shown_article_ids: set = set()

    def reset(self):
        """Reset all dynamic state for new episode."""
        self.fatigue = np.zeros(NUM_CATEGORIES, dtype=np.float32)
        self.history = []
        self.interest_vector = np.zeros(CONFIG.embedding_dim, dtype=np.float32)
        self.clicked_article_ids = set()
        self.shown_article_ids = set()

    def get_effective_preference(self, category_idx: int) -> float:
        """Calculates effective preference factoring in smooth dynamic fatigue."""
        base_affinity = float(self.affinity_vector[category_idx])
        fatigue_val = float(self.fatigue[category_idx])
        effective_pref = max(0.01, base_affinity - (fatigue_val * 0.45))
        return float(effective_pref)

    def update_interaction(self, category_idx: int, article_embedding: np.ndarray = None,
                           clicked: bool = False, article_title: str = None):
        """
        Updates:
         1. Smooth fatigue array.
         2. Category history.
         3. Interest vector (if user clicked — running mean update).
         4. Clicked / shown article sets.
        """
        # Smooth fatigue update
        self.fatigue[category_idx] = min(1.0, float(self.fatigue[category_idx]) + 0.30)
        for i in range(NUM_CATEGORIES):
            if i != category_idx:
                self.fatigue[i] = max(0.0, float(self.fatigue[i]) - 0.10)

        # Category history
        self.history.append(category_idx)
        if len(self.history) > 5:
            self.history.pop(0)

        # Article tracking
        if article_title is not None:
            self.shown_article_ids.add(article_title)
            if clicked and article_title not in self.clicked_article_ids:
                self.clicked_article_ids.add(article_title)

        # Interest vector update (running mean of clicked article embeddings)
        if clicked and article_embedding is not None and np.linalg.norm(article_embedding) > 1e-6:
            lr = CONFIG.interest_lr
            self.interest_vector = (1.0 - lr) * self.interest_vector + lr * article_embedding
            # Normalize to keep cosine comparisons valid
            norm = np.linalg.norm(self.interest_vector)
            if norm > 1e-8:
                self.interest_vector = self.interest_vector / norm


if __name__ == "__main__":
    print(f"Total user profiles: {len(USER_PROFILES)}")
    print(f"Train users: {len(TRAIN_USER_IDS)}, Held-out users: {len(HELD_OUT_USER_IDS)}")
    state = UserState(0)
    print(f"Interest vector dim: {state.interest_vector.shape}")

"""
RL Environment: NewsRecEnv (Two-Stage Article-Level Recommendation)
Stage 1: RL Agent chooses category (0..10).
Stage 2: Environment retrieves top-k candidate articles by content similarity to user interest vector.
Stage 3: Content-aware click simulation (category affinity + cosine similarity).

State Vector (73-dim):
  [Base_Affinity(11) + Last_Category_OneHot(11) + Dynamic_Fatigue(11) + Interest_Vector(40)]
"""

import numpy as np
from user_profiles import UserState, NUM_CATEGORIES, USER_PROFILES, CAT2IDX, IDX2CAT, TRAIN_USER_IDS
from data_loader import NewsRepository
from article_embeddings import get_embedder
from config import CONFIG


class NewsRecEnv:
    """
    Two-Stage OpenAI Gym-style RL Environment for News Recommendation.

    Action Space   : Discrete(11) — category index.
    State Space    : 73-dim continuous feature vector.
                     [Affinity(11) | HistoryOneHot(11) | Fatigue(11) | InterestVec(40)]
    Tabular State  : Discrete, bounded 0..119 (for tabular Q-learning).
    """

    def __init__(self, max_steps_per_episode: int = CONFIG.max_steps_per_episode, seed: int = 42):
        self.max_steps = max_steps_per_episode
        self.num_actions = NUM_CATEGORIES
        self.seed_val = seed
        self.rng = np.random.RandomState(seed)

        self.tabular_num_states = 10 * (NUM_CATEGORIES + 1)
        self.vector_dim = CONFIG.state_dim  # 73

        # Load data + embeddings
        self.repo = NewsRepository()
        all_articles = self.repo.get_all_articles()
        self.embedder = get_embedder(all_articles)
        self.repo.attach_embeddings(self.embedder)

        self.current_user_id: int = None
        self.user_state: UserState = None
        self.step_count: int = 0
        self.last_action: int = -1

    def seed(self, seed: int):
        self.seed_val = seed
        self.rng = np.random.RandomState(seed)

    def reset(self, user_id: int = None, user_pool: list = None) -> tuple:
        if user_id is not None:
            self.current_user_id = user_id
        else:
            pool = user_pool if user_pool is not None else TRAIN_USER_IDS
            self.current_user_id = int(self.rng.choice(pool))

        self.user_state = UserState(self.current_user_id)
        self.user_state.reset()
        self.step_count = 0
        self.last_action = -1

        return self._get_tabular_state(), self._get_vector_state()

    def _get_tabular_state(self) -> int:
        bounded_uid = min(9, self.current_user_id)
        last_cat_code = self.last_action + 1
        return bounded_uid * (NUM_CATEGORIES + 1) + last_cat_code

    def _get_vector_state(self) -> np.ndarray:
        """
        73-dim pure feature state — no user ID, fully generalizable.
        [Base_Affinity(11) | Last_Category_OneHot(11) | Fatigue(11) | Interest_Vector(40)]
        """
        affinity = self.user_state.affinity_vector.copy()

        last_cat_one_hot = np.zeros(11, dtype=np.float32)
        if self.last_action >= 0:
            last_cat_one_hot[self.last_action] = 1.0

        fatigue = self.user_state.fatigue.copy()
        interest = self.user_state.interest_vector.copy()

        return np.concatenate([affinity, last_cat_one_hot, fatigue, interest], axis=0)

    def step(self, action: int) -> tuple:
        """
        Two-Stage Recommendation Step:
          Stage 1: RL Agent chose category `action`.
          Stage 2: Retrieve top-k candidates from that category by content similarity.
          Stage 3: Pick best candidate, simulate content-aware user click.
        """
        assert 0 <= action < NUM_CATEGORIES, f"Invalid action {action}"
        self.step_count += 1

        # === Stage 2: Candidate Retrieval ===
        candidates = self.repo.get_top_k_candidates(
            category_name=IDX2CAT[action],
            user_interest_vec=self.user_state.interest_vector,
            top_k=CONFIG.top_k_candidates,
            rng=self.rng
        )

        # Pick the best candidate (already ranked by similarity)
        chosen_article = candidates[0]
        article_emb = chosen_article.get("embedding")
        if article_emb is None:
            article_emb = np.zeros(CONFIG.embedding_dim, dtype=np.float32)

        # === Stage 3: Content-Aware Click Simulation ===
        # Base click probability from category affinity
        cat_affinity = self.user_state.get_effective_preference(action)

        # Content similarity boost
        interest_norm = np.linalg.norm(self.user_state.interest_vector)
        if interest_norm > 1e-6 and np.linalg.norm(article_emb) > 1e-6:
            content_sim = float(np.dot(self.user_state.interest_vector, article_emb) /
                                (interest_norm * np.linalg.norm(article_emb) + 1e-8))
            content_sim = max(0.0, content_sim)  # clamp negatives to 0
        else:
            content_sim = 0.0  # Cold-start: no content signal

        # Combined click probability
        click_prob = (CONFIG.category_affinity_weight * cat_affinity +
                      CONFIG.content_sim_weight * content_sim)
        click_prob = float(np.clip(click_prob, 0.01, 0.99))

        clicked = 1 if self.rng.rand() < click_prob else 0
        read_time = clicked * float(self.rng.uniform(1.5, 4.5)) if clicked else 0.0

        # Novelty Bonus — only awarded when user actually clicks a new-category article
        recent_3 = self.user_state.history[-3:] if len(self.user_state.history) >= 3 else self.user_state.history
        novelty_bonus = CONFIG.novelty_bonus_weight if (clicked and action not in recent_3) else 0.0

        # Fatigue penalty (smooth graded)
        fatigue_penalty = float(self.user_state.fatigue[action]) * CONFIG.fatigue_penalty_weight

        # No-click penalty: -0.5 when user ignores the article
        no_click_penalty = -CONFIG.miss_penalty if not clicked else 0.0

        # Reward Formula
        reward = (CONFIG.click_reward_weight * clicked
                  + CONFIG.read_time_weight * read_time
                  + novelty_bonus
                  - fatigue_penalty
                  - no_click_penalty)

        # Update article-aware user state
        self.user_state.update_interaction(
            category_idx=action,
            article_embedding=article_emb,
            clicked=bool(clicked),
            article_title=chosen_article["title"]
        )
        self.last_action = action

        done = (self.step_count >= self.max_steps)

        info = {
            "user_id": self.current_user_id,
            "user_name": self.user_state.name,
            "group": self.user_state.group,
            "category": IDX2CAT[action],
            "article_title": chosen_article["title"],
            "clicked": bool(clicked),
            "read_time": read_time,
            "eff_pref": cat_affinity,
            "content_sim": content_sim,
            "click_prob": click_prob,
            "fatigue_penalty": fatigue_penalty,
        }

        return self._get_tabular_state(), self._get_vector_state(), reward, done, info


if __name__ == "__main__":
    env = NewsRecEnv(seed=42)
    s_tab, s_vec = env.reset()
    print(f"Vector state shape: {s_vec.shape}  (Expected: 73 dims)")
    _, _, r, _, info = env.step(3)
    print(f"Action=Technology | Reward={r:.2f} | Clicked={info['clicked']} | ContentSim={info['content_sim']:.3f}")
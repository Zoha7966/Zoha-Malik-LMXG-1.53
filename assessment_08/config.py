"""
Centralized Configuration Module
All environment, agent, training, and evaluation hyperparameters.
Updated for two-stage article-level recommendation with 73-dim state.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class SystemConfig:
    # Dataset and User Parameters
    dataset_path: str = "labeled_data.csv"
    num_train_users: int = 10
    num_test_users: int = 13

    # Environment Dynamics
    max_steps_per_episode: int = 20
    click_reward_weight: float = 3.0
    read_time_weight: float = 1.0
    novelty_bonus_weight: float = 1.0
    fatigue_penalty_weight: float = 1.5
    miss_penalty: float = -0.5 
    
    # Article-Level Retrieval
    embedding_dim: int = 40          # TF-IDF + SVD output dimensions
    top_k_candidates: int = 5        # Top-k articles retrieved per category per step
    content_sim_weight: float = 0.15 # Weight of content similarity in click probability
    category_affinity_weight: float = 0.85  # Weight of category affinity in click probability
    interest_lr: float = 0.35        # Running mean step size for user interest vector update

    # RL Hyperparameters
    alpha: float = 0.15              # Tabular Q-learning learning rate
    gamma: float = 0.95              # Discount factor
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.985

    # DQN Hyperparameters
    # State = Affinity(11) + HistoryOneHot(11) + Fatigue(11) + InterestVector(40) = 73 dims
    state_dim: int = 73
    dqn_lr: float = 0.0008
    buffer_capacity: int = 20000
    batch_size: int = 64
    target_update_freq: int = 30
    hidden_dim: int = 256

    # Experiment Execution
    num_episodes: int = 500
    num_test_episodes: int = 100
    seeds: List[int] = field(default_factory=lambda: [42, 100, 123, 777, 999])

    # Paths
    model_dir: str = "saved_models"
    plots_dir: str = "plots"


CONFIG = SystemConfig()

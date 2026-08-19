"""
Evaluation & Benchmarking Module
Multi-seed experiments with upgraded metrics:
- Article-level diversity (unique articles shown / total)
- Repeat-rate (same article shown twice in one session)
- Per-user episode train/test split (400 train / 100 test on same 10 users)
- Held-out user zero-shot generalization test
"""

import numpy as np
import os
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

from news_env import NewsRecEnv
from rl_agents import QLearningAgent, DQNAgent, RandomAgent, GreedyAgent
from user_profiles import USER_PROFILES, CATEGORIES, NUM_CATEGORIES, IDX2CAT, TRAIN_USER_IDS, HELD_OUT_USER_IDS
from config import CONFIG


def compute_normalized_entropy(action_counts: np.ndarray) -> float:
    counts = np.array(action_counts, dtype=np.float32)
    total = np.sum(counts)
    if total == 0:
        return 0.0
    probs = counts / total
    probs = probs[probs > 0]
    raw_entropy = -np.sum(probs * np.log2(probs))
    max_entropy = np.log2(NUM_CATEGORIES)
    return float(raw_entropy / max_entropy)


def run_single_seed_experiment(seed: int, num_episodes: int, max_steps: int):
    """Full training + evaluation for one seed."""
    np.random.seed(seed)
    env = NewsRecEnv(max_steps_per_episode=max_steps, seed=seed)

    q_agent      = QLearningAgent(num_states=env.tabular_num_states, num_actions=env.num_actions, seed=seed)
    dqn_agent    = DQNAgent(state_dim=env.vector_dim, num_actions=env.num_actions, seed=seed)
    rand_agent   = RandomAgent(num_actions=env.num_actions, seed=seed)
    greedy_agent = GreedyAgent(num_actions=env.num_actions, seed=seed)

    agents = {
        "Tabular Q-Learning":   q_agent,
        "Deep Q-Network (DQN)": dqn_agent,
        "Random Baseline":      rand_agent,
        "Static Greedy":        greedy_agent
    }

    # 1. Training Phase (first `num_episodes` episodes on train users)
    for agent_name, agent in agents.items():
        env.seed(seed)
        for ep in range(num_episodes):
            tab_s, vec_s = env.reset(user_pool=TRAIN_USER_IDS)
            for step in range(max_steps):
                action = agent.select_action(tab_s, vec_s, USER_PROFILES[env.current_user_id])
                next_tab, next_vec, reward, done, info = env.step(action)

                if agent_name == "Tabular Q-Learning":
                    agent.update(tab_s, action, reward, next_tab, done)
                    tab_s = next_tab
                elif agent_name == "Deep Q-Network (DQN)":
                    agent.store_transition(vec_s, action, reward, next_vec, done)
                    agent.train_step_update()
                    vec_s = next_vec

            if hasattr(agent, "decay_epsilon"):
                agent.decay_epsilon()

    # Save models
    os.makedirs(CONFIG.model_dir, exist_ok=True)
    q_agent.save(os.path.join(CONFIG.model_dir, "tabular_q.pkl"))
    dqn_agent.save(os.path.join(CONFIG.model_dir, "dqn_model.pt"))

    # 2. Evaluation (pure exploitation)
    eval_results = {}
    for name, agent in agents.items():
        orig_eps = getattr(agent, "epsilon", None)
        if orig_eps is not None:
            agent.epsilon = 0.0

        train_stats   = evaluate_on_user_pool(agent, env, TRAIN_USER_IDS,   CONFIG.num_test_episodes, max_steps)
        heldout_stats = evaluate_on_user_pool(agent, env, HELD_OUT_USER_IDS, CONFIG.num_test_episodes, max_steps)

        if orig_eps is not None:
            agent.epsilon = orig_eps

        eval_results[name] = {"train_users": train_stats, "held_out_users": heldout_stats}

    return eval_results, q_agent, dqn_agent


def evaluate_on_user_pool(agent, env: NewsRecEnv, user_pool: list,
                           num_episodes: int, max_steps: int) -> dict:
    """Evaluates agent on specific user pool with upgraded article-level metrics."""
    ep_rewards = []
    ep_ctrs    = []
    action_counts = np.zeros(NUM_CATEGORIES, dtype=np.int32)

    all_shown_articles   = []   # list of article title sets per episode
    all_repeated_articles = []  # list of repeat counts per episode

    for ep in range(num_episodes):
        tab_s, vec_s = env.reset(user_pool=user_pool)
        user_id = env.current_user_id
        r_sum = 0.0
        c_sum = 0
        episode_shown = []

        for step in range(max_steps):
            action = agent.select_action(tab_s, vec_s, USER_PROFILES[user_id])
            next_tab, next_vec, reward, done, info = env.step(action)

            r_sum += reward
            action_counts[action] += 1
            episode_shown.append(info["article_title"])
            if info["clicked"]:
                c_sum += 1

            tab_s, vec_s = next_tab, next_vec

        ep_rewards.append(r_sum)
        ep_ctrs.append((c_sum / max_steps) * 100.0)

        # Article-level diversity & repeat-rate per episode
        all_shown_articles.append(set(episode_shown))
        repeat_count = len(episode_shown) - len(set(episode_shown))
        all_repeated_articles.append(repeat_count)

    norm_entropy       = compute_normalized_entropy(action_counts)
    article_diversity  = np.mean([len(s) / max_steps for s in all_shown_articles])  # unique / total
    repeat_rate        = np.mean(all_repeated_articles) / max_steps                 # fraction of repeats

    return {
        "mean_ctr":         float(np.mean(ep_ctrs)),
        "mean_reward":      float(np.mean(ep_rewards)),
        "norm_entropy":     norm_entropy,
        "article_diversity":float(article_diversity),
        "repeat_rate":      float(repeat_rate),
        "action_counts":    action_counts
    }


def run_multi_seed_benchmark(seeds: list = CONFIG.seeds,
                              num_episodes: int = CONFIG.num_episodes,
                              max_steps: int = CONFIG.max_steps_per_episode):
    print("=" * 95)
    print(f" [RUN] MULTI-SEED BENCHMARK ({len(seeds)} Seeds: {seeds})")
    print(f"       Episodes/Seed: {num_episodes} | Steps/Ep: {max_steps}")
    print("=" * 95)

    all_seed_evals = []
    last_q_agent, last_dqn_agent = None, None

    for i, s in enumerate(seeds):
        print(f" Running Seed {i+1}/{len(seeds)} (Seed={s})...")
        eval_res, last_q_agent, last_dqn_agent = run_single_seed_experiment(s, num_episodes, max_steps)
        all_seed_evals.append(eval_res)

    model_names = list(all_seed_evals[0].keys())
    aggregated = {}
    for name in model_names:
        aggregated[name] = {
            "train_ctr":       [e[name]["train_users"]["mean_ctr"]          for e in all_seed_evals],
            "train_reward":    [e[name]["train_users"]["mean_reward"]        for e in all_seed_evals],
            "train_entropy":   [e[name]["train_users"]["norm_entropy"]       for e in all_seed_evals],
            "train_diversity": [e[name]["train_users"]["article_diversity"]  for e in all_seed_evals],
            "train_repeat":    [e[name]["train_users"]["repeat_rate"]        for e in all_seed_evals],
            "heldout_ctr":     [e[name]["held_out_users"]["mean_ctr"]        for e in all_seed_evals],
            "heldout_reward":  [e[name]["held_out_users"]["mean_reward"]     for e in all_seed_evals],
            "heldout_entropy": [e[name]["held_out_users"]["norm_entropy"]    for e in all_seed_evals],
        }

    # ---- Table 1: Train Users ----
    print("\n" + "=" * 95)
    print(" [RESULT] IN-DISTRIBUTION TRAIN USERS (Mean ± Std over 5 Seeds)")
    print("=" * 95)
    print(f"{'Model':<25} | {'CTR %':<18} | {'Avg Reward':<18} | {'Diversity':<10} | {'RepeatRate':<10} | {'Entropy'}")
    print("-" * 95)
    for name in model_names:
        mc, sc  = np.mean(aggregated[name]["train_ctr"]),      np.std(aggregated[name]["train_ctr"])
        mr, sr  = np.mean(aggregated[name]["train_reward"]),   np.std(aggregated[name]["train_reward"])
        md      = np.mean(aggregated[name]["train_diversity"])
        mrp     = np.mean(aggregated[name]["train_repeat"])
        me      = np.mean(aggregated[name]["train_entropy"])
        print(f"{name:<25} | {mc:5.2f}% ± {sc:4.2f}%   | {mr:6.2f} ± {sr:5.2f}   | {md:9.3f} | {mrp:9.3f} | {me:.4f}")
    print("=" * 95)

    # ---- Table 2: Held-Out Users ----
    print("\n" + "=" * 95)
    print(" [GENERALIZATION] HELD-OUT UNSEEN USERS (Zero-Shot)")
    print("=" * 95)
    print(f"{'Model':<25} | {'CTR %':<18} | {'Avg Reward':<18} | {'Entropy'}")
    print("-" * 95)
    for name in model_names:
        mc, sc = np.mean(aggregated[name]["heldout_ctr"]),    np.std(aggregated[name]["heldout_ctr"])
        mr, sr = np.mean(aggregated[name]["heldout_reward"]), np.std(aggregated[name]["heldout_reward"])
        me     = np.mean(aggregated[name]["heldout_entropy"])
        print(f"{name:<25} | {mc:5.2f}% ± {sc:4.2f}%   | {mr:6.2f} ± {sr:5.2f}   | {me:.4f}")
    print("=" * 95)

    plot_results(all_seed_evals[-1], last_q_agent, aggregated)
    return aggregated, last_q_agent, last_dqn_agent


def plot_results(eval_res: dict, q_agent: QLearningAgent, aggregated: dict = None):
    os.makedirs(CONFIG.plots_dir, exist_ok=True)
    plt.style.use("ggplot")
    models = list(eval_res.keys())

    # 1. Q-Values Heatmap
    plt.figure(figsize=(12, 6))
    q_sample = q_agent.q_table[:20, :]
    if HAS_SEABORN:
        sns.heatmap(q_sample, cmap="YlGnBu", xticklabels=CATEGORIES, annot=False)
    else:
        plt.imshow(q_sample, aspect="auto", cmap="YlGnBu")
        plt.xticks(range(NUM_CATEGORIES), CATEGORIES, rotation=45, ha="right")
        plt.colorbar(label="Q-value")
    plt.title("Learned Q-Values Heatmap (States 0-19 vs Categories)", fontsize=12, fontweight="bold")
    plt.xlabel("News Categories")
    plt.ylabel("User-State Index")
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG.plots_dir, "q_heatmap.png"), dpi=300)
    plt.close()

    # 2. Generalization Bar Chart
    plt.figure(figsize=(12, 5))
    x = np.arange(len(models))
    w = 0.35
    train_ctrs   = [eval_res[m]["train_users"]["mean_ctr"]   for m in models]
    heldout_ctrs = [eval_res[m]["held_out_users"]["mean_ctr"] for m in models]
    plt.bar(x - w/2, train_ctrs,   w, label="Train Users (0-9)",            color="#1f77b4")
    plt.bar(x + w/2, heldout_ctrs, w, label="Held-Out Unseen Users (11-13)", color="#ff7f0e")
    plt.ylabel("Click-Through Rate (%)")
    plt.title("Zero-Shot Generalization: Train Users vs Held-Out Unseen Users", fontweight="bold")
    plt.xticks(x, models, fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG.plots_dir, "generalization_test.png"), dpi=300)
    plt.close()

    # 3. Article Diversity vs CTR scatter
    if aggregated:
        plt.figure(figsize=(8, 5))
        colors = ["#1f77b4", "#ff7f0e", "#7f7f7f", "#2ca02c"]
        for i, name in enumerate(models):
            mc_ctr = np.mean(aggregated[name]["train_ctr"])
            md_div = np.mean(aggregated[name]["train_diversity"])
            plt.scatter(md_div, mc_ctr, s=200, color=colors[i % len(colors)], label=name, zorder=5)
        plt.xlabel("Article-Level Diversity (unique/total)")
        plt.ylabel("Click-Through Rate (%)")
        plt.title("Diversity vs Click Accuracy Tradeoff", fontweight="bold")
        plt.legend(fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG.plots_dir, "diversity_vs_ctr.png"), dpi=300)
        plt.close()

    print(f"\n[OK] Plots saved to '{CONFIG.plots_dir}/'")


if __name__ == "__main__":
    run_multi_seed_benchmark(seeds=[42, 100, 123])

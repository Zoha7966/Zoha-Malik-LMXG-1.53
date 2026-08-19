"""
Main Execution Script for Reinforcement Learning News Recommendation System
Features multi-seed statistical evaluation (Mean +- Std), zero-shot generalization testing on held-out users,
model persistence loading, and clean CLI argument parsing.
"""

import argparse
import os
import numpy as np
from config import CONFIG
from evaluate import run_multi_seed_benchmark
from user_profiles import USER_PROFILES, HELD_OUT_USER_IDS, CATEGORIES, IDX2CAT
from news_env import NewsRecEnv
from rl_agents import DQNAgent


def main():
    parser = argparse.ArgumentParser(description="Reinforcement Learning News Recommendation System")
    parser.add_argument("--episodes", type=int, default=CONFIG.num_episodes, help="Training episodes per seed")
    parser.add_argument("--steps", type=int, default=CONFIG.max_steps_per_episode, help="Steps per episode")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 123, 777, 999], help="Seeds for multi-seed evaluation")
    args = parser.parse_args()

    print("=" * 90)
    print("      REINFORCEMENT LEARNING NEWS RECOMMENDATION SYSTEM")
    print("      Tabular Q-Learning vs Deep Q-Networks (DQN) vs Baselines")
    print("=" * 90)

    # 1. Run Multi-Seed Benchmark across Train and Held-Out Users
    aggregated, q_agent, dqn_agent = run_multi_seed_benchmark(
        seeds=args.seeds,
        num_episodes=args.episodes,
        max_steps=args.steps
    )

    # 2. Model Persistence Demonstration (Reloading Saved DQN Weights)
    print("\n" + "=" * 90)
    print(" [PERSISTENCE] MODEL PERSISTENCE TEST - RELOADING TRAINED WEIGHTS FROM DISK")
    print("=" * 90)
    saved_dqn_path = os.path.join(CONFIG.model_dir, "dqn_model.pt")
    reloaded_dqn = DQNAgent(state_dim=CONFIG.state_dim, num_actions=11, seed=42)
    reloaded_dqn.load(saved_dqn_path)
    reloaded_dqn.epsilon = 0.0  # Pure exploitation
    print(f" [OK] Successfully loaded trained DQN weights from '{saved_dqn_path}'!")

    # 3. Live Recommendation Testing Demonstration (Train & Unseen Held-Out Users)
    print("\n" + "=" * 90)
    print("               LIVE RECOMMENDATION TESTING DEMO")
    print("=" * 90)
    
    test_env = NewsRecEnv(max_steps_per_episode=5, seed=42)
    sample_users = [0, 1, 5, 10, 12]  # Train Users 0, 1, 5 + Unseen Held-Out Users 10 (BioTech), 12 (E-Sports)
    
    for u_id in sample_users:
        u_prof = USER_PROFILES[u_id]
        user_type_str = "[HELD-OUT UNSEEN USER]" if u_id in HELD_OUT_USER_IDS else "[TRAIN USER]"
        
        print(f"\n---> Testing Recommendations for {u_prof['name']} {user_type_str}")
        print(f"     Demographic Group: {u_prof['group']} | Preferences: {u_prof['preferences']}")
        print("-" * 90)
        print(f"{'Step':<5} | {'Category':<16} | {'Clicked':<8} | {'ContSim':<8} | {'Reward':<7} | {'Headline'}")
        print("-" * 95)
        
        tab_s, vec_s = test_env.reset(user_id=u_id)
        
        for step in range(5):
            action = reloaded_dqn.select_action(tab_s, vec_s, u_prof)
            next_tab, next_vec, reward, done, info = test_env.step(action)
            
            clicked_str = "YES" if info["clicked"] else "NO "
            sim_str = f"{info['content_sim']:.3f}"
            print(f"{step+1:<5} | {info['category']:<16} | {clicked_str:<8} | {sim_str:<8} | {reward:6.2f} | {info['article_title'][:42]}...")
            tab_s, vec_s = next_tab, next_vec

    print("\n" + "=" * 95)
    print(" [OK] System Execution & Benchmark Completed Successfully!")
    print("      Plots & Saved Models updated:")
    print(f"        - {CONFIG.model_dir}/tabular_q.pkl")
    print(f"        - {CONFIG.model_dir}/dqn_model.pt")
    print(f"        - {CONFIG.plots_dir}/generalization_test.png")
    print(f"        - {CONFIG.plots_dir}/q_heatmap.png")
    print(f"        - {CONFIG.plots_dir}/diversity_vs_ctr.png")
    print("=" * 95)

if __name__ == "__main__":
    main()

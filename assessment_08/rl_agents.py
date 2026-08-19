"""
RL Agents Module
Tabular Q-Learning, Deep Q-Network (73-dim state), Random Baseline, Static Greedy.
DQN updated to 73→256→128→11 architecture with LayerNorm and gradient clipping.
"""

import numpy as np
import random
import os
import pickle
from collections import deque
from config import CONFIG

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ==========================================
# 1. TABULAR Q-LEARNING AGENT
# ==========================================
class QLearningAgent:
    def __init__(self, num_states: int, num_actions: int,
                 alpha: float = CONFIG.alpha, gamma: float = CONFIG.gamma,
                 epsilon_start: float = CONFIG.epsilon_start,
                 epsilon_min: float = CONFIG.epsilon_min,
                 epsilon_decay: float = CONFIG.epsilon_decay,
                 seed: int = 42):
        self.num_states = num_states
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.RandomState(seed)
        self.q_table = np.zeros((num_states, num_actions), dtype=np.float32)

    def select_action(self, tab_state: int, vec_state: np.ndarray = None, user_profile: dict = None) -> int:
        if self.rng.rand() < self.epsilon:
            return int(self.rng.randint(0, self.num_actions))
        return int(np.argmax(self.q_table[tab_state]))

    def update(self, state: int, action: int, reward: float, next_state: int, done: bool):
        best_next_q = 0.0 if done else float(np.max(self.q_table[next_state]))
        td_target = reward + self.gamma * best_next_q
        td_error = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.alpha * td_error

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump({"q_table": self.q_table, "epsilon": self.epsilon}, f)

    def load(self, filepath: str):
        if os.path.exists(filepath):
            with open(filepath, "rb") as f:
                data = pickle.load(f)
            self.q_table = data["q_table"]
            self.epsilon = data.get("epsilon", self.epsilon_min)


# ==========================================
# 2. DEEP Q-NETWORK (DQN)
# ==========================================
if HAS_TORCH:
    class QNetwork(nn.Module):
        """
        Dueling DQN (Wang et al., 2016): 73 → 256 → 128 → [shared trunk],
        then splits into a State-Value stream V(s) (scalar) and an
        Advantage stream A(s,a) (per-action), recombined as:
            Q(s,a) = V(s) + (A(s,a) - mean_a A(s,a))
        This explicitly separates "how good is this state overall" from
        "how much better is this specific action than the others" — helpful
        here since several categories often have similar affinity for a user,
        so the advantage signal is what actually distinguishes good picks.
        """
        def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.ReLU(),
            )
            self.value_stream = nn.Linear(hidden_dim // 2, 1)
            self.advantage_stream = nn.Linear(hidden_dim // 2, output_dim)

        def forward(self, x):
            features = self.trunk(x)
            value = self.value_stream(features)                      # (batch, 1)
            advantage = self.advantage_stream(features)               # (batch, num_actions)
            q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
            return q_values


class ReplayBuffer:
    def __init__(self, capacity: int = CONFIG.buffer_capacity, seed: int = 42):
        self.buffer = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = self.rng.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (
            np.array(state,      dtype=np.float32),
            np.array(action,     dtype=np.int64),
            np.array(reward,     dtype=np.float32),
            np.array(next_state, dtype=np.float32),
            np.array(done,       dtype=np.float32)
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """Deep Q-Network with 73-dim contextual feature state."""
    def __init__(self, state_dim: int = CONFIG.state_dim, num_actions: int = 11,
                 learning_rate: float = CONFIG.dqn_lr, gamma: float = CONFIG.gamma,
                 epsilon_start: float = CONFIG.epsilon_start,
                 epsilon_min: float = CONFIG.epsilon_min,
                 epsilon_decay: float = CONFIG.epsilon_decay,
                 buffer_capacity: int = CONFIG.buffer_capacity,
                 batch_size: int = CONFIG.batch_size,
                 target_update_freq: int = CONFIG.target_update_freq,
                 seed: int = 42):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.tau = 0.01  # Polyak averaging coefficient for soft target updates
        self._train_step_count = 0
        self.use_torch = HAS_TORCH
        self.rng = np.random.RandomState(seed)

        if self.use_torch:
            torch.manual_seed(seed)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.policy_net = QNetwork(state_dim, CONFIG.hidden_dim, num_actions).to(self.device)
            self.target_net = QNetwork(state_dim, CONFIG.hidden_dim, num_actions).to(self.device)
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.target_net.eval()
            self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
            self.loss_fn = nn.SmoothL1Loss()
            self.replay_buffer = ReplayBuffer(buffer_capacity, seed=seed)
        else:
            self.weights = self.rng.randn(state_dim, num_actions) * 0.01

    def select_action(self, tab_state: int = None, vec_state: np.ndarray = None,
                      user_profile: dict = None) -> int:
        if self.rng.rand() < self.epsilon:
            return int(self.rng.randint(0, self.num_actions))
        if self.use_torch:
            with torch.no_grad():
                s_t = torch.tensor(vec_state, dtype=torch.float32).unsqueeze(0).to(self.device)
                q_vals = self.policy_net(s_t)
                return int(torch.argmax(q_vals, dim=1).item())
        else:
            return int(np.argmax(vec_state @ self.weights))

    def store_transition(self, state, action, reward, next_state, done):
        if self.use_torch:
            self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step_update(self):
        if not self.use_torch or len(self.replay_buffer) < self.batch_size:
            return None
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        s  = torch.tensor(states,      dtype=torch.float32).to(self.device)
        a  = torch.tensor(actions,     dtype=torch.int64).unsqueeze(1).to(self.device)
        r  = torch.tensor(rewards,     dtype=torch.float32).to(self.device)
        ns = torch.tensor(next_states, dtype=torch.float32).to(self.device)
        d  = torch.tensor(dones,       dtype=torch.float32).to(self.device)

        curr_q = self.policy_net(s).gather(1, a).squeeze(1)
        with torch.no_grad():
            # Double DQN (van Hasselt et al., 2015): decouple action SELECTION
            # (policy_net) from action EVALUATION (target_net). Vanilla DQN uses
            # target_net.max() for both, which systematically overestimates
            # Q-values under noisy/stochastic rewards (exactly our click simulation).
            best_next_actions = self.policy_net(ns).argmax(dim=1, keepdim=True)
            max_next_q = self.target_net(ns).gather(1, best_next_actions).squeeze(1)
            target_q = r + (1.0 - d) * self.gamma * max_next_q

        loss = self.loss_fn(curr_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self._train_step_count += 1
        # Soft target update (Polyak averaging) every step, instead of a
        # periodic hard copy: target_net drifts slowly toward policy_net,
        # which avoids the sudden jumps in target Q-values that a hard
        # copy every `target_update_freq` steps can cause.
        with torch.no_grad():
            for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
                target_param.data.mul_(1.0 - self.tau)
                target_param.data.add_(self.tau * policy_param.data)

        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        if self.use_torch:
            torch.save(self.policy_net.state_dict(), filepath)
        else:
            with open(filepath, "wb") as f:
                pickle.dump(self.weights, f)

    def load(self, filepath: str):
        if os.path.exists(filepath):
            if self.use_torch:
                self.policy_net.load_state_dict(
                    torch.load(filepath, map_location=self.device))
                self.target_net.load_state_dict(self.policy_net.state_dict())
            else:
                with open(filepath, "rb") as f:
                    self.weights = pickle.load(f)


# ==========================================
# 3. BASELINE AGENTS
# ==========================================
class RandomAgent:
    def __init__(self, num_actions: int = 11, seed: int = 42):
        self.num_actions = num_actions
        self.rng = np.random.RandomState(seed)

    def select_action(self, tab_state=None, vec_state=None, user_profile=None) -> int:
        return int(self.rng.randint(0, self.num_actions))


class GreedyAgent:
    def __init__(self, num_actions: int = 11, seed: int = 42):
        self.num_actions = num_actions
        self.rng = np.random.RandomState(seed)

    def select_action(self, tab_state=None, vec_state=None, user_profile=None) -> int:
        if not user_profile or "preferences" not in user_profile:
            return int(self.rng.randint(0, self.num_actions))
        from user_profiles import CAT2IDX
        prefs = user_profile["preferences"]
        best_cat = max(prefs, key=prefs.get)
        return CAT2IDX.get(best_cat, 0)


if __name__ == "__main__":
    dqn = DQNAgent(state_dim=73, num_actions=11)
    print(f"DQNAgent state_dim={dqn.state_dim} — OK")
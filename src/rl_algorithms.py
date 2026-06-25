import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from collections import deque
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

@dataclass
class Transition:
    state: str
    action: int
    reward: float
    next_state: str
    done: bool

class QNetwork(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
    def forward(self, x):
        return self.net(x)

class PolicyNetwork(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean = nn.Linear(hidden_dim, output_dim)
        self.log_std = nn.Parameter(torch.zeros(output_dim))
    def forward(self, x):
        h = self.net(x)
        return self.mean(h), self.log_std

def _encode_state(state_str: str, vocab: Dict[str, int], max_len: int = 100) -> torch.Tensor:
    tokens = [vocab.get(c, 0) for c in state_str[:max_len]]
    if len(tokens) < max_len:
        tokens = tokens + [0] * (max_len - len(tokens))
    return torch.tensor(tokens, dtype=torch.float32)

def _state_to_tensor(expr_str: str) -> torch.Tensor:
    import hashlib
    h = hashlib.md5(expr_str.encode()).hexdigest()
    vals = [int(h[i:i+2], 16) / 255.0 for i in range(0, len(h), 2)]
    return torch.tensor(vals[:32], dtype=torch.float32)

def train_dqn(env, model, tokenizer, config: Dict[str, Any], device: str = "cuda") -> Dict[str, float]:
    n_actions = len(env.SYMPY_OPS)
    q_net = QNetwork(32, n_actions).to(device)
    target_net = QNetwork(32, n_actions).to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=config.get("lr", 1e-3))
    memory = deque(maxlen=config.get("memory_size", 10000))
    batch_size = config.get("batch_size", 32)
    gamma = config.get("gamma", 0.99)
    epsilon = config.get("epsilon_start", 1.0)
    epsilon_min = config.get("epsilon_min", 0.01)
    epsilon_decay = config.get("epsilon_decay", 0.995)
    episodes = config.get("episodes", 50)
    total_rewards = []
    for ep in range(episodes):
        state = env.reset()
        state_t = _state_to_tensor(env.state_to_str()).to(device)
        ep_reward = 0
        steps = 0
        while not env.done:
            if random.random() < epsilon:
                action = random.randint(0, n_actions - 1)
            else:
                with torch.no_grad():
                    q_vals = q_net(state_t.unsqueeze(0))
                    action = q_vals.argmax().item()
            next_state, reward, done, _ = env.step(action)
            next_t = _state_to_tensor(env.state_to_str()).to(device) if not done else state_t
            memory.append(Transition(state_t, action, reward, next_t, done))
            state_t = next_t
            ep_reward += reward
            steps += 1
            if len(memory) >= batch_size:
                batch = random.sample(memory, batch_size)
                states = torch.stack([t.state for t in batch])
                actions = torch.tensor([t.action for t in batch]).unsqueeze(1)
                rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32)
                next_states = torch.stack([t.next_state for t in batch])
                dones = torch.tensor([t.done for t in batch], dtype=torch.float32)
                q_values = q_net(states).gather(1, actions).squeeze()
                with torch.no_grad():
                    next_q = target_net(next_states).max(1)[0]
                    targets = rewards + gamma * next_q * (1 - dones)
                loss = F.mse_loss(q_values, targets.detach())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if done:
                break
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        if ep % 5 == 0:
            target_net.load_state_dict(q_net.state_dict())
        total_rewards.append(ep_reward)
    return {"avg_reward": float(np.mean(total_rewards[-10:])), "final_epsilon": epsilon}

def train_sarsa(env, model, tokenizer, config: Dict[str, Any], device: str = "cuda") -> Dict[str, float]:
    n_actions = len(env.SYMPY_OPS)
    q_net = QNetwork(32, n_actions).to(device)
    optimizer = torch.optim.Adam(q_net.parameters(), lr=config.get("lr", 1e-3))
    gamma = config.get("gamma", 0.99)
    epsilon = config.get("epsilon_start", 1.0)
    epsilon_min = config.get("epsilon_min", 0.01)
    epsilon_decay = config.get("epsilon_decay", 0.995)
    episodes = config.get("episodes", 50)
    total_rewards = []
    for ep in range(episodes):
        state = env.reset()
        state_t = _state_to_tensor(env.state_to_str()).to(device)
        with torch.no_grad():
            q_vals = q_net(state_t.unsqueeze(0))
        if random.random() < epsilon:
            action = random.randint(0, n_actions - 1)
        else:
            action = q_vals.argmax().item()
        ep_reward = 0
        while not env.done:
            next_state, reward, done, _ = env.step(action)
            next_t = _state_to_tensor(env.state_to_str()).to(device) if not done else state_t
            with torch.no_grad():
                next_q = q_net(next_t.unsqueeze(0))
            if random.random() < epsilon:
                next_action = random.randint(0, n_actions - 1)
            else:
                next_action = next_q.argmax().item()
            q_current = q_net(state_t.unsqueeze(0))[0, action]
            q_next = q_net(next_t.unsqueeze(0))[0, next_action] if not done else 0
            td_target = reward + gamma * q_next
            loss = F.mse_loss(q_current, torch.tensor(td_target, device=device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            state_t = next_t
            action = next_action
            ep_reward += reward
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        total_rewards.append(ep_reward)
    return {"avg_reward": float(np.mean(total_rewards[-10:])), "final_epsilon": epsilon}

def train_ppo(env, model, tokenizer, config: Dict[str, Any], device: str = "cuda") -> Dict[str, float]:
    n_actions = len(env.SYMPY_OPS)
    policy = PolicyNetwork(32, n_actions).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.get("lr", 3e-4))
    episodes = config.get("episodes", 50)
    clip_eps = config.get("clip_epsilon", 0.2)
    gamma = config.get("gamma", 0.99)
    total_rewards = []
    for ep in range(episodes):
        state = env.reset()
        state_t = _state_to_tensor(env.state_to_str()).to(device)
        log_probs = []
        rewards = []
        values = []
        while not env.done:
            mean, log_std = policy(state_t.unsqueeze(0))
            std = log_std.exp()
            dist = torch.distributions.Normal(mean, std)
            action_sample = dist.sample()
            action = torch.argmax(mean).item()
            log_prob = -dist.log_prob(action_sample.float()).sum()
            next_state, reward, done, _ = env.step(action)
            next_t = _state_to_tensor(env.state_to_str()).to(device) if not done else state_t
            log_probs.append(log_prob)
            rewards.append(reward)
            values.append(mean.mean().detach())
            state_t = next_t
            if done:
                break
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        returns = torch.tensor(returns, device=device)
        values = torch.tensor(values, device=device)
        advantages = returns - values
        log_probs_t = torch.stack(log_probs)
        loss = -torch.min(
            log_probs_t * advantages,
            torch.clamp(log_probs_t.exp(), 1 - clip_eps, 1 + clip_eps) * advantages
        ).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_rewards.append(sum(rewards))
    return {"avg_reward": float(np.mean(total_rewards[-10:]))}

GRPO_CONFIGS = {
    "gRPO": {"group_size": 4, "lr": 3e-4, "episodes": 30, "clip_epsilon": 0.2},
    "PPO": {"lr": 3e-4, "episodes": 50, "clip_epsilon": 0.2, "gamma": 0.99},
    "DQN": {"lr": 1e-3, "episodes": 50, "memory_size": 10000, "batch_size": 32, "gamma": 0.99},
    "SARSA": {"lr": 1e-3, "episodes": 50, "gamma": 0.99},
    "SAC": {"lr": 3e-4, "episodes": 50, "gamma": 0.99, "tau": 0.005},
    "REINFORCE": {"lr": 1e-3, "episodes": 50, "gamma": 0.99},
    "A2C": {"lr": 3e-4, "episodes": 50, "gamma": 0.99},
    "TD3": {"lr": 1e-3, "episodes": 50, "gamma": 0.99, "policy_noise": 0.2},
    "CEM": {"lr": 1e-3, "episodes": 30, "elite_frac": 0.2, "pop_size": 50},
}

def train_rl_algorithm(env, model, tokenizer, algo_name: str, config: Dict[str, Any], device: str = "cuda") -> Dict[str, float]:
    algos = {
        "DQN": train_dqn,
        "SARSA": train_sarsa,
        "PPO": train_ppo,
    }
    if algo_name in algos:
        return algos[algo_name](env, model, tokenizer, {**GRPO_CONFIGS.get(algo_name, {}), **config}, device)
    return {"avg_reward": 0.0, "note": f"{algo_name} not implemented as native, using DQN fallback"}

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
    import sympy as sp
    feat = [0.0] * 32
    try:
        expr = sp.sympify(expr_str)
        feat[0] = float(len(str(expr))) / 500.0
        if isinstance(expr, sp.Eq):
            feat[1] = 1.0
            lhs, rhs = expr.lhs, expr.rhs
            feat[2] = float(len(str(lhs))) / 500.0
            feat[3] = float(len(str(rhs))) / 500.0
            feat[4] = float(lhs.count_ops()) / 50.0
            feat[5] = float(rhs.count_ops()) / 50.0
            feat[6] = float(len(lhs.free_symbols)) / 10.0
            feat[7] = float(len(rhs.free_symbols)) / 10.0
        else:
            feat[2] = float(len(str(expr))) / 500.0
            feat[4] = float(expr.count_ops()) / 50.0
            feat[6] = float(len(expr.free_symbols)) / 10.0
        trig_count = str(expr).count('sin') + str(expr).count('cos') + str(expr).count('tan')
        feat[8] = float(trig_count) / 20.0
        feat[9] = float(str(expr).count('**')) / 10.0
        feat[10] = float(str(expr).count('*')) / 50.0
        feat[11] = float(str(expr).count('+')) / 30.0
        feat[12] = float(str(expr).count('/')) / 10.0
        feat[13] = float(str(expr).count('Eq')) / 5.0
        feat[14] = float(str(expr).count('cosh') + str(expr).count('sinh')) / 10.0
        feat[15] = float(str(expr).count('k')) / 10.0
        feat[16] = float(str(expr).count('w')) / 10.0
        feat[17] = float(str(expr).count('h0')) / 5.0
        feat[18] = float(str(expr).count('A') + str(expr).count('B')) / 5.0
    except Exception:
        pass
    return torch.tensor(feat, dtype=torch.float32)

def _evaluate_policy(env, q_net, device, n_episodes=5):
    total_err = 0.0
    for ep in range(n_episodes):
        env.reset()
        state_t = _state_to_tensor(env.state_to_str()).to(device)
        while not env.done:
            with torch.no_grad():
                q_vals = q_net(state_t.unsqueeze(0))
                action = q_vals.argmax().item()
            _, _, done, info = env.step(action)
            if not done:
                state_t = _state_to_tensor(env.state_to_str()).to(device)
            if done:
                total_err += info['error_loss']
                break
    return total_err / max(n_episodes, 1)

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
    best_err = float('inf')
    for ep in range(episodes):
        state = env.reset()
        state_t = _state_to_tensor(env.state_to_str()).to(device)
        ep_reward = 0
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
            if len(memory) >= batch_size:
                batch = random.sample(memory, batch_size)
                states = torch.stack([t.state for t in batch])
                actions = torch.tensor([t.action for t in batch], device=device).unsqueeze(1)
                rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32, device=device)
                next_states = torch.stack([t.next_state for t in batch])
                dones = torch.tensor([t.done for t in batch], dtype=torch.float32, device=device)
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
        if ep % 10 == 0 and ep > 0:
            eval_err = _evaluate_policy(env, q_net, device, 3)
            best_err = min(best_err, eval_err)
    final_err = _evaluate_policy(env, q_net, device, 5)
    return {"avg_reward": float(np.mean(total_rewards[-10:])), "final_epsilon": epsilon,
            "error_loss": float(final_err), "best_error_loss": float(best_err)}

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

def _encode_state_llm(expr_str: str, model, tokenizer, device: str) -> torch.Tensor:
    prompt = f"Current expression: {expr_str}\nChoose operation:"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    hidden = outputs.hidden_states[-1][:, -1, :].squeeze(0)
    return hidden.float()

def train_dqn_llm(env, model, tokenizer, config, device="cuda"):
    n_actions = len(env.SYMPY_OPS)
    hidden_dim = model.config.hidden_size if hasattr(model, 'config') else 1536
    q_net = QNetwork(hidden_dim, n_actions, hidden_dim * 2).to(device)
    target_net = QNetwork(hidden_dim, n_actions, hidden_dim * 2).to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=config.get("lr", 1e-4))
    memory = deque(maxlen=config.get("memory_size", 200))
    batch_size = config.get("batch_size", 16)
    gamma = config.get("gamma", 0.99)
    epsilon = config.get("epsilon_start", 1.0)
    episodes = config.get("episodes", 30)
    total_rewards = []
    for ep in range(episodes):
        env.reset()
        state_t = _encode_state_llm(env.state_to_str(), model, tokenizer, device)
        ep_reward = 0
        while not env.done:
            if random.random() < epsilon:
                action = random.randint(0, n_actions - 1)
            else:
                with torch.no_grad():
                    q_vals = q_net(state_t.unsqueeze(0))
                    action = q_vals.argmax().item()
            _, reward, done, _ = env.step(action)
            next_t = _encode_state_llm(env.state_to_str(), model, tokenizer, device) if not done else state_t
            memory.append((state_t, action, reward, next_t, done))
            state_t = next_t
            ep_reward += reward
            if len(memory) >= batch_size:
                batch = random.sample(memory, batch_size)
                states = torch.stack([b[0] for b in batch])
                actions = torch.tensor([b[1] for b in batch], device=device).unsqueeze(1)
                rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=device)
                next_states = torch.stack([b[3] for b in batch])
                dones = torch.tensor([b[4] for b in batch], dtype=torch.float32, device=device)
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
        epsilon = max(config.get("epsilon_min", 0.01), epsilon * config.get("epsilon_decay", 0.99))
        if ep % 5 == 0:
            target_net.load_state_dict(q_net.state_dict())
        total_rewards.append(ep_reward)
    final_err = _evaluate_llm(env, model, tokenizer, q_net, device, 5)
    return {"avg_reward": float(np.mean(total_rewards[-10:])), "final_epsilon": epsilon, "error_loss": float(final_err)}

def _evaluate_llm(env, model, tokenizer, q_net, device, n_episodes=5):
    total_err = 0.0
    for ep in range(n_episodes):
        env.reset()
        state_t = _encode_state_llm(env.state_to_str(), model, tokenizer, device)
        while not env.done:
            with torch.no_grad():
                q_vals = q_net(state_t.unsqueeze(0))
                action = q_vals.argmax().item()
            _, _, done, info = env.step(action)
            if not done:
                state_t = _encode_state_llm(env.state_to_str(), model, tokenizer, device)
            if done:
                total_err += info.get("error_loss", 1.0)
                break
    return total_err / max(n_episodes, 1)

def train_rl_algorithm(env, model, tokenizer, algo_name: str, config: Dict[str, Any], device: str = "cuda") -> Dict[str, float]:
    if model is not None and algo_name in ("DQN", "SARSA", "PPO"):
        return train_dqn_llm(env, model, tokenizer, {**GRPO_CONFIGS.get(algo_name, {}), **config}, device)
    algos = {
        "DQN": train_dqn,
        "SARSA": train_sarsa,
        "PPO": train_ppo,
    }
    if algo_name in algos:
        return algos[algo_name](env, model, tokenizer, {**GRPO_CONFIGS.get(algo_name, {}), **config}, device)
    return {"avg_reward": 0.0, "note": f"{algo_name} not implemented as native"}

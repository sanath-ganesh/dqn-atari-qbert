from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from models import NatureDQN

@dataclass
class DQNConfig:
    lr: float = 2.5e-4
    gamma: float = 0.99
    batch_size: int = 32
    target_update_freq: int = 10000
    train_freq: int = 4
    learning_starts: int = 50000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay_steps: int = 1_000_000
    huber_loss: bool = True
    max_grad_norm: float = 10.0

class DQNAgent:
    def __init__(self, obs_shape, n_actions, device, cfg: DQNConfig):
        c, h, w = obs_shape
        self.device = device
        self.n_actions = n_actions
        self.online = NatureDQN(c, n_actions).to(device)
        self.target = NatureDQN(c, n_actions).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.cfg = cfg

        self.optimizer = optim.Adam(self.online.parameters(), lr=cfg.lr, eps=1e-4)
        self.loss_fn = nn.SmoothL1Loss() if cfg.huber_loss else nn.MSELoss()

        self.epsilon = cfg.epsilon_start
        self.global_step = 0

    def act(self, obs):
        """obs: np.uint8 (C,H,W)"""
        self.global_step += 1
        eps = self._epsilon_by_step(self.global_step)
        if np.random.rand() < eps:
            return np.random.randint(self.n_actions), eps
        with torch.no_grad():
            t = torch.from_numpy(obs).unsqueeze(0).to(self.device, dtype=torch.float32)
            q = self.online(t)
            a = int(torch.argmax(q, dim=1).item())
            return a, eps

    def _epsilon_by_step(self, step):
        # Linear schedule
        if step >= self.cfg.epsilon_decay_steps:
            return self.cfg.epsilon_end
        frac = step / self.cfg.epsilon_decay_steps
        return self.cfg.epsilon_start + frac * (self.cfg.epsilon_end - self.cfg.epsilon_start)

    def update(self, batch, gamma: float):
        obs, actions, rewards, next_obs, dones = batch
        obs = torch.from_numpy(obs).to(self.device, dtype=torch.float32)
        next_obs = torch.from_numpy(next_obs).to(self.device, dtype=torch.float32)
        actions = torch.from_numpy(actions).to(self.device)
        rewards = torch.from_numpy(rewards).to(self.device)
        dones = torch.from_numpy(dones.astype(np.float32)).to(self.device)

        # Q(s,a)
        q = self.online(obs)
        q_a = q.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # max_a' Q_target(s',a')
            q_next = self.target(next_obs)
            q_next_max, _ = q_next.max(dim=1)
            target = rewards + (1.0 - dones) * gamma * q_next_max

        loss = self.loss_fn(q_a, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()

        return loss.item()

    def maybe_update_target(self, step):
        if step % self.cfg.target_update_freq == 0:
            self.target.load_state_dict(self.online.state_dict())

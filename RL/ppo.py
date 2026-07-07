"""Small PPO policy module used by the VGC10 RL proof of concept."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

DEFAULT_RUNS_DIR = Path(__file__).resolve().parent / "runs"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 128,
                 initial_log_std: float = -1.2):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), float(initial_log_std)))

    def distribution(self, obs: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        mean = self.actor(obs)
        std = self.log_std.exp().expand_as(mean)
        value = self.critic(obs).squeeze(-1)
        return Normal(mean, std), value

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, value = self.distribution(obs)
        raw_action = dist.rsample()
        action = torch.tanh(raw_action)
        log_prob = tanh_normal_log_prob(dist, raw_action, action)
        return action, raw_action, log_prob, value

    def act_deterministic(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dist, value = self.distribution(obs)
        return torch.tanh(dist.mean), value


def tanh_normal_log_prob(dist: Normal, raw_action: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    correction = torch.log(1.0 - action.pow(2) + 1.0e-6).sum(dim=-1)
    return dist.log_prob(raw_action).sum(dim=-1) - correction


def save_checkpoint(path: Path, model: ActorCritic, payload: dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = dict(payload)
    checkpoint["model_state_dict"] = model.state_dict()
    torch.save(checkpoint, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[ActorCritic, dict[str, Any]]:
    checkpoint = torch.load(Path(path), map_location=device)
    model = ActorCritic(
        obs_dim=int(checkpoint["obs_dim"]),
        action_dim=int(checkpoint["action_dim"]),
        hidden=int(checkpoint.get("hidden", 128)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def _latest_named_policy(filename: str, runs_dir: str | Path = DEFAULT_RUNS_DIR) -> Path | None:
    policies = [path for path in Path(runs_dir).glob(f"**/{filename}") if path.is_file()]
    if not policies:
        return None
    return max(policies, key=lambda path: path.stat().st_mtime)


def latest_policy_path(runs_dir: str | Path = DEFAULT_RUNS_DIR) -> Path | None:
    return _latest_named_policy("policy.pt", runs_dir)


def latest_best_policy_path(runs_dir: str | Path = DEFAULT_RUNS_DIR) -> Path | None:
    return _latest_named_policy("best_policy.pt", runs_dir)

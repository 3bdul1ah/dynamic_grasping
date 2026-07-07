"""Train a PPO policy for VGC10 suction picking in PyBullet."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np


def default_cpu_device_requested() -> bool:
    argv = sys.argv[1:]
    for index, arg in enumerate(argv):
        if arg == "--gpu":
            return False
        if arg == "--device":
            value = argv[index + 1].lower() if index + 1 < len(argv) else "cpu"
            return value == "cpu"
        if arg.startswith("--device="):
            return arg.split("=", 1)[1].lower() == "cpu"
    return True


if default_cpu_device_requested():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from RL.ppo import (
    ActorCritic,
    latest_best_policy_path,
    latest_policy_path,
    load_checkpoint,
    save_checkpoint,
    set_seed,
    tanh_normal_log_prob,
)
from RL.vgc10_pick_env import VGC10PickEnv, VGC10PickEnvConfig
from sim_cell.config import ALL_SHAPES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=20_000)
    parser.add_argument("--steps-per-update", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.985)
    parser.add_argument("--gae-lambda", type=float, default=0.94)
    parser.add_argument("--clip-ratio", type=float, default=0.20)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.003)
    parser.add_argument("--value-coef", type=float, default=0.50)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--episode-steps", type=int, default=160)
    parser.add_argument("--shape", default="random", choices=("random",) + ALL_SHAPES)
    parser.add_argument("--speed", type=float, default=0.13)
    parser.add_argument("--randomize-speed", dest="randomize_speed", action="store_true",
                        default=True, help="randomize belt speed every episode (default)")
    parser.add_argument("--fixed-speed", dest="randomize_speed", action="store_false",
                        help="use --speed instead of random belt speed")
    parser.add_argument("--domain-randomization", dest="domain_randomization",
                        action="store_true", default=True,
                        help="randomize object size, mass, friction, yaw, and spawn pose (default)")
    parser.add_argument("--no-domain-randomization", dest="domain_randomization",
                        action="store_false")
    parser.add_argument("--seed", type=int, default=0)
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--gpu", action="store_true",
                              help="train on CUDA GPU, equivalent to --device cuda:<cuda-index>")
    device_group.add_argument("--cpu", action="store_true",
                              help="train on CPU")
    parser.add_argument("--cuda-index", type=int, default=0,
                        help="CUDA device index used with --gpu")
    parser.add_argument("--device", default=None,
                        help="explicit torch device: cpu, cuda, cuda:0, or auto")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="policy.pt to resume; defaults to newest RL/runs/**/policy.pt")
    parser.add_argument("--best", action="store_true",
                        help="resume newest RL/runs/**/best_policy.pt instead of newest policy.pt")
    parser.add_argument("--fresh-start", action="store_true",
                        help="ignore existing policies and start a new model")
    parser.add_argument("--warm-start-steps", type=int, default=1024,
                        help="scripted suction demonstrations before PPO")
    parser.add_argument("--warm-start-epochs", type=int, default=20)
    parser.add_argument("--exploration-std", type=float, default=0.25,
                        help="maximum action standard deviation after warm-start")
    parser.add_argument("--min-exploration-std", type=float, default=0.08,
                        help="minimum action standard deviation")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--save-every-updates", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args)
    resume_path = None
    if not args.fresh_start:
        resume_path = args.checkpoint or (latest_best_policy_path() if args.best else latest_policy_path())

    obs_dim = VGC10PickEnv.observation_dim
    action_dim = VGC10PickEnv.action_dim
    model = ActorCritic(
        obs_dim,
        action_dim,
        hidden=args.hidden,
        initial_log_std=float(np.log(args.exploration_std)),
    ).to(device)
    loaded_checkpoint = None
    if resume_path is not None:
        loaded_model, loaded_checkpoint = load_checkpoint(resume_path, device=device)
        if (
            int(loaded_checkpoint["obs_dim"]) == obs_dim
            and int(loaded_checkpoint["action_dim"]) == action_dim
        ):
            model = loaded_model
            args.hidden = int(loaded_checkpoint.get("hidden", args.hidden))
            clamp_policy_std(model, args)
            print(f"resuming latest policy: {resume_path}", flush=True)
        else:
            print(
                f"ignoring incompatible policy {resume_path}: "
                f"checkpoint obs/action {loaded_checkpoint['obs_dim']}/{loaded_checkpoint['action_dim']} "
                f"!= env {obs_dim}/{action_dim}",
                flush=True,
            )
            loaded_checkpoint = None

    model.train()
    clamp_policy_std(model, args)
    # Create the optimizer before starting the PyBullet GUI. In this Torch
    # build, Adam imports Torch Dynamo/Triton lazily; doing that after PyBullet
    # starts GUI threads can segfault inside native extension loading.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    env_cfg = VGC10PickEnvConfig(
        gui=True,
        seed=args.seed,
        shape=args.shape,
        speed=None if args.randomize_speed else args.speed,
        randomize_speed=args.randomize_speed,
        domain_randomization=args.domain_randomization,
        max_episode_steps=args.episode_steps,
    )
    env = VGC10PickEnv(env_cfg)
    if env.observation_dim != obs_dim or env.action_dim != action_dim:
        raise RuntimeError(
            f"model/env dimension mismatch: model {obs_dim}/{action_dim}, "
            f"env {env.observation_dim}/{env.action_dim}"
        )
    run_dir = args.run_dir or (
        resume_path.parent if loaded_checkpoint is not None
        else Path("RL/runs") / f"vgc10_ppo_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    obs = env.reset(args.seed)
    if args.warm_start_steps > 0:
        obs = behavior_clone_from_expert(env, model, optimizer, args, device)

    config_path = run_dir / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "train_args": args_to_jsonable(args) | {"run_dir": str(run_dir), "device": str(device)},
                "env_config": env_cfg.to_jsonable(),
                "obs_dim": env.observation_dim,
                "action_dim": env.action_dim,
                "resumed_from": str(resume_path) if loaded_checkpoint is not None else None,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    episode_returns = deque(maxlen=50)
    episode_successes = deque(maxlen=50)
    current_return = 0.0
    current_success_rate = 0.0
    rollout_episode_return = 0.0
    total_steps = int(loaded_checkpoint.get("total_steps", 0)) if loaded_checkpoint else 0
    update_index = int(loaded_checkpoint.get("update", 0)) if loaded_checkpoint else 0
    best_success_rate = existing_best_success_rate(run_dir)
    if best_success_rate is None and loaded_checkpoint is not None:
        best_success_rate = float(loaded_checkpoint.get("success_rate50", float("-inf")))
    if best_success_rate is None:
        best_success_rate = float("-inf")
    target_steps = total_steps + args.timesteps
    finished = False

    try:
        while total_steps < target_steps:
            rollout = collect_rollout(env, model, obs, rollout_episode_return, args, device)
            obs = rollout.pop("last_obs")
            rollout_episode_return = rollout.pop("episode_return")
            total_steps += len(rollout["rewards"])
            update_index += 1

            for ret, success in rollout.pop("episodes"):
                episode_returns.append(ret)
                episode_successes.append(float(success))

            stats = ppo_update(model, optimizer, rollout, args, device)
            clamp_policy_std(model, args)
            mean_return = float(np.mean(episode_returns)) if episode_returns else 0.0
            success_rate = float(np.mean(episode_successes)) if episode_successes else 0.0
            current_return = mean_return
            current_success_rate = success_rate
            print(
                f"update {update_index:04d}  steps {total_steps:7d}  "
                f"return50 {mean_return:7.2f}  success50 {success_rate:5.2f}  "
                f"policy {stats['policy_loss']:+.4f}  value {stats['value_loss']:.4f}  "
                f"entropy {stats['entropy']:.3f}",
                flush=True,
            )

            if update_index % args.save_every_updates == 0:
                save_policy(run_dir / "policy.pt", model, env, args, update_index, total_steps, current_return, success_rate)
            if success_rate > best_success_rate:
                best_success_rate = success_rate
                save_policy(run_dir / "best_policy.pt", model, env, args, update_index, total_steps, current_return, success_rate)
                print(
                    f"new best policy: {run_dir / 'best_policy.pt'}  "
                    f"success50 {success_rate:.2f}",
                    flush=True,
                )

        save_policy(run_dir / "policy.pt", model, env, args, update_index, total_steps, current_return, current_success_rate)
        print(f"saved policy: {run_dir / 'policy.pt'}")
        finished = True
    except KeyboardInterrupt:
        print("\ntraining interrupted")
        save_policy(run_dir / "policy.pt", model, env, args, update_index, total_steps, current_return, current_success_rate)
        print(f"saved interrupted policy: {run_dir / 'policy.pt'}")
    finally:
        if finished:
            hold_gui_open(env)
        close_env(env)


def behavior_clone_from_expert(env: VGC10PickEnv, model: ActorCritic,
                               optimizer: torch.optim.Optimizer,
                               args: argparse.Namespace,
                               device: torch.device) -> np.ndarray:
    observations, actions = [], []
    episode_observations, episode_actions = [], []
    obs = env.reset(args.seed)
    episodes = 0
    successes = 0
    max_steps = max(args.warm_start_steps * 5, args.warm_start_steps + env.config.max_episode_steps)

    for _ in range(max_steps):
        if len(observations) >= args.warm_start_steps:
            break
        action = env.expert_action()
        episode_observations.append(obs)
        episode_actions.append(action)
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            episodes += 1
            if bool(info.get("success", False)):
                successes += 1
                remaining = args.warm_start_steps - len(observations)
                observations.extend(episode_observations[:remaining])
                actions.extend(episode_actions[:remaining])
            episode_observations, episode_actions = [], []
            obs = env.reset()

    if not observations:
        print(
            "warm start: no successful scripted suction episodes were collected; "
            "skipping behavior cloning",
            flush=True,
        )
        return obs

    obs_tensor = torch.as_tensor(np.asarray(observations, dtype=np.float32), device=device)
    action_tensor = torch.as_tensor(np.asarray(actions, dtype=np.float32), device=device)
    batch_size = min(args.minibatch_size, len(observations))
    indices = np.arange(len(observations))
    last_loss = 0.0

    for _ in range(args.warm_start_epochs):
        np.random.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            mb = indices[start:start + batch_size]
            pred = torch.tanh(model.actor(obs_tensor[mb]))
            loss = F.mse_loss(pred, action_tensor[mb])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            clamp_policy_std(model, args)
            last_loss = float(loss.item())

    success_rate = successes / max(episodes, 1)
    print(
        f"warm start: {len(observations)} successful expert steps  "
        f"episodes {episodes}  success {success_rate:.2f}  bc_loss {last_loss:.4f}",
        flush=True,
    )
    clamp_policy_std(model, args)
    return env.reset()


def hold_gui_open(env: VGC10PickEnv):
    print("training finished. PyBullet GUI will stay open; close the window or press Ctrl+C to exit.")
    try:
        while env.env.world.connected():
            env.env.step()
    except KeyboardInterrupt:
        pass


def close_env(env: VGC10PickEnv):
    try:
        env.close()
    except KeyboardInterrupt:
        pass


def collect_rollout(env: VGC10PickEnv, model: ActorCritic, obs: np.ndarray,
                    episode_return: float, args: argparse.Namespace,
                    device: torch.device) -> dict:
    obs_buf, action_buf, raw_action_buf = [], [], []
    log_prob_buf, reward_buf, done_buf, value_buf = [], [], [], []
    episodes = []
    for _ in range(args.steps_per_update):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            action, raw_action, log_prob, value = model.sample(obs_tensor)
        action_np = action.squeeze(0).cpu().numpy()
        next_obs, reward, terminated, truncated, info = env.step(action_np)
        done = terminated or truncated

        obs_buf.append(obs)
        action_buf.append(action_np)
        raw_action_buf.append(raw_action.squeeze(0).cpu().numpy())
        log_prob_buf.append(float(log_prob.item()))
        reward_buf.append(float(reward))
        done_buf.append(float(done))
        value_buf.append(float(value.item()))

        episode_return += float(reward)
        obs = next_obs
        if done:
            episodes.append((episode_return, bool(info.get("success", False))))
            episode_return = 0.0
            obs = env.reset()

    with torch.no_grad():
        last_value = model.distribution(
            torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        )[1].item()

    advantages, returns = generalized_advantage_estimate(
        rewards=np.asarray(reward_buf, dtype=np.float32),
        dones=np.asarray(done_buf, dtype=np.float32),
        values=np.asarray(value_buf, dtype=np.float32),
        last_value=float(last_value),
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
    )

    return {
        "obs": np.asarray(obs_buf, dtype=np.float32),
        "actions": np.asarray(action_buf, dtype=np.float32),
        "raw_actions": np.asarray(raw_action_buf, dtype=np.float32),
        "log_probs": np.asarray(log_prob_buf, dtype=np.float32),
        "values": np.asarray(value_buf, dtype=np.float32),
        "rewards": np.asarray(reward_buf, dtype=np.float32),
        "dones": np.asarray(done_buf, dtype=np.float32),
        "advantages": advantages,
        "returns": returns,
        "episodes": episodes,
        "last_obs": obs,
        "episode_return": episode_return,
    }


def generalized_advantage_estimate(rewards: np.ndarray, dones: np.ndarray,
                                   values: np.ndarray, last_value: float,
                                   gamma: float, gae_lambda: float) -> tuple[np.ndarray, np.ndarray]:
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_nonterminal = 1.0 - dones[t]
            next_value = last_value
        else:
            next_nonterminal = 1.0 - dones[t]
            next_value = values[t + 1]
        delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns.astype(np.float32)


def ppo_update(model: ActorCritic, optimizer: torch.optim.Optimizer,
               rollout: dict, args: argparse.Namespace, device: torch.device) -> dict:
    obs = torch.as_tensor(rollout["obs"], dtype=torch.float32, device=device)
    actions = torch.as_tensor(rollout["actions"], dtype=torch.float32, device=device)
    raw_actions = torch.as_tensor(rollout["raw_actions"], dtype=torch.float32, device=device)
    old_log_probs = torch.as_tensor(rollout["log_probs"], dtype=torch.float32, device=device)
    returns = torch.as_tensor(rollout["returns"], dtype=torch.float32, device=device)
    advantages = torch.as_tensor(rollout["advantages"], dtype=torch.float32, device=device)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1.0e-8)

    batch_size = obs.shape[0]
    indices = np.arange(batch_size)
    last_stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

    for _ in range(args.epochs):
        np.random.shuffle(indices)
        for start in range(0, batch_size, args.minibatch_size):
            mb = indices[start:start + args.minibatch_size]
            dist, values = model.distribution(obs[mb])
            log_probs = tanh_normal_log_prob(dist, raw_actions[mb], actions[mb])
            ratios = (log_probs - old_log_probs[mb]).exp()

            unclipped = ratios * advantages[mb]
            clipped = torch.clamp(ratios, 1.0 - args.clip_ratio, 1.0 + args.clip_ratio) * advantages[mb]
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = F.mse_loss(values, returns[mb])
            entropy = dist.entropy().sum(dim=-1).mean()
            loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()

            last_stats = {
                "policy_loss": float(policy_loss.item()),
                "value_loss": float(value_loss.item()),
                "entropy": float(entropy.item()),
            }

    return last_stats


def save_policy(path: Path, model: ActorCritic, env: VGC10PickEnv,
                args: argparse.Namespace, update: int, total_steps: int,
                mean_return: float, success_rate: float):
    save_checkpoint(
        path,
        model,
        {
            "obs_dim": env.observation_dim,
            "action_dim": env.action_dim,
            "hidden": args.hidden,
            "update": update,
            "total_steps": total_steps,
            "mean_return50": mean_return,
            "success_rate50": success_rate,
            "env_config": env.config.to_jsonable(),
            "train_args": args_to_jsonable(args),
        },
    )


def existing_best_success_rate(run_dir: Path) -> float | None:
    path = run_dir / "best_policy.pt"
    if not path.is_file():
        return None
    try:
        checkpoint = torch.load(path, map_location="cpu")
    except Exception:
        return None
    if not isinstance(checkpoint, dict) or "success_rate50" not in checkpoint:
        return None
    return float(checkpoint["success_rate50"])


def args_to_jsonable(args: argparse.Namespace) -> dict:
    data = vars(args).copy()
    for key, value in list(data.items()):
        if isinstance(value, Path):
            data[key] = str(value)
    return data


def clamp_policy_std(model: ActorCritic, args: argparse.Namespace):
    min_std = max(float(args.min_exploration_std), 1.0e-4)
    max_std = max(float(args.exploration_std), min_std)
    with torch.no_grad():
        model.log_std.clamp_(min=float(np.log(min_std)), max=float(np.log(max_std)))


def resolve_device(args: argparse.Namespace) -> torch.device:
    if args.cpu:
        requested = "cpu"
    elif args.gpu:
        requested = f"cuda:{args.cuda_index}"
    elif args.device:
        requested = args.device
    else:
        requested = "cpu"

    requested = requested.lower()
    if requested == "auto":
        requested = f"cuda:{args.cuda_index}" if cuda_available() else "cpu"

    if requested.startswith("cuda"):
        if not cuda_available():
            raise SystemExit(
                "CUDA/GPU was requested, but this Torch install cannot use CUDA. "
                "Check your NVIDIA driver/CUDA-compatible PyTorch install, or run with --cpu."
            )
        try:
            device = torch.device(requested)
            torch.empty(1, device=device)
            print(f"using GPU: {torch.cuda.get_device_name(device)} ({device})", flush=True)
            return device
        except Exception as exc:
            raise SystemExit(f"CUDA/GPU was requested but failed to initialize: {exc}") from exc

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    device = torch.device(requested)
    print(f"using device: {device}", flush=True)
    return device


def cuda_available() -> bool:
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


if __name__ == "__main__":
    main()

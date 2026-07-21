"""Train a PPO policy for VGC10 suction picking in PyBullet."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from RL.ppo import (
    ActorCritic,
    latest_policy_path,
    load_checkpoint,
    save_checkpoint,
    set_seed,
    tanh_normal_log_prob,
)
from RL.vgc10_pick_env import VGC10PickEnv, VGC10PickEnvConfig
from sim_cell.config import ALL_SHAPES


METRIC_FIELDS = [
    "update",
    "steps",
    "return50",
    "success50",
    "policy_loss",
    "value_loss",
    "entropy",
    "best_success50",
    "best_return50",
]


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
    parser.add_argument("--entropy-coef", type=float, default=0.002)
    parser.add_argument("--value-coef", type=float, default=0.50)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--initial-log-std", type=float, default=-1.20,
                        help="initial policy log standard deviation before warm start")
    parser.add_argument("--bc-log-std", type=float, default=-1.60,
                        help="policy log standard deviation after behavior cloning")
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
    parser.add_argument("--fresh-start", action="store_true",
                        help="ignore existing policies and start a new model")
    parser.add_argument("--warm-start-steps", type=int, default=2048,
                        help="scripted suction demonstrations before PPO")
    parser.add_argument("--warm-start-epochs", type=int, default=10)
    parser.add_argument("--gui", dest="gui", action="store_true", default=False,
                        help="show the PyBullet GUI while training")
    parser.add_argument("--headless", dest="gui", action="store_false",
                        help="train without the PyBullet GUI (default)")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--save-every-updates", type=int, default=5)
    parser.add_argument("--success-stop", type=float, default=0.95,
                        help="stop once success50 stays at or above this value; set >1 to disable")
    parser.add_argument("--success-stop-updates", type=int, default=5,
                        help="number of consecutive high-success updates before stopping")
    parser.add_argument("--success-stop-min-updates", type=int, default=20,
                        help="minimum PPO updates before success-stop can trigger")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args)
    resume_path = None if args.fresh_start else (args.checkpoint or latest_policy_path())

    obs_dim = VGC10PickEnv.observation_dim
    action_dim = VGC10PickEnv.action_dim
    model = ActorCritic(
        obs_dim,
        action_dim,
        hidden=args.hidden,
        initial_log_std=args.initial_log_std,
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
    # Create the optimizer before starting the PyBullet GUI. In this Torch
    # build, Adam imports Torch Dynamo/Triton lazily; doing that after PyBullet
    # starts GUI threads can segfault inside native extension loading.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    env_cfg = VGC10PickEnvConfig(
        gui=args.gui,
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
    metrics_path = run_dir / "metrics.csv"
    log_path = run_dir / "train.log"
    dashboard_path = run_dir / "dashboard.html"
    reset_metrics = loaded_checkpoint is None
    init_metrics_file(metrics_path, reset=reset_metrics)
    metric_rows = [] if reset_metrics else load_metrics(metrics_path)
    write_dashboard(dashboard_path, metric_rows, run_dir, metrics_path, log_path)
    emit(f"train log: {log_path}", log_path)
    emit(f"metrics csv: {metrics_path}", log_path)
    emit(f"dashboard: {dashboard_path}", log_path)

    obs = env.reset(args.seed)
    if args.warm_start_steps > 0:
        obs = behavior_clone_from_expert(env, model, optimizer, args, device, log_path)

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
    best_success_rate = (
        float(loaded_checkpoint.get("best_success_rate50", loaded_checkpoint.get("success_rate50", -1.0)))
        if loaded_checkpoint else -1.0
    )
    best_return = (
        float(loaded_checkpoint.get("best_mean_return50", loaded_checkpoint.get("mean_return50", float("-inf"))))
        if loaded_checkpoint else float("-inf")
    )
    rollout_episode_return = 0.0
    total_steps = int(loaded_checkpoint.get("total_steps", 0)) if loaded_checkpoint else 0
    update_index = int(loaded_checkpoint.get("update", 0)) if loaded_checkpoint else 0
    target_steps = total_steps + args.timesteps
    success_stop_streak = 0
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
            mean_return = float(np.mean(episode_returns)) if episode_returns else 0.0
            success_rate = float(np.mean(episode_successes)) if episode_successes else 0.0
            current_return = mean_return
            update_line = (
                f"update {update_index:04d}  steps {total_steps:7d}  "
                f"return50 {mean_return:7.2f}  success50 {success_rate:5.2f}  "
                f"policy {stats['policy_loss']:+.4f}  value {stats['value_loss']:.4f}  "
                f"entropy {stats['entropy']:.3f}"
            )
            emit(update_line, log_path)

            if episode_successes and (
                success_rate > best_success_rate
                or (np.isclose(success_rate, best_success_rate) and mean_return > best_return)
            ):
                best_success_rate = success_rate
                best_return = mean_return
                best_policy_path = run_dir / "best_policy.pt"
                save_policy(
                    best_policy_path,
                    model,
                    env,
                    args,
                    update_index,
                    total_steps,
                    current_return,
                    success_rate,
                    best_success_rate=best_success_rate,
                    best_mean_return=best_return,
                )
                emit(
                    f"saved best policy: {best_policy_path}  "
                    f"success50 {best_success_rate:.2f}  return50 {best_return:.2f}",
                    log_path,
                )

            metric_row = {
                "update": update_index,
                "steps": total_steps,
                "return50": mean_return,
                "success50": success_rate,
                "policy_loss": stats["policy_loss"],
                "value_loss": stats["value_loss"],
                "entropy": stats["entropy"],
                "best_success50": best_success_rate if best_success_rate >= 0.0 else "",
                "best_return50": best_return if np.isfinite(best_return) else "",
            }
            append_metrics(metrics_path, metric_row)
            metric_rows.append(metric_row)
            write_dashboard(dashboard_path, metric_rows, run_dir, metrics_path, log_path)

            if (
                args.success_stop <= 1.0
                and args.success_stop_updates > 0
                and update_index >= args.success_stop_min_updates
                and success_rate >= args.success_stop
            ):
                success_stop_streak += 1
            else:
                success_stop_streak = 0

            if success_stop_streak >= args.success_stop_updates:
                emit(
                    f"early stop: success50 stayed >= {args.success_stop:.2f} "
                    f"for {success_stop_streak} updates",
                    log_path,
                )
                break

            if update_index % args.save_every_updates == 0:
                save_policy(
                    run_dir / "policy.pt",
                    model,
                    env,
                    args,
                    update_index,
                    total_steps,
                    current_return,
                    success_rate,
                    best_success_rate=best_success_rate,
                    best_mean_return=best_return,
                )

        save_policy(
            run_dir / "policy.pt",
            model,
            env,
            args,
            update_index,
            total_steps,
            current_return,
            float(np.mean(episode_successes)) if episode_successes else 0.0,
            best_success_rate=best_success_rate,
            best_mean_return=best_return,
        )
        emit(f"saved policy: {run_dir / 'policy.pt'}", log_path)
        finished = True
    except KeyboardInterrupt:
        emit("\ntraining interrupted", log_path)
    finally:
        if finished and env.config.gui:
            hold_gui_open(env)
        env.close()


def behavior_clone_from_expert(env: VGC10PickEnv, model: ActorCritic,
                               optimizer: torch.optim.Optimizer,
                               args: argparse.Namespace,
                               device: torch.device,
                               log_path: Path | None = None) -> np.ndarray:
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
        emit(
            "warm start: no successful scripted suction episodes were collected; "
            "skipping behavior cloning",
            log_path,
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
            last_loss = float(loss.item())

    with torch.no_grad():
        model.log_std.fill_(float(args.bc_log_std))

    success_rate = successes / max(episodes, 1)
    emit(
        f"warm start: {len(observations)} successful expert steps  "
        f"episodes {episodes}  success {success_rate:.2f}  "
        f"bc_loss {last_loss:.4f}  log_std {float(model.log_std.mean().item()):.2f}",
        log_path,
    )
    return env.reset()


def hold_gui_open(env: VGC10PickEnv):
    print("training finished. PyBullet GUI will stay open; close the window or press Ctrl+C to exit.")
    try:
        while env.env.world.connected():
            env.env.step()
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



def emit(message: str, log_path: Path | None = None):
    print(message, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(message + "\n")


def init_metrics_file(path: Path, reset: bool = False):
    if reset or not path.exists() or path.stat().st_size == 0:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
            writer.writeheader()


def append_metrics(path: Path, row: dict):
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        writer.writerow({key: row.get(key, "") for key in METRIC_FIELDS})


def load_metrics(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            parsed = {}
            for key in METRIC_FIELDS:
                value = row.get(key, "")
                if value == "":
                    parsed[key] = ""
                    continue
                try:
                    parsed[key] = int(value) if key in ("update", "steps") else float(value)
                except ValueError:
                    parsed[key] = value
            rows.append(parsed)
    return rows


def write_dashboard(path: Path, rows: list[dict], run_dir: Path,
                    metrics_path: Path, log_path: Path):
    html = DASHBOARD_TEMPLATE
    html = html.replace("__DATA__", json.dumps(rows))
    html = html.replace("__RUN_DIR__", str(run_dir))
    html = html.replace("__METRICS_PATH__", str(metrics_path))
    html = html.replace("__LOG_PATH__", str(log_path))
    html = html.replace("__UPDATED__", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    path.write_text(html, encoding="utf-8")


DASHBOARD_TEMPLATE = """<!doctype html>
<html lang=\"en\">
<head>
<meta charset=\"utf-8\">
<meta http-equiv=\"refresh\" content=\"5\">
<title>VGC10 PPO Training Dashboard</title>
<style>
body { font-family: system-ui, -apple-system, Segoe UI, sans-serif; margin: 24px; color: #17202a; background: #f7f8fa; }
h1 { margin: 0 0 6px; font-size: 24px; }
.meta { color: #5d6d7e; font-size: 13px; margin-bottom: 18px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 18px; }
.card { background: white; border: 1px solid #dfe6ee; border-radius: 8px; padding: 12px; }
.label { color: #6b7b8c; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
.value { font-size: 24px; font-weight: 700; margin-top: 4px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 12px; }
.panel { background: white; border: 1px solid #dfe6ee; border-radius: 8px; padding: 12px; }
.panel h2 { font-size: 15px; margin: 0 0 8px; }
canvas { width: 100%; height: 180px; display: block; }
table { width: 100%; border-collapse: collapse; font-size: 13px; background: white; }
th, td { text-align: right; padding: 6px 8px; border-bottom: 1px solid #edf1f5; }
th:first-child, td:first-child { text-align: left; }
.paths { margin-top: 16px; font-size: 13px; color: #405264; }
code { background: #eef2f6; padding: 2px 4px; border-radius: 4px; }
</style>
</head>
<body>
<h1>VGC10 PPO Training</h1>
<div class=\"meta\">Run: <code>__RUN_DIR__</code> | updated __UPDATED__ | auto-refresh 5s</div>
<div class=\"cards\">
  <div class=\"card\"><div class=\"label\">Update</div><div id=\"update\" class=\"value\">-</div></div>
  <div class=\"card\"><div class=\"label\">Steps</div><div id=\"steps\" class=\"value\">-</div></div>
  <div class=\"card\"><div class=\"label\">Success50</div><div id=\"success50\" class=\"value\">-</div></div>
  <div class=\"card\"><div class=\"label\">Return50</div><div id=\"return50\" class=\"value\">-</div></div>
  <div class=\"card\"><div class=\"label\">Best Success</div><div id=\"best\" class=\"value\">-</div></div>
</div>
<div class=\"grid\">
  <div class=\"panel\"><h2>Success50</h2><canvas id=\"chart_success\" width=\"720\" height=\"180\"></canvas></div>
  <div class=\"panel\"><h2>Return50</h2><canvas id=\"chart_return\" width=\"720\" height=\"180\"></canvas></div>
  <div class=\"panel\"><h2>Value Loss</h2><canvas id=\"chart_value\" width=\"720\" height=\"180\"></canvas></div>
  <div class=\"panel\"><h2>Entropy</h2><canvas id=\"chart_entropy\" width=\"720\" height=\"180\"></canvas></div>
</div>
<div class=\"panel\" style=\"margin-top:12px\">
<h2>Recent Updates</h2>
<table><thead><tr><th>update</th><th>steps</th><th>success50</th><th>return50</th><th>value</th><th>entropy</th></tr></thead><tbody id=\"recent\"></tbody></table>
</div>
<div class=\"paths\">Metrics: <code>__METRICS_PATH__</code><br>Log: <code>__LOG_PATH__</code></div>
<script>
const data = __DATA__;
const latest = data.length ? data[data.length - 1] : {};
const fmt = (v, d=2) => (v === undefined || v === \"\" || Number.isNaN(Number(v))) ? \"-\" : Number(v).toFixed(d);
document.getElementById(\"update\").textContent = latest.update ?? \"-\";
document.getElementById(\"steps\").textContent = latest.steps ?? \"-\";
document.getElementById(\"success50\").textContent = fmt(latest.success50, 2);
document.getElementById(\"return50\").textContent = fmt(latest.return50, 1);
document.getElementById(\"best\").textContent = fmt(latest.best_success50, 2);
function draw(canvasId, key, color, fixedMin=null, fixedMax=null) {
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext(\"2d\");
  const w = canvas.width, h = canvas.height, p = 24;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = \"#d8e0e8\"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(p, h-p); ctx.lineTo(w-p, h-p); ctx.lineTo(w-p, p); ctx.stroke();
  const vals = data.map(r => Number(r[key])).filter(v => Number.isFinite(v));
  if (vals.length < 2) return;
  let min = fixedMin ?? Math.min(...vals);
  let max = fixedMax ?? Math.max(...vals);
  if (min === max) { min -= 1; max += 1; }
  ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
  data.forEach((r, i) => {
    const v = Number(r[key]); if (!Number.isFinite(v)) return;
    const x = p + (w - 2*p) * (i / Math.max(1, data.length - 1));
    const y = h - p - (h - 2*p) * ((v - min) / (max - min));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = \"#536271\"; ctx.font = \"12px system-ui\";
  ctx.fillText(max.toFixed(2), p, 14); ctx.fillText(min.toFixed(2), p, h-6);
}
draw(\"chart_success\", \"success50\", \"#138a5b\", 0, 1);
draw(\"chart_return\", \"return50\", \"#2454a6\");
draw(\"chart_value\", \"value_loss\", \"#a65f24\");
draw(\"chart_entropy\", \"entropy\", \"#6d4aa8\");
document.getElementById(\"recent\").innerHTML = data.slice(-20).reverse().map(r =>
  `<tr><td>${r.update}</td><td>${r.steps}</td><td>${fmt(r.success50,2)}</td><td>${fmt(r.return50,1)}</td><td>${fmt(r.value_loss,1)}</td><td>${fmt(r.entropy,3)}</td></tr>`
).join(\"\");
</script>
</body>
</html>
"""

def save_policy(path: Path, model: ActorCritic, env: VGC10PickEnv,
                args: argparse.Namespace, update: int, total_steps: int,
                mean_return: float, success_rate: float,
                best_success_rate: float | None = None,
                best_mean_return: float | None = None):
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
            "best_mean_return50": best_mean_return,
            "best_success_rate50": best_success_rate,
            "env_config": env.config.to_jsonable(),
            "train_args": args_to_jsonable(args),
        },
    )


def args_to_jsonable(args: argparse.Namespace) -> dict:
    data = vars(args).copy()
    for key, value in list(data.items()):
        if isinstance(value, Path):
            data[key] = str(value)
    return data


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

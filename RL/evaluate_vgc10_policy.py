"""Evaluate a trained VGC10 PPO policy in PyBullet."""

from __future__ import annotations

import argparse
import os
import sys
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

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from RL.ppo import latest_best_policy_path, latest_policy_path, load_checkpoint
from RL.vgc10_pick_env import VGC10PickEnv, VGC10PickEnvConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="defaults to newest RL/runs/**/policy.pt")
    parser.add_argument("--best", action="store_true",
                        help="load newest RL/runs/**/best_policy.pt instead of newest policy.pt")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--stochastic", action="store_true",
                        help="sample from the policy instead of using the mean action")
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--gpu", action="store_true",
                              help="evaluate on CUDA GPU, equivalent to --device cuda:<cuda-index>")
    device_group.add_argument("--cpu", action="store_true",
                              help="evaluate on CPU")
    parser.add_argument("--cuda-index", type=int, default=0,
                        help="CUDA device index used with --gpu")
    parser.add_argument("--device", default=None,
                        help="explicit torch device: cpu, cuda, cuda:0, or auto")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--shape", default=None,
                        help="override checkpoint shape, e.g. luggage or random")
    return parser.parse_args()


def main():
    args = parse_args()
    device = resolve_device(args)
    checkpoint_path = args.checkpoint or (latest_best_policy_path() if args.best else latest_policy_path())
    if checkpoint_path is None:
        name = "best_policy.pt" if args.best else "policy.pt"
        raise SystemExit(f"no {name} found under RL/runs. Train first with `python RL/train_vgc10_ppo.py`.")
    print(f"loading policy: {checkpoint_path}")
    model, checkpoint = load_checkpoint(checkpoint_path, device=device)

    env_config = dict(checkpoint.get("env_config", {}))
    defaults = VGC10PickEnvConfig()
    if int(checkpoint.get("obs_dim", 0)) == 35:
        if "include_tool_tilt_observation" not in env_config:
            env_config["include_tool_tilt_observation"] = False
        if "expert_residual_control" not in env_config:
            env_config["expert_residual_control"] = False
    if float(env_config.get("success_lift_clearance", 0.0)) < defaults.success_lift_clearance:
        env_config["success_lift_clearance"] = defaults.success_lift_clearance
    env_config.setdefault("success_stable_steps", defaults.success_stable_steps)
    env_config.setdefault("lift_settle_seconds", defaults.lift_settle_seconds)
    env_config["gui"] = True
    env_config["seed"] = args.seed
    if args.shape is not None:
        env_config["shape"] = args.shape
    env = VGC10PickEnv(VGC10PickEnvConfig(**_known_env_config(env_config)))

    successes = 0
    returns = []
    finished = False
    try:
        for episode in range(1, args.episodes + 1):
            obs = env.reset(args.seed + episode)
            done = False
            total_reward = 0.0
            final_info = {}
            while not done:
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    if args.stochastic:
                        action = model.sample(obs_tensor)[0]
                    else:
                        action = model.act_deterministic(obs_tensor)[0]
                obs, reward, terminated, truncated, final_info = env.step(action.squeeze(0).cpu().numpy())
                total_reward += float(reward)
                done = terminated or truncated
            success = bool(final_info.get("success", False))
            successes += int(success)
            returns.append(total_reward)
            print(
                f"episode {episode:03d}: {'SUCCESS' if success else 'FAILED'}  "
                f"reason {final_info.get('done_reason', '-')}  "
                f"return {total_reward:.2f}  holding {final_info.get('holding')}  "
                f"lifted {final_info.get('lifted')}  "
                f"clearance {final_info.get('lift_clearance', np.nan):.3f}  "
                f"stable {final_info.get('stable_lift_steps', 0)}/{final_info.get('required_stable_lift_steps', '-')}  "
                f"xy_error {final_info.get('xy_error', np.nan):.3f}  "
                f"z_error {final_info.get('z_error', np.nan):.3f}  "
                f"phase {final_info.get('expert_phase', '-')}"
            )
        finished = True
    except KeyboardInterrupt:
        print("\nevaluation interrupted")
    finally:
        if finished:
            hold_gui_open(env)
        close_env(env)

    print(
        f"successes: {successes}/{args.episodes}  "
        f"mean_return: {float(np.mean(returns)) if returns else 0.0:.2f}"
    )


def hold_gui_open(env: VGC10PickEnv):
    print("evaluation finished. PyBullet GUI will stay open; close the window or press Ctrl+C to exit.")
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


def _known_env_config(config: dict) -> dict:
    allowed = set(VGC10PickEnvConfig.__dataclass_fields__.keys())
    return {k: v for k, v in config.items() if k in allowed}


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

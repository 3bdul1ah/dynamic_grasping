# VGC10 RL Picking POC

This folder trains a small PPO policy against the existing PyBullet Doosan M1013
and VGC10 suction-gripper simulation.

PyBullet provides the physics and suction outcome. The policy is a PyTorch PPO
actor-critic that controls task-space TCP deltas, yaw deltas, and when to turn
the VGC10 vacuum on.

Gym/Gymnasium is not required. `VGC10PickEnv` is a small local environment with
the same reset/step shape, but it does not import Gym.

## Train

```bash
cd /home/abdullah/sim_env
python RL/train_vgc10_ppo.py --timesteps 20000 --device cpu
```

Use GPU training when CUDA is available:

```bash
python RL/train_vgc10_ppo.py --gpu --timesteps 20000
python RL/train_vgc10_ppo.py --gpu --cuda-index 1 --timesteps 20000
python RL/train_vgc10_ppo.py --device auto --timesteps 20000
```

Use CPU explicitly with:

```bash
python RL/train_vgc10_ppo.py --cpu --timesteps 20000
```

If `--gpu` is requested but CUDA cannot initialize, the trainer exits with a
clear driver/PyTorch message instead of starting a broken run.

Training always opens the PyBullet GUI. By default it resumes the newest
`RL/runs/**/policy.pt` if one exists. If no policy exists, it creates a new run.
Before PPO updates, the trainer runs scripted suction warm-start steps so the
policy sees successful center, descend, vacuum, and lift behavior. When training
finishes, the PyBullet window stays open until you close it or press Ctrl+C.
Warm-start uses the same VGC10 suction timing as `scripts/follow_and_pick.py`
and only behavior-clones successful scripted episodes.
After warm-start, PPO now starts with low action noise; early training logs
should show entropy near `0.1-0.3`, not around `4-5`.

The trainer writes `policy.pt` every update as the latest checkpoint. It also
writes `best_policy.pt` whenever `success50` improves, so early good policies
are not lost if later PPO updates drift. To resume from that best checkpoint:

```bash
python RL/train_vgc10_ppo.py --best --timesteps 20000 --device cpu
```

Default training is randomized: mixed luggage/primitive objects, randomized
object size, mass, friction, yaw, spawn location, and conveyor speed. Use
`--fixed-speed` or `--no-domain-randomization` only when debugging a controlled
case.

The GUI uses PyBullet's normal renderer and shadows by default. If a local
graphics driver crashes, rerun with `SIM_ENV_SAFE_GUI=1` to force software
OpenGL2.

The default task mixes luggage and primitive objects. To debug a simpler fixed
case:

```bash
python RL/train_vgc10_ppo.py --shape luggage --fixed-speed --no-domain-randomization --timesteps 20000
```

Recommended two-phase curriculum on CPU:

```bash
# Phase 1: learn stable suction first on an easy fixed case.
python RL/train_vgc10_ppo.py --fresh-start --shape luggage --fixed-speed --no-domain-randomization --timesteps 12000 --device cpu

# Phase 2: continue from the best easy policy, then add random objects/speeds.
python RL/train_vgc10_ppo.py --best --shape random --timesteps 50000 --device cpu
```

Recommended two-phase curriculum on GPU:

```bash
# Phase 1: learn stable suction first on an easy fixed case.
python RL/train_vgc10_ppo.py --fresh-start --shape luggage --fixed-speed --no-domain-randomization --timesteps 12000 --gpu

# Phase 2: continue from the best easy policy, then add random objects/speeds.
python RL/train_vgc10_ppo.py --best --shape random --timesteps 50000 --gpu
```

Use `--fresh-start` only for Phase 1. Do not use it for Phase 2, because Phase 2
should continue from the policy that already learned suction.

Checkpoints are saved to:

```text
RL/runs/vgc10_ppo_<timestamp>/policy.pt
RL/runs/vgc10_ppo_<timestamp>/best_policy.pt
```

## Evaluate

```bash
python RL/evaluate_vgc10_policy.py --episodes 5
python RL/evaluate_vgc10_policy.py --checkpoint RL/runs/<run>/policy.pt --episodes 3
python RL/evaluate_vgc10_policy.py --best --episodes 5
python RL/evaluate_vgc10_policy.py --gpu --episodes 5
```

Evaluation always opens the PyBullet GUI. Without `--checkpoint`, it loads the
newest `policy.pt` under `RL/runs/`. Use `--best` to load the newest
`best_policy.pt`. When evaluation finishes, the PyBullet window stays open
until you close it or press Ctrl+C.

## RL Interface

Observation is normalized robot/object state: object-to-TCP offset, object
velocity, object yaw, current TCP pose, belt speed, suction state, hold state,
episode progress, and object height.

Action is five continuous values in `[-1, 1]`:

```text
[tcp_dx, tcp_dy, tcp_dz, yaw_delta, suction_gate]
```

Positive `suction_gate` activates the VGC10 vacuum for the remainder of the
episode. The environment reports success only when PyBullet says the VGC10 is
holding the object and the object has been lifted above the belt.

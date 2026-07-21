# VGC10 RL Picking POC

This folder trains a small PPO policy against the existing PyBullet Doosan M1013
and VGC10 suction-gripper simulation.

PyBullet provides the physics and suction outcome. The policy is a PyTorch PPO
actor-critic that predicts bounded Doosan joint residuals and when to turn the
VGC10 vacuum on.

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

Training is headless by default. Pass `--gui` only when you want to watch the
run in PyBullet. By default it resumes the newest `RL/runs/**/policy.pt` if one
exists. If no policy exists, it creates a new run. Before PPO updates, the
trainer runs scripted suction warm-start steps so the policy sees successful
center, descend, vacuum, and lift behavior. Warm-start uses the same VGC10
suction timing as `scripts/follow_and_pick.py` and only behavior-clones
successful scripted episodes.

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
python RL/train_vgc10_ppo.py --gpu --fresh-start --shape luggage --fixed-speed --no-domain-randomization --timesteps 300000
```

Checkpoints are saved to:

```text
RL/runs/vgc10_ppo_<timestamp>/policy.pt
```

## Evaluate

```bash
python RL/evaluate_vgc10_policy.py --episodes 5
python RL/evaluate_vgc10_policy.py --checkpoint RL/runs/<run>/policy.pt --episodes 3
python RL/evaluate_vgc10_policy.py --gpu --episodes 5
```

Evaluation always opens the PyBullet GUI. Without `--checkpoint`, it loads the
newest `policy.pt` under `RL/runs/`. When evaluation finishes, the PyBullet
window stays open until you close it or press Ctrl+C.

## RL Interface

The policy input is a normalized observation vector `s_t` with 37 values:

```text
robot state:   q1..q6, qdot1..qdot6, TCP position, tool yaw, tool tilt
object state:  object-to-TCP offset, object position, velocity, yaw, height
belt/task:     conveyor speed, suction state, holding state, episode progress
```

Older checkpoints trained before the tool-tilt inputs used 35 values. The
evaluator keeps that compatibility when loading those checkpoints.

The actor output is a 7-value continuous action `a_t` in `[-1, 1]`:

```text
[residual Delta q1, residual Delta q2, ..., residual Delta q6, suction_gate]
```

The first six values are small joint corrections around the scripted top-down
expert target. The environment converts them into the commanded joint target:

```text
q_expert = IK(expert top-down TCP target)
q_target = q_expert + 0.025 * [residual Delta q1 ... residual Delta q6]
```

This keeps the learned policy on the same top-down motion family as the expert
while still letting PPO adjust the joints. Older 35-input checkpoints used the
old direct command `q_target = q_current + 0.08 * Delta q`.

Positive `suction_gate` activates the VGC10 vacuum for the remainder of the
episode. The critic also outputs one scalar value estimate `V(s_t)` for PPO
training only; it is not sent to the robot.

## Policy Architecture

```mermaid
flowchart LR
    S["Input s_t<br/>37 values<br/><br/>robot state<br/>object state<br/>belt/task state"]
    P["PPO Actor-Critic<br/>MLP hidden: 128, 128"]
    A["Actor output a_t<br/>7 values<br/><br/>residual Delta q1..Delta q6<br/>suction gate"]
    Q["Robot command<br/>q_expert = top-down IK<br/>q_target = q_expert + 0.025 residual Delta q"]
    V["Critic output<br/>V(s_t)<br/>1 value"]

    S --> P
    P --> A
    A --> Q
    P --> V
```

The environment terminates successfully only when PyBullet says the VGC10 is
holding the object and the object bottom has cleared the conveyor belt by a real
margin: default `0.10 m` clearance for `3` consecutive policy steps. Missed or
drifting objects are penalized, then time out as failures. Evaluation prints the
final reason, for example `grasp_lifted`, `holding_not_lifted`,
`suction_no_hold`, or `object_out_of_window`, plus the measured clearance and
stable-lift step count.

## Relation To `RL/REF`

`RL/REF/dynamic-grasping` is a structured dynamic-grasping pipeline: predict
object motion, select a reachable/motion-aware grasp, move to pre-grasp, execute
grip, then lift and evaluate the full trial. This local PPO setup keeps that
structure in a smaller form: the scripted top-down IK controller supplies the
pre-grasp/grasp/lift motion, and PPO only learns small residual joint
corrections plus suction timing. This avoids unnecessary free joint control that
can tilt the wrist or exploit shaped rewards without a real lift.

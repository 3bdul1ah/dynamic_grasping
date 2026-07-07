# M1013 Conveyor Pick Sim

PyBullet conveyor picking simulator for the Doosan M1013. It models a moving
conveyor workcell with realistic contact, motion limits, suction behavior, and
scripted pick execution. Reinforcement-learning experiments live under `RL/`
and train directly against the PyBullet environment.

The simulator supports a Robotiq 2F-140 finger gripper and an OnRobot VGC10
suction gripper. The picker uses PyBullet object state for tracking. The wrist
camera is shown only as a GUI preview and is not used for picking, depth,
training, logging, or control.

## Showcase

<table>
  <tr>
    <td>
      <strong>Workcell overview</strong><br>
      <img src="docs/cell_overview.png" alt="Doosan M1013 conveyor workcell">
    </td>
    <td>
      <strong>Object family lineup</strong><br>
      <img src="docs/object_shapes.png" alt="Simulator object shapes">
    </td>
  </tr>
  <tr>
    <td>
      <strong>Robotiq 2F-140 grasp</strong><br>
      <img src="docs/robotiq_2f140_grasp.png" alt="Robotiq 2F-140 grasping a box">
    </td>
    <td>
      <strong>Robotiq 2F-140 lift</strong><br>
      <img src="docs/robotiq_2f140_lift.png" alt="Robotiq 2F-140 lifting a box">
    </td>
  </tr>
  <tr>
    <td>
      <strong>VGC10 luggage seal</strong><br>
      <img src="docs/vgc10_luggage_seal.png" alt="VGC10 sealed on luggage">
    </td>
    <td>
      <strong>VGC10 luggage lift</strong><br>
      <img src="docs/vgc10_luggage_lift.png" alt="VGC10 lifting luggage">
    </td>
  </tr>
</table>

## Quick Start

```bash
cd /home/abdullah/sim_env
source /home/abdullah/RoboAgent/dynamic_grasping/sim/bin/activate
python -m pip install -r requirements.txt
python run_sim.py
```

Dependencies are `numpy==2.5.1`, `pybullet==3.2.7`, `pillow==11.3.0`, and
`torch`.

## Run

Start the interactive prompt with:

```bash
python run_sim.py
```

Run a picker or viewer directly with:

```bash
python run_sim.py --mode robotiq_2f140_gripper -n 5
python run_sim.py --mode vgc10_gripper -n 5
python run_sim.py --mode view_cell
```

Common options:

```bash
python run_sim.py --mode vgc10_gripper -n 10 --speed 0.20
python run_sim.py --mode robotiq_2f140_gripper -n 10 --seed 7
python run_sim.py --mode robotiq_2f140_gripper -n 3 --shape long_box
python run_sim.py --mode vgc10_gripper -n 3 --headless
```

Interactive mode always uses the GUI, all primitive shape families, randomized
belt and object values, and the camera preview.

## RL Training

The active learning path is reinforcement learning in `RL/`, where a PPO policy
controls task-space TCP deltas, yaw deltas, and the VGC10 suction gate directly
in PyBullet.

Train a VGC10 PPO policy:

```bash
python RL/train_vgc10_ppo.py --timesteps 20000 --device cpu
```

Use GPU training when CUDA is available:

```bash
python RL/train_vgc10_ppo.py --gpu --timesteps 20000
python RL/train_vgc10_ppo.py --gpu --cuda-index 1 --timesteps 20000
python RL/train_vgc10_ppo.py --device auto --timesteps 20000
```

If `--gpu` is requested but CUDA cannot initialize, the trainer exits with a
clear driver/PyTorch message instead of starting a broken run.

Training always opens the PyBullet GUI. If `RL/runs/**/policy.pt` exists, the
trainer resumes the newest policy by default and keeps improving it. New runs
start with scripted suction warm-start steps before PPO updates. When training
finishes, the PyBullet window stays open until you close it or press Ctrl+C.
The trainer saves `policy.pt` every update as the latest checkpoint and
`best_policy.pt` whenever `success50` improves.
By default, RL training randomizes object type, size, mass, friction, yaw,
spawn location, and conveyor speed. Use `--fixed-speed` or
`--no-domain-randomization` only for controlled debugging.

The GUI uses PyBullet's normal renderer and shadows by default. If a local
graphics driver crashes, rerun with `SIM_ENV_SAFE_GUI=1` to force software
OpenGL2.

Recommended two-phase RL curriculum on CPU:

```bash
python RL/train_vgc10_ppo.py --fresh-start --shape luggage --fixed-speed --no-domain-randomization --timesteps 12000 --device cpu
python RL/train_vgc10_ppo.py --best --shape random --timesteps 50000 --device cpu
```

Recommended two-phase RL curriculum on GPU:

```bash
python RL/train_vgc10_ppo.py --fresh-start --shape luggage --fixed-speed --no-domain-randomization --timesteps 12000 --gpu
python RL/train_vgc10_ppo.py --best --shape random --timesteps 50000 --gpu
```

Use `--fresh-start` only for the fixed-speed/easy phase. The randomized phase
should continue from the best saved policy.

Evaluate a saved policy:

```bash
python RL/evaluate_vgc10_policy.py --episodes 5
python RL/evaluate_vgc10_policy.py --checkpoint RL/runs/<run>/policy.pt --episodes 3
python RL/evaluate_vgc10_policy.py --best --episodes 5
```

Evaluation also always opens the PyBullet GUI. Without `--checkpoint`, it loads
the newest `policy.pt` under `RL/runs/`. Use `--best` to load the newest
`best_policy.pt`. When evaluation finishes, the PyBullet window stays open
until you close it or press Ctrl+C.

See `RL/README.md` for the RL observation/action interface and longer training
commands.

## Physics Realism

The sim is tuned so contact, motion, and grasp behavior are useful for scripted
picking and RL experiments.

Correct arm inertia is handled in the URDFs. The Doosan published URDF expressed
link inertial origins in the robot base frame, so link 4's center of mass sat
1.2 m outside the link. Both URDFs were rewritten with FK derived link local
centers of mass and rotated inertia tensors, then checked to keep each center
of mass inside its link.

Joint speed limits come from the URDF velocity limits. The first two joints are
limited to 120 deg/s, joint 3 to 180 deg/s, and joints 4 through 6 to
225 deg/s. Move durations are stretched when needed using those limits plus
`RobotConfig.arm_max_accels`. Arm motors also enforce the URDF velocity caps so
servo IK jumps cannot exceed real joint speeds.

The conveyor uses friction based motion. Objects accelerate toward belt velocity
at `a = mu * g` using each object's own friction coefficient, instead of having
their velocity reset directly. Spawned and dropped objects can slip before they
lock to the belt speed.

The Robotiq linkage keeps the pads parallel. The URDF is an open tree, so the
real hand's four bar parallelogram is closed with point to point constraints at
numerically solved pivot points. Followers are servoed to the measured drive
angle, and `constraint_erp` is set to 0.9 to keep the loop stiff. The pinch
force is set by contact stiffness, and the closing speed is capped at the real
250 mm/s limit.

The VGC10 suction model is simulated per cup. GUI runs are paced to wall clock
time, while headless runs execute as fast as possible.

## Picker Behavior

Every scripted-pick episode starts from robot home with the gripper open. The
picker waits until the live object state enters the reachable belt window,
tracks the object AABB center and top with low pass filtered state, and moves
the TCP with capped approach, tracking, descent, lift, and yaw speeds.

The gripper follows object yaw from PyBullet state. For the Robotiq gripper, the
close width comes from the randomized object grasp width. While the fingers
close, the TCP keeps translating with the belt instead of freezing at first
touch. After a stable hold, the arm hops up 3 cm using `SETTLE_HOP_DZ`, clears
the belt, and then lifts. Lift starts only after suction or finger contact
reports a stable hold. Successful episodes end at robot home with the object
held and the gripper closed.

The shared primitive shape pool contains `box`, `small_box`, `flat_box`,
`long_box`, `wide_box`, `tall_box`, and `cylinder`.

The VGC10 profile also supports `luggage`, which represents belt scale airport
parcels. These are roughly square flat boxes, 90 to 200 mm across, 0.5 to
2.5 kg, and denser than the primitive objects. Half of the random VGC10
episodes spawn luggage through `PROFILE.luggage_share = 0.5` in
`scripts/vgc10_gripper.py`. The other half use the shared primitive pool. The
2F-140 picker does not spawn luggage randomly because it is too wide for the
fingers, but `--shape luggage` can still force it. Wide objects use a yaw aware
lateral clamp so they stay fully on the belt.

## VGC10 Suction Model

Suction is modeled per cup. Cup lip positions are calibrated at startup from the
cup collision meshes. `VGC10Gripper.tip_offset` is about 30 mm below the
`suction` TCP frame, and all picker z targets account for that drop.

A cup seals only when its lip is within plus or minus 4 mm of the object top
surface and its footprint lies on the object. It cannot attach across air gaps.
Objects whose top face can host the full four cup pattern, such as luggage,
attach only after all four cups seal. Smaller tops may attach with a partial
seal.

The seal phase uses `SUCTION_CENTER_LOOKAHEAD`, which is tuned so the cup
pattern lands within plus or minus 8 mm of the object center across belt speeds.
On seal, the vacuum seats the object flush against the cup plane with 2 mm lip
compression. Hold force is 45 N per sealed cup, so four cups provide about
180 N. Partial seals hold proportionally less and can break under heavy or jerky
loads. Robot and object collisions are disabled while held and enabled again on
release.

## Tuning

Per gripper setup is in `scripts/robotiq_2f140_gripper.py` and
`scripts/vgc10_gripper.py`. Tune `ROBOT_CONFIG` for wrist, gripper mount, TCP,
joints, forces, and acceleration limits. Tune `CAMERA_CONFIG` for the visible
D435 and bracket mount. Tune `PROFILE` for gripper behavior values such as hover
offset, squeeze margin, and suction lip clearance.

Shared simulator values are in `sim_cell/config.py`, `sim_cell/objects.py`, and
`scripts/follow_and_pick.py`. These cover belt configuration, physics timestep,
solver values, object randomization, picker speeds, acceleration limits,
tolerances, settle hop, and suction press depth.

RL-specific parameters are in `RL/vgc10_pick_env.py` and
`RL/train_vgc10_ppo.py`.

## Project Layout

The main CLI entrypoint is `run_sim.py`. The shared scripted picker controller
is `scripts/follow_and_pick.py`. The finger and suction profiles are
`scripts/robotiq_2f140_gripper.py` and `scripts/vgc10_gripper.py`. The viewer is
`scripts/view_cell.py`, and the README image renderer is
`scripts/capture_showcase.py`.

The simulator package is in `sim_cell/`. Key modules are `env.py`, `world.py`,
`conveyor.py`, `objects.py`, and `robots/`. URDFs and meshes are stored in
`assets/`. Rendered README images are stored in `docs/`. Reinforcement-learning
code is in `RL/`.

## Current Scope

The picker and RL environment use simulator state, not RGBD perception. The
camera preview is visual only. Normal picker runs write no dataset files. The
current learning path trains PPO policies directly in PyBullet.

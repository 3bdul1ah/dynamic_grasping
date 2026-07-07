# M1013 Conveyor Pick Sim

PyBullet conveyor picking simulator for the Doosan M1013. It is built for
dynamic grasping model training with realistic physics, motion limits, and
automatic episode data collection.

The simulator models one M1013 workcell over a moving conveyor. It supports a
Robotiq 2F-140 finger gripper and an OnRobot VGC10 suction gripper. The picker
uses PyBullet object state for tracking. The wrist camera is shown only as a GUI
preview, and it is not used for picking, depth, training, logging, or control.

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
python run_sim.py --mode vgc10_gripper -n 3 --no-record
python run_sim.py --mode vgc10_gripper -n 3 --data-dir data/experiment_a
```

Interactive mode always uses the GUI, all primitive shape families, randomized
belt and object values, and the camera preview.

## Physics Realism

The sim is tuned so contact, motion, and grasp behavior are useful for training.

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

The VGC10 suction model is simulated per cup, as described below. GUI runs are
paced to wall clock time, while headless runs execute as fast as possible.

## Picker Behavior

Every episode starts from robot home with the gripper open. The picker waits
until the live object state enters the reachable belt window, tracks the object
AABB center and top with low pass filtered state, and moves the TCP with capped
approach, tracking, descent, lift, and yaw speeds.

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

## Data

Picker runs record training data by default. Use `--no-record` to disable
recording.

```bash
python run_sim.py --mode robotiq_2f140_gripper --headless -n 20 --seed 10
python run_sim.py --mode vgc10_gripper --headless -n 20 --seed 10
```

Each run gets its own folder under `data/data_2f140/` or `data/data_vgc10/`.
Use `--data-dir` to override the base folder.

```text
data/data_2f140/run_20260707-132929_seed3/
    run.json        gripper, seed, sample rate, sim timestep
    ep0001.npz      one file per episode
    ep0002.npz
    index.jsonl     one summary line per episode
```

Recording covers only the grasp attempt, from `approach` to the end of `lift`.
Idle waiting and the return home carry are not recorded. The success label still
reflects the full episode, so dropping the object on the way home is marked with
`success: false` and `final_phase: failed_return_home`.

Per episode arrays are sampled at 60 Hz and aligned. They include `t`,
`phase_idx`, `phase_names`, `joint_q`, `joint_qd`, `grip_state`, `holding`,
`tcp_pos`, `tcp_quat`, `obj_pos`, `obj_quat`, `obj_linvel`, and `meta`.
`grip_state` is the 2F-140 pad gap in meters for the finger gripper, or the
sealed cup count for the VGC10. `meta` is a JSON string containing the object
spec, belt speed, spawn data, phase timestamps, and success label.

```python
import json, numpy as np

d = np.load("data/data_2f140/run_20260707-132929_seed3/ep0001.npz")
meta = json.loads(str(d["meta"]))
state = np.hstack([d["joint_q"], d["joint_qd"], d["obj_pos"], d["obj_linvel"]])
```

Recorder implementation lives in `sim_cell/recorder.py` and is hooked into
`scripts/follow_and_pick.py`. Training scripts are not part of this repository
yet. The dataset above is the intended input for them.

## Tuning

Per gripper setup is in `scripts/robotiq_2f140_gripper.py` and
`scripts/vgc10_gripper.py`. Tune `ROBOT_CONFIG` for wrist, gripper mount, TCP,
joints, forces, and acceleration limits. Tune `CAMERA_CONFIG` for the visible
D435 and bracket mount. Tune `PROFILE` for gripper behavior values such as hover
offset, squeeze margin, and suction lip clearance.

Shared simulator values are in `sim_cell/config.py`, `sim_cell/objects.py`, and
`scripts/follow_and_pick.py`. These cover belt configuration, physics timestep,
solver values, object randomization, data folders, picker speeds, acceleration
limits, tolerances, settle hop, and suction press depth.

## Project Layout

The main CLI entrypoint is `run_sim.py`. The shared picker controller is
`scripts/follow_and_pick.py`. The finger and suction profiles are
`scripts/robotiq_2f140_gripper.py` and `scripts/vgc10_gripper.py`. The viewer is
`scripts/view_cell.py`, and the README image renderer is
`scripts/capture_showcase.py`.

The simulator package is in `sim_cell/`. Key modules are `env.py`, `world.py`,
`conveyor.py`, `objects.py`, `recorder.py`, and `robots/`. URDFs and meshes are
stored in `assets/`. Rendered README images are stored in `docs/`.

## Current Scope

The picker uses simulator state, not RGBD perception. The camera preview is
visual only and is not recorded into datasets. Training code is outside this
repository for now. The simulation is deterministic for a fixed seed, subject to
PyBullet and platform level numeric differences.

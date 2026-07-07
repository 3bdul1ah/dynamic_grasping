"""Episode data recorder for dynamic-grasping training datasets.

Each picker run gets its own folder:

    <data_dir>/run_<stamp>_seed<seed>/
        run.json        run-level settings (gripper, seed, rates, ...)
        ep0001.npz      one file per episode
        index.jsonl     one summary line per episode

Recording covers only the grasp attempt: it starts when the robot starts
moving toward the object (`approach`) and stops when the outcome is decided
(end of `lift`, or a failure phase). Home/carry motion is not recorded —
it carries no signal for learning to grasp. The success label still comes
from the full episode (an object dropped on the way home counts as failure).

Per-sample arrays (aligned, `sample_hz`):

    t                sim time, s
    phase_idx        index into `phase_names` (approach/follow/descend/...)
    joint_q, joint_qd    arm joint positions / velocities (6,)
    grip_state       2F-140: pad gap in m; VGC10: sealed-cup count
    holding          stable-hold flag
    tcp_pos, tcp_quat    TCP pose in world
    obj_pos, obj_quat    object pose in world
    obj_linvel       object linear velocity

Episode metadata (object spec/size/mass/friction, belt speed, spawn, phase
timestamps, success, final phase) is a JSON string under `meta`.

Typical loading:

    d = np.load(run_dir / "ep0001.npz")
    meta = json.loads(str(d["meta"]))
    state = np.hstack([d["joint_q"], d["joint_qd"], d["obj_pos"], d["obj_linvel"]])
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pybullet as p

# Sampling begins at this phase (robot starts moving toward the object).
_START_PHASE = "approach"
# Sampling ends when one of these begins (outcome decided; home carry and
# post-pick holds carry no grasp-learning signal).
_STOP_PHASES = ("return_home", "home_holding")


class EpisodeRecorder:
    def __init__(self, output_dir, sample_hz: float = 60.0):
        self.base_dir = Path(output_dir)
        self.sample_hz = float(sample_hz)
        self.run_stamp = time.strftime("%Y%m%d-%H%M%S")
        self.run_dir: Optional[Path] = None
        self.env = None
        self._sampling = False
        self._episode_open = False
        self._body_id: Optional[int] = None
        self._meta = {}
        self._phases = []
        self._phase_names = []
        self._rows = []
        self._next_sample_t = 0.0
        self._episode_index = 0

    # ------------------------------------------------------------- lifecycle

    def attach(self, env):
        self.env = env
        env.step_callbacks.append(self._on_step)

    def start_episode(self, env, profile, episode_index, body_id, spec,
                      spawn_position, seed, domain_randomization):
        if self.run_dir is None:
            self._create_run_dir(profile, seed, env, domain_randomization)
        self._episode_index = int(episode_index)
        self._body_id = int(body_id)
        self._rows = []
        self._phases = []
        self._phase_names = []
        self._episode_open = True
        self._sampling = False
        self._meta = {
            "episode": int(episode_index),
            "object": asdict(spec),
            "spawn_position": [float(v) for v in spawn_position],
            "belt_speed": float(env.conveyor.speed),
            "start_t": float(env.world.t),
        }

    def set_phase(self, phase: str):
        if not self._episode_open or self.env is None:
            return
        if phase == _START_PHASE:
            self._sampling = True
            self._next_sample_t = self.env.world.t
        elif phase in _STOP_PHASES:
            self._sampling = False
        if self._sampling or phase.startswith("failed"):
            if phase not in self._phase_names:
                self._phase_names.append(phase)
            self._phases.append((float(self.env.world.t), phase))
        if phase.startswith("failed"):
            self._sampling = False

    def finish_episode(self, env, success: bool):
        if not self._episode_open:
            return
        self._episode_open = False
        self._sampling = False
        self._meta.update({
            "success": bool(success),
            "final_phase": self._phases[-1][1] if self._phases else None,
            "phases": [[t, name] for t, name in self._phases],
            "num_samples": len(self._rows),
        })
        if not self._rows:
            # Nothing grasp-relevant happened (e.g. object never reachable).
            return
        path = self.run_dir / f"ep{self._episode_index:04d}.npz"
        np.savez_compressed(path, meta=json.dumps(self._meta), **self._stacked_arrays())
        self._append_index(path)
        self._rows = []

    def _create_run_dir(self, profile, seed, env, domain_randomization):
        self.run_dir = self.base_dir / f"run_{self.run_stamp}_seed{int(seed)}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        run_meta = {
            "run": self.run_dir.name,
            "gripper": profile.name,
            "seed": int(seed),
            "domain_randomization": bool(domain_randomization),
            "sample_hz": self.sample_hz,
            "sim_timestep": float(env.world.dt),
            "recorded_span": f"{_START_PHASE} .. before {_STOP_PHASES[0]}",
        }
        with open(self.run_dir / "run.json", "w", encoding="utf-8") as f:
            json.dump(run_meta, f, indent=2)
        print(f"recording episode data to {self.run_dir}")

    # -------------------------------------------------------------- sampling

    def _on_step(self, env):
        if not self._sampling or env.world.t < self._next_sample_t:
            return
        self._next_sample_t += 1.0 / self.sample_hz
        cid = env.world.cid
        box = self._body_id

        obj_pos, obj_quat = p.getBasePositionAndOrientation(box, physicsClientId=cid)
        obj_lin, _ = p.getBaseVelocity(box, physicsClientId=cid)
        tcp_pos, tcp_quat = env.robot.tcp_pose()
        joint_states = p.getJointStates(
            env.robot.body_id, env.robot.arm_joints, physicsClientId=cid,
        )
        gripper = env.gripper
        if hasattr(gripper, "width"):
            grip_state = gripper.width()
        else:
            grip_state = float(getattr(gripper, "_sealed_cups", 0))

        phase = self._phases[-1][1] if self._phases else ""
        self._rows.append({
            "t": float(env.world.t),
            "phase_idx": self._phase_names.index(phase) if phase else -1,
            "joint_q": tuple(s[0] for s in joint_states),
            "joint_qd": tuple(s[1] for s in joint_states),
            "grip_state": float(grip_state),
            "holding": bool(gripper.holding(box)),
            "tcp_pos": tuple(tcp_pos),
            "tcp_quat": tuple(tcp_quat),
            "obj_pos": obj_pos,
            "obj_quat": obj_quat,
            "obj_linvel": obj_lin,
        })

    def _stacked_arrays(self):
        if not self._rows:
            return {"t": np.zeros(0), "phase_names": np.asarray(self._phase_names)}
        arrays = {}
        for key in self._rows[0]:
            arrays[key] = np.asarray([row[key] for row in self._rows])
        arrays["phase_names"] = np.asarray(self._phase_names)
        return arrays

    def _append_index(self, episode_path: Path):
        summary = {
            "file": episode_path.name,
            "episode": self._meta["episode"],
            "success": self._meta["success"],
            "final_phase": self._meta["final_phase"],
            "shape": self._meta["object"]["shape"],
            "grasp_width": round(2.0 * self._meta["object"]["half_extents"][0], 4),
            "mass": round(self._meta["object"]["mass"], 4),
            "friction": round(self._meta["object"]["friction"], 4),
            "belt_speed": round(self._meta["belt_speed"], 4),
            "num_samples": self._meta["num_samples"],
        }
        with open(self.run_dir / "index.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")

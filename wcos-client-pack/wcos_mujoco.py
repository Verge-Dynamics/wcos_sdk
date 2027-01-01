"""WCOS MuJoCo Environment - local headless physics for robotics pre-training.

Provides a Gymnasium-style environment wrapper around MuJoCo for training
collision-avoidance / locomotion / manipulation policies locally, mirroring
the WCOSEnv interface used for the cloud CARLA sandbox.

Requires: pip install mujoco (optional; the rest of the WCOS client pack
works without it). For headless rendering use MUJOCO_GL=egl or osmesa.

Usage:
    from wcos_mujoco import WCOSMujocoEnv, MujocoAction

    env = WCOSMujocoEnv(task="cartpole", domain_randomize=True)
    obs = env.reset()
    while True:
        action = MujocoAction(values=[0.5])
        obs, reward, done, info = env.step(action)
        if done:
            break
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:
    import mujoco
    MUJOCO_AVAILABLE = True
    try:
        import mujoco.viewer
    except Exception:
        pass
except Exception:  # pragma: no cover - optional dependency
    mujoco = None
    MUJOCO_AVAILABLE = False

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except Exception:  # pragma: no cover
    np = None
    NUMPY_AVAILABLE = False

SDK_VERSION = "0.1.0"

# ---------------------------------------------------------------------------
# Inline MuJoCo models (no external XML files required)
# ---------------------------------------------------------------------------

CARTPOLE_XML = """
<mujoco model="cartpole">
  <compiler angle="radian"/>
  <option timestep="0.02" gravity="0 0 -9.81" integrator="RK4"/>
  <default>
    <geom contype="1" conaffinity="1" friction="0.3 0.1 0.1"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.3 0.3 0.3 1"/>
    <body name="cart" pos="0 0 0.1">
      <joint name="slide" type="slide" axis="1 0 0" range="-2.4 2.4" damping="0.1"/>
      <geom type="box" size="0.2 0.1 0.05" mass="1.0" rgba="0.2 0.6 0.9 1"/>
      <body name="pole" pos="0 0 0.05">
        <joint name="hinge" type="hinge" axis="0 1 0" range="-0.5 0.5" damping="0.05"/>
        <geom type="capsule" fromto="0 0 0 0 0 1.0" size="0.04" mass="0.1" rgba="0.9 0.3 0.2 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="slide" gear="1" ctrllimited="true" ctrlrange="-10 10"/>
  </actuator>
</mujoco>
"""

REACHER_XML = """
<mujoco model="reacher">
  <compiler angle="radian"/>
  <option timestep="0.02" gravity="0 0 -9.81" integrator="RK4"/>
  <default>
    <geom contype="1" conaffinity="1" friction="0.3 0.1 0.1"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.3 0.3 0.3 1"/>
    <body name="base" pos="0 0 0.05">
      <geom type="cylinder" size="0.06 0.05" mass="0.5" rgba="0.4 0.4 0.4 1"/>
      <body name="link1" pos="0 0 0.05">
        <joint name="j1" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.1"/>
        <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.04" mass="0.2" rgba="0.2 0.6 0.9 1"/>
        <body name="link2" pos="0.5 0 0">
          <joint name="j2" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.1"/>
          <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" mass="0.15" rgba="0.9 0.3 0.2 1"/>
          <site name="tip" pos="0.4 0 0" size="0.03" rgba="1 1 0 1"/>
        </body>
      </body>
    </body>
    <body name="target" pos="0.5 0.3 0.05">
      <geom type="sphere" size="0.05" mass="0.01" contype="0" conaffinity="0" rgba="0 1 0 0.6"/>
      <joint name="tx" type="slide" axis="1 0 0" range="-0.8 0.8" damping="0"/>
      <joint name="ty" type="slide" axis="0 1 0" range="-0.8 0.8" damping="0"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="j1" gear="1" ctrllimited="true" ctrlrange="-5 5"/>
    <motor joint="j2" gear="1" ctrllimited="true" ctrlrange="-5 5"/>
  </actuator>
</mujoco>
"""

TASK_REGISTRY: Dict[str, Dict[str, Any]] = {
    "cartpole": {
        "xml": CARTPOLE_XML,
        "obs_dim": 4,
        "action_dim": 1,
        "max_steps": 500,
        "description": "Inverted pendulum on a cart - balance the pole upright.",
    },
    "reacher": {
        "xml": REACHER_XML,
        "obs_dim": 8,
        "action_dim": 2,
        "max_steps": 200,
        "description": "2-DOF planar arm reaching a moving target.",
    },
}


# ---------------------------------------------------------------------------
# Edge-case scenarios (MuJoCo-native)
# ---------------------------------------------------------------------------

EDGE_CASES = [
    "actuator_failure",
    "sensor_noise",
    "external_perturbation",
    "terrain_roughness",
    "payload_shift",
    "delayed_control",
]


@dataclass
class MujocoAction:
    """Action for WCOSMujocoEnv."""
    values: List[float] = field(default_factory=list)

    def to_list(self) -> List[float]:
        return [float(v) for v in self.values]


@dataclass
class MujocoObservation:
    """Observation returned by WCOSMujocoEnv."""
    values: List[float] = field(default_factory=list)
    task: str = "cartpole"
    scenario: str = "nominal"
    crashed: bool = False
    step_count: int = 0
    raw: Dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class WCOSMujocoEnv:
    """Gymnasium-style MuJoCo environment with domain randomization + edge cases."""

    def __init__(
        self,
        task: str = "cartpole",
        domain_randomize: bool = True,
        curriculum_level: int = 0,
        step_delay: float = 0.0,
        max_steps: Optional[int] = None,
        seed: Optional[int] = None,
        render: bool = True,
    ):
        if not MUJOCO_AVAILABLE:
            raise ImportError(
                "MuJoCo is not installed. Install with: pip install mujoco\n"
                "For headless rendering set MUJOCO_GL=egl (or osmesa)."
            )
        if task not in TASK_REGISTRY:
            raise ValueError(f"Unknown task '{task}'. Available: {list(TASK_REGISTRY)}")
        self.task = task
        self.task_info = TASK_REGISTRY[task]
        self.domain_randomize = domain_randomize
        self.curriculum_level = max(0, min(2, curriculum_level))
        self.step_delay = step_delay
        self.max_steps = max_steps or self.task_info["max_steps"]
        self.rng = random.Random(seed)
        self._seed = seed

        self.model = mujoco.MjModel.from_xml_string(self.task_info["xml"])
        self.data = mujoco.MjData(self.model)
        self.render_enabled = bool(render)
        self._viewer = None
        self._renderer = None
        if self.render_enabled:
            # Interactive viewer window (launch_passive runs in background thread)
            try:
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            except Exception as e:
                print(f"[WARN] MuJoCo interactive viewer unavailable ({e}); continuing headless.")
                self.render_enabled = False
            # Offscreen renderer for frame capture (optional)
            if self.render_enabled:
                try:
                    self._renderer = mujoco.Renderer(self.model, 240, 320)
                except Exception:
                    self._renderer = None
        self._base_masses = [self.model.body_mass[i] for i in range(self.model.nbody)]
        self._base_gravity = list(self.model.opt.gravity)
        self._base_damping = [self.model.dof_damping[i] for i in range(self.model.nv)]

        self.scenario = "nominal"
        self._step_count = 0
        self._started = False
        self._pending_action: Optional[List[float]] = None  # for delayed_control
        self._actuator_failure_scale = 1.0
        self._sensor_noise_std = 0.0
        self._impulse_pending = False

        self.observation_space = None
        self.action_space = None

    # ------------------------------------------------------------------
    # Domain randomization
    # ------------------------------------------------------------------

    def _randomize(self) -> None:
        if not self.domain_randomize:
            # reset to base
            for i in range(self.model.nbody):
                self.model.body_mass[i] = self._base_masses[i]
            for i in range(3):
                self.model.opt.gravity[i] = self._base_gravity[i]
            for i in range(self.model.nv):
                self.model.dof_damping[i] = self._base_damping[i]
            return

        level = self.curriculum_level
        mass_scale = 1.0 + (0.2 + 0.1 * level) * (self.rng.random() * 2 - 1)
        grav_scale = 1.0 + (0.1 + 0.05 * level) * (self.rng.random() * 2 - 1)
        damp_scale = 1.0 + (0.3 + 0.1 * level) * (self.rng.random() * 2 - 1)
        friction_scale = 1.0 + (0.4 + 0.1 * level) * (self.rng.random() * 2 - 1)

        for i in range(self.model.nbody):
            self.model.body_mass[i] = max(0.01, self._base_masses[i] * mass_scale)
        for i in range(3):
            self.model.opt.gravity[i] = self._base_gravity[i] * grav_scale
        for i in range(self.model.nv):
            self.model.dof_damping[i] = max(0.0, self._base_damping[i] * damp_scale)
        # geom friction
        for g in range(self.model.ngeom):
            self.model.geom_friction[g][0] = max(0.05, self.model.geom_friction[g][0] * friction_scale)

    # ------------------------------------------------------------------
    # Scenario application
    # ------------------------------------------------------------------

    def _apply_scenario(self, scenario: Optional[str]) -> None:
        self.scenario = scenario or "nominal"
        self._actuator_failure_scale = 1.0
        self._sensor_noise_std = 0.0
        self._impulse_pending = False
        self._pending_action = None

        if scenario == "actuator_failure":
            self._actuator_failure_scale = 0.3 + 0.2 * self.rng.random()
        elif scenario == "sensor_noise":
            self._sensor_noise_std = 0.05 + 0.1 * self.curriculum_level
        elif scenario == "external_perturbation":
            self._impulse_pending = True
        elif scenario == "terrain_roughness":
            # tilt gravity slightly
            self.model.opt.gravity[0] = (self.rng.random() * 2 - 1) * 1.5
            self.model.opt.gravity[1] = (self.rng.random() * 2 - 1) * 1.5
        elif scenario == "payload_shift":
            # shift cart mass
            if self.model.nbody > 1:
                self.model.body_mass[1] *= 1.0 + 0.5 * self.rng.random()
        elif scenario == "delayed_control":
            self._pending_action = None  # enable delay path

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------

    def _get_obs(self) -> MujocoObservation:
        if self.task == "cartpole":
            qpos = self.data.qpos
            qvel = self.data.qvel
            cart_pos = float(qpos[0]) if qpos.size > 0 else 0.0
            pole_angle = float(qpos[1]) if qpos.size > 1 else 0.0
            cart_vel = float(qvel[0]) if qvel.size > 0 else 0.0
            pole_vel = float(qvel[1]) if qvel.size > 1 else 0.0
            vals = [cart_pos, cart_vel, pole_angle, pole_vel]
        elif self.task == "reacher":
            qpos = self.data.qpos
            qvel = self.data.qvel
            j1 = float(qpos[0]) if qpos.size > 0 else 0.0
            j2 = float(qpos[1]) if qpos.size > 1 else 0.0
            v1 = float(qvel[0]) if qvel.size > 0 else 0.0
            v2 = float(qvel[1]) if qvel.size > 1 else 0.0
            # target position (last 2 qpos entries are slides)
            tx = float(qpos[-2]) if qpos.size >= 6 else 0.5
            ty = float(qpos[-1]) if qpos.size >= 6 else 0.3
            tip_x = 0.5 * math.cos(j1) + 0.4 * math.cos(j1 + j2)
            tip_y = 0.5 * math.sin(j1) + 0.4 * math.sin(j1 + j2)
            dist = math.hypot(tip_x - tx, tip_y - ty)
            vals = [j1, v1, j2, v2, tx, ty, tip_x, tip_y]
        else:
            vals = [float(x) for x in self.data.qpos[: self.task_info["obs_dim"]]]

        # sensor noise
        if self._sensor_noise_std > 0:
            vals = [v + self.rng.gauss(0, self._sensor_noise_std) for v in vals]

        crashed = self._is_crashed(vals)
        return MujocoObservation(
            values=vals,
            task=self.task,
            scenario=self.scenario,
            crashed=crashed,
            step_count=self._step_count,
            raw={"qpos": list(self.data.qpos), "qvel": list(self.data.qvel)},
        )

    def _is_crashed(self, vals: List[float]) -> bool:
        if self.task == "cartpole":
            cart_pos = vals[0]
            pole_angle = vals[2]
            limit = 0.4 - 0.1 * self.curriculum_level
            return abs(pole_angle) > limit or abs(cart_pos) > 2.4
        if self.task == "reacher":
            return False
        return False

    # ------------------------------------------------------------------
    # Reset / step
    # ------------------------------------------------------------------

    def reset(
        self,
        scenario: Optional[str] = None,
        domain_randomize: Optional[bool] = None,
        seed: Optional[int] = None,
    ) -> MujocoObservation:
        if seed is not None:
            self.rng = random.Random(seed)
        if domain_randomize is not None:
            self.domain_randomize = domain_randomize

        mujoco.mj_resetData(self.model, self.data)
        # small initial perturbation
        for i in range(self.data.qpos.size):
            self.data.qpos[i] += (self.rng.random() * 2 - 1) * 0.02
        for i in range(self.data.qvel.size):
            self.data.qvel[i] += (self.rng.random() * 2 - 1) * 0.02

        # reacher: random target
        if self.task == "reacher" and self.data.qpos.size >= 6:
            self.data.qpos[-2] = self.rng.uniform(-0.7, 0.7)
            self.data.qpos[-1] = self.rng.uniform(-0.7, 0.7)

        self._randomize()
        self._apply_scenario(scenario)
        self._step_count = 0

        # impulse perturbation at reset
        if self._impulse_pending and self.data.qvel.size > 0:
            self.data.qvel[0] += (self.rng.random() * 2 - 1) * 2.0

        mujoco.mj_forward(self.model, self.data)
        self._sync_viewer()
        return self._get_obs()

    def step(self, action: MujocoAction) -> Tuple[MujocoObservation, float, bool, Dict]:
        act = action.to_list()
        # pad/truncate to action_dim
        adim = self.task_info["action_dim"]
        act = (act + [0.0] * adim)[:adim]

        # actuator failure scaling
        act = [a * self._actuator_failure_scale for a in act]

        # safety clip
        for i in range(adim):
            lo, hi = -1.0, 1.0
            # use actuator ctrlrange if available
            try:
                lo = float(self.model.actuator_ctrlrange[i][0])
                hi = float(self.model.actuator_ctrlrange[i][1])
            except Exception:
                pass
            act[i] = max(lo, min(hi, act[i]))

        # delayed control
        if self.scenario == "delayed_control":
            if self._pending_action is not None:
                applied = self._pending_action
            else:
                applied = [0.0] * adim
            self._pending_action = list(act)
        else:
            applied = act
            self._pending_action = None

        # apply
        for i in range(min(adim, self.model.nu)):
            self.data.ctrl[i] = applied[i]

        # external perturbation during step
        if self._impulse_pending and self.rng.random() < 0.05:
            if self.data.qvel.size > 0:
                self.data.qvel[0] += (self.rng.random() * 2 - 1) * 1.5

        mujoco.mj_step(self.model, self.data)
        self._step_count += 1
        self._sync_viewer()

        if self.step_delay > 0:
            time.sleep(self.step_delay)

        obs = self._get_obs()
        reward = self._compute_reward(obs, act)
        done = obs.crashed or self._step_count >= self.max_steps
        info = {"scenario": obs.scenario, "step": self._step_count, "task": self.task}
        return obs, float(reward), bool(done), info

    def _compute_reward(self, obs: MujocoObservation, act: List[float]) -> float:
        if self.task == "cartpole":
            pole_angle = obs.values[2]
            cart_pos = obs.values[0]
            upright_bonus = 1.0 if abs(pole_angle) < 0.1 else 0.0
            r = 1.0 + upright_bonus
            # penalty for cart drift
            r -= 0.01 * abs(cart_pos)
            # energy penalty
            r -= 0.001 * sum(a * a for a in act)
            if obs.crashed:
                r -= 5.0
            return r
        if self.task == "reacher":
            dist = math.hypot(obs.values[6] - obs.values[4], obs.values[7] - obs.values[5])
            r = -dist
            if dist < 0.05:
                r += 1.0
            r -= 0.001 * sum(a * a for a in act)
            return r
        return 0.0

    def get_state(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "scenario": self.scenario,
            "step": self._step_count,
            "qpos": list(self.data.qpos),
            "qvel": list(self.data.qvel),
        }

    def _sync_viewer(self) -> None:
        if self._viewer is None:
            return
        try:
            if not self._viewer.is_running():
                self._viewer = None
                self.render_enabled = False
                return
            self._viewer.sync()
        except Exception:
            self._viewer = None
            self.render_enabled = False

    def viewer_alive(self) -> bool:
        if not self.render_enabled:
            return True
        if self._viewer is None:
            return False
        try:
            return bool(self._viewer.is_running())
        except Exception:
            return False
        if self._viewer is None:
            return
        try:
            if not self._viewer.is_running():
                self._viewer = None
                self.render_enabled = False
                return
            self._viewer.sync()
        except Exception:
            self._viewer = None
            self.render_enabled = False

    def render_frame(self):
        """Return an RGB frame (numpy array) if offscreen renderer available, else None."""
        if self._renderer is None:
            return None
        try:
            self._renderer.update_scene(self.data)
            return self._renderer.render()
        except Exception:
            return None

    def close(self) -> None:
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None


# ---------------------------------------------------------------------------
# Curriculum helper
# ---------------------------------------------------------------------------

def advance_curriculum(env: WCOSMujocoEnv, success_rate: float) -> int:
    """Bump curriculum level if performance is good."""
    if success_rate > 0.8 and env.curriculum_level < 2:
        env.curriculum_level += 1
    elif success_rate < 0.3 and env.curriculum_level > 0:
        env.curriculum_level -= 1
    return env.curriculum_level


# ---------------------------------------------------------------------------
# Safety check
# ---------------------------------------------------------------------------

def safety_check(obs: MujocoObservation, action: MujocoAction) -> Tuple[bool, str]:
    """Return (ok, reason)."""
    for v in action.to_list():
        if abs(v) > 10.0:
            return False, "action magnitude too large"
    if obs.crashed:
        return False, "already crashed"
    return True, "ok"


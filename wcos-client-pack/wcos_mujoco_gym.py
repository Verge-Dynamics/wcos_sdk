"""Gymnasium wrapper for WCOSMujocoEnv (optional, requires gymnasium)."""
import os
try:
    import gymnasium as gym
    from gymnasium import spaces
    GYM_AVAILABLE = True
except Exception:
    gym = None
    spaces = None
    GYM_AVAILABLE = False

import numpy as np
from wcos_mujoco import WCOSMujocoEnv, MujocoAction


class WCOSMujocoGymEnv(gym.Env if GYM_AVAILABLE else object):
    metadata = {"render_modes": ["headless"]}

    def __init__(self, task="cartpole", domain_randomize=True, max_steps=500, scenario=None):
        if not GYM_AVAILABLE:
            raise ImportError("gymnasium not installed: pip install gymnasium")
        super().__init__()
        self.env = WCOSMujocoEnv(task=task, domain_randomize=domain_randomize, max_steps=max_steps)
        self.scenario = scenario
        self.max_steps = max_steps
        self._started = False
        obs_dim = self.env.task_info["obs_dim"]
        act_dim = self.env.task_info["action_dim"]
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        obs = self.env.reset(scenario=self.scenario)
        return np.array(obs.values, dtype=np.float32), {"scenario": obs.scenario}

    def step(self, action):
        a = MujocoAction(values=[float(x) for x in action])
        obs, reward, done, info = self.env.step(a)
        terminated = bool(obs.crashed)
        truncated = self.env._step_count >= self.max_steps
        return (np.array(obs.values, dtype=np.float32), float(reward),
                terminated, truncated, info)

    def close(self):
        self.env.close()

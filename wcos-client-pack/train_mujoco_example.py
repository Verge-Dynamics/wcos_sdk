import argparse
import json
import math
import os
import random
import time
from wcos_mujoco import WCOSMujocoEnv, MujocoAction

API_URL = os.getenv("WCOS_API_URL", "https://verge-9h1f.onrender.com/api/v1")
API_KEY = os.getenv("WCOS_API_KEY", "wcos-alpha-719")

TASKS = ["cartpole", "reacher"]
EDGE_CASES = ["actuator_failure", "sensor_noise", "external_perturbation",
              "terrain_roughness", "payload_shift", "delayed_control"]


class LightweightMujocoPolicy:
    """Tiny policy search agent for MuJoCo tasks (pure Python)."""

    def __init__(self, obs_dim: int, action_dim: int, lr: float = 0.05, sigma: float = 0.2):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.lr = lr
        self.sigma = sigma
        self.weights = [[random.gauss(0.0, 0.1) for _ in range(obs_dim + 1)]
                       for _ in range(action_dim)]
        self.best_weights = [row[:] for row in self.weights]

    def act(self, obs, noise=None):
        x = list(obs.values) + [1.0]
        out = []
        for i in range(self.action_dim):
            val = 0.0
            for j in range(self.obs_dim + 1):
                w = self.weights[i][j] + (noise[i][j] if noise else 0.0)
                val += w * x[j]
            out.append(math.tanh(val))
        return MujocoAction(values=out)

    def sample_perturbation(self):
        return [[random.gauss(0.0, self.sigma) for _ in range(self.obs_dim + 1)]
                for _ in range(self.action_dim)]

    def update(self, noise, advantage):
        clipped = max(-3.0, min(3.0, advantage))
        for i in range(self.action_dim):
            for j in range(self.obs_dim + 1):
                self.weights[i][j] += self.lr * clipped * noise[i][j]


def run_mujoco_training(hours: float = 1.0, task: str = "cartpole",
                        max_steps_per_episode: int = 300, curriculum: bool = True,
                        render: bool = True, scenario: str | None = None):
    env = WCOSMujocoEnv(task=task, domain_randomize=True, step_delay=0.0, render=render)
    info = env.task_info
    agent = LightweightMujocoPolicy(obs_dim=info["obs_dim"], action_dim=info["action_dim"])

    deadline = time.time() + (hours * 3600)
    episode = 0
    total_steps = 0
    baseline_reward = 0.0
    best_reward = float("-inf")
    start_time = time.time()
    successes = 0

    print(f"=== WCOS MuJoCo Training ({hours}h, task={task}) ===")

    try:
        while time.time() < deadline:
            episode += 1
            scenario = scenario if scenario else random.choice(["nominal"] + EDGE_CASES)
            noise = agent.sample_perturbation()

            try:
                obs = env.reset(scenario=scenario if scenario != "nominal" else None)
            except Exception as e:
                print(f"[WARN] reset failed ep {episode}: {e}")
                time.sleep(1.0)
                continue

            episode_reward = 0.0
            for step in range(1, max_steps_per_episode + 1):
                action = agent.act(obs, noise=noise)
                try:
                    next_obs, reward, done, info_step = env.step(action)
                except Exception as e:
                    print(f"[WARN] step failed ep {episode}: {e}")
                    break
                episode_reward += reward
                total_steps += 1
                obs = next_obs
                if render and not env.viewer_alive():
                    print("\n[INFO] Viewer closed by user. Stopping.")
                    raise KeyboardInterrupt
                if done:
                    break

            if episode == 1:
                baseline_reward = episode_reward
            advantage = (episode_reward - baseline_reward) / (abs(baseline_reward) + 10.0)
            agent.update(noise, advantage)
            baseline_reward = 0.9 * baseline_reward + 0.1 * episode_reward

            if episode_reward > best_reward:
                best_reward = episode_reward
                agent.best_weights = [row[:] for row in agent.weights]

            if not obs.crashed:
                successes += 1
            success_rate = successes / max(1, episode)

            if curriculum:
                env.curriculum_level = 0
                if success_rate > 0.8 and env.curriculum_level < 2:
                    env.curriculum_level += 1
                elif success_rate < 0.3 and env.curriculum_level > 0:
                    env.curriculum_level -= 1

            elapsed_h = (time.time() - start_time) / 3600.0
            if episode % 5 == 0 or episode == 1:
                print(f"[{elapsed_h:5.2f}h/{hours:.1f}h] Ep {episode:05d} | "
                      f"Scenario: {scenario:<22} | Steps: {total_steps:07d} | "
                      f"Reward: {episode_reward:7.2f} | Best: {best_reward:7.2f} | "
                      f"SuccRate: {success_rate:.2f} | Lvl: {env.curriculum_level}")

            if episode % 25 == 0:
                with open("mujoco_learned_policy.json", "w") as f:
                    json.dump({
                        "task": task,
                        "episodes_completed": episode,
                        "total_steps": total_steps,
                        "elapsed_hours": round(elapsed_h, 3),
                        "best_reward": round(best_reward, 3),
                        "success_rate": round(success_rate, 3),
                        "curriculum_level": env.curriculum_level,
                        "best_weights": agent.best_weights,
                    }, f, indent=2)

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted. Saving policy...")
    finally:
        try:
            with open("mujoco_learned_policy.json", "w") as f:
                json.dump({
                    "task": task,
                    "episodes_completed": episode,
                    "total_steps": total_steps,
                    "elapsed_hours": round((time.time() - start_time) / 3600.0, 3),
                    "best_reward": round(best_reward, 3),
                    "success_rate": round(successes / max(1, episode), 3),
                    "curriculum_level": env.curriculum_level,
                    "best_weights": agent.best_weights,
                }, f, indent=2)
        except Exception:
            pass
        env.close()
        print(f"=== Training finished | Episodes: {episode} | Best: {best_reward:.2f} ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WCOS MuJoCo headless RL training")
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--task", type=str, default="cartpole", choices=TASKS)
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--scenario", type=str, default=None, choices=["nominal"] + EDGE_CASES,
                        help="Force a single edge case (default: auto-rotate all)")
    parser.add_argument("--headless", action="store_true", help="Disable visualization (render on by default)")
    args = parser.parse_args()
    run_mujoco_training(hours=args.hours, task=args.task, curriculum=not args.no_curriculum,
                        render=not args.headless, scenario=args.scenario)

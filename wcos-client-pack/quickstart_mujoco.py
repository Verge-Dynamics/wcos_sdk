import os
from wcos_mujoco import WCOSMujocoEnv, MujocoAction

TASK = os.getenv("WCOS_MUJOCO_TASK", "cartpole")


def main() -> None:
    if not __import__("wcos_mujoco").MUJOCO_AVAILABLE:
        print("[ERROR] MuJoCo not installed. Run: pip install mujoco")
        return
    env = WCOSMujocoEnv(task=TASK, domain_randomize=True, seed=42)
    print(f"WCOS MuJoCo | Task: {TASK} | Obs dim: {env.task_info['obs_dim']}")
    obs = env.reset(scenario="external_perturbation")
    print(f"Reset obs: {obs.values} | scenario={obs.scenario}")
    for i in range(5):
        o, r, d, info = env.step(MujocoAction(values=[0.3]))
        print(f"Step {i+1}: obs={o.values} reward={r:.3f} done={d}")
    env.close()
    print("\n[OK] MuJoCo smoke test completed successfully!")


if __name__ == "__main__":
    main()

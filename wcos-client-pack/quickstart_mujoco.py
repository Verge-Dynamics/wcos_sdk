import argparse
import os
from wcos_mujoco import WCOSMujocoEnv, MujocoAction, EDGE_CASES

TASK = os.getenv("WCOS_MUJOCO_TASK", "cartpole")


def main() -> None:
    parser = argparse.ArgumentParser(description="WCOS MuJoCo smoke test")
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--scenario", type=str, default="external_perturbation", choices=["nominal"] + EDGE_CASES,
                        help="Edge case to test")
    parser.add_argument("--headless", action="store_true", help="Disable visualization (render on by default)")
    args = parser.parse_args()

    try:
        from wcos_mujoco import MUJOCO_AVAILABLE
    except Exception:
        MUJOCO_AVAILABLE = False
    if not MUJOCO_AVAILABLE:
        print("[ERROR] MuJoCo not installed. Run: pip install mujoco")
        return

    env = WCOSMujocoEnv(task=args.task, domain_randomize=True, seed=42, render=not args.headless)
    print(f"WCOS MuJoCo | Task: {args.task} | Obs dim: {env.task_info['obs_dim']} | render={env.render_enabled}")
    obs = env.reset(scenario=args.scenario if args.scenario != "nominal" else None)
    print(f"Reset obs: {obs.values} | scenario={obs.scenario}")
    for i in range(5):
        o, r, d, info = env.step(MujocoAction(values=[0.3]))
        frame = env.render_frame()
        extra = f" frame={frame.shape}" if frame is not None else ""
        print(f"Step {i+1}: obs={o.values} reward={r:.3f} done={d}{extra}")
    env.close()
    print("\n[OK] MuJoCo smoke test completed successfully!")


if __name__ == "__main__":
    main()

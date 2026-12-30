"""WCOS client pack verification - checks CARLA + MuJoCo readiness (no network calls, no training)."""

import os
import sys
import subprocess

PACK = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PACK)

results = []


def record(name, passed, detail=""):
    status = "PASS" if passed else "FAIL"
    results.append((status, name, detail))
    print(f"[{status}] {name}" + (f" -> {detail}" if detail else ""))


# 1. Required files
required = [
    "wcos_sdk.py", "wcos_mujoco.py", "wcos_gym.py", "wcos_mujoco_gym.py",
    "train_rl_example.py", "train_mujoco_example.py",
    "quickstart_example.py", "quickstart_mujoco.py",
    "download_results.py", "QUICKSTART.md",
]
for f in required:
    record(f"File exists: {f}", os.path.exists(os.path.join(PACK, f)))

# 2. Compile all python files
py_files = [f for f in required if f.endswith(".py")]
for f in py_files:
    r = subprocess.run(
        [sys.executable, "-m", "py_compile", os.path.join(PACK, f)],
        capture_output=True,
    )
    record(f"Compiles: {f}", r.returncode == 0, r.stderr.decode().strip()[:120])

# 3. Import core modules
for mod in ["wcos_sdk", "wcos_mujoco", "download_results"]:
    try:
        __import__(mod)
        record(f"Import: {mod}", True)
    except Exception as e:
        record(f"Import: {mod}", False, f"{type(e).__name__}: {e}")

# 4. CARLA SDK instantiation (no network)
try:
    from wcos_sdk import WCOSClient, WCOSEnv, WCOSAction
    c = WCOSClient(base_url="https://verge-9h1f.onrender.com/api/v1", api_key="wcos-alpha-719", timeout=5.0)
    record("CARLA: WCOSClient instantiates", True, f"session={c.session_id}")
    e = WCOSEnv(base_url="https://verge-9h1f.onrender.com/api/v1", api_key="wcos-alpha-719", timeout=5.0)
    record("CARLA: WCOSEnv instantiates", True)
    a = WCOSAction(throttle=0.5, steer=0.1, brake=0.0)
    record("CARLA: WCOSAction serializes", a.to_dict() == {"throttle": 0.5, "steer": 0.1, "brake": 0.0})
except Exception as e:
    record("CARLA: SDK basic", False, f"{type(e).__name__}: {e}")

# 5. MuJoCo (local, no network)
try:
    from wcos_mujoco import WCOSMujocoEnv, MujocoAction, MUJOCO_AVAILABLE
    if not MUJOCO_AVAILABLE:
        record("MuJoCo: available", False, "pip install mujoco")
    else:
        record("MuJoCo: available", True, "mujoco importable")
        for task in ["cartpole", "reacher"]:
            env = WCOSMujocoEnv(task=task, domain_randomize=True, seed=1)
            obs = env.reset(scenario="external_perturbation")
            o, r, d, info = env.step(MujocoAction(values=[0.3] * env.task_info["action_dim"]))
            frame = env.render_frame() if False else None
            record(f"MuJoCo: {task} reset+step", True,
                   f"obs={len(obs.values)} reward={r:.2f} done={d}")
            env.close()
        # edge cases
        env = WCOSMujocoEnv(task="cartpole", seed=2)
        for sc in ["actuator_failure", "sensor_noise", "delayed_control", "terrain_roughness",
                   "payload_shift", "external_perturbation"]:
            o = env.reset(scenario=sc)
            record(f"MuJoCo edge case: {sc}", True, f"scenario={o.scenario}")
        env.close()
        # render check
        env = WCOSMujocoEnv(task="cartpole", seed=3, render=True)
        f = env.render_frame()
        record("MuJoCo: render_frame", f is not None and getattr(f, "shape", None) is not None,
               f"shape={getattr(f, 'shape', None)}")
        env.close()
except Exception as e:
    record("MuJoCo: basic", False, f"{type(e).__name__}: {e}")

# 6. Gymnasium wrappers (optional)
for modname, clsname in [("wcos_gym", "WCOSGymEnv"), ("wcos_mujoco_gym", "WCOSMujocoGymEnv")]:
    try:
        m = __import__(modname)
        cls = getattr(m, clsname)
        record(f"Gym wrapper import: {clsname}", True)
    except ImportError as e:
        record(f"Gym wrapper import: {clsname}", False, f"optional dep missing: {e}")
    except Exception as e:
        record(f"Gym wrapper import: {clsname}", False, f"{type(e).__name__}: {e}")

# 7. download_results CLI
try:
    r = subprocess.run([sys.executable, os.path.join(PACK, "download_results.py"), "--help"],
                      capture_output=True, text=True)
    record("download_results.py --help", r.returncode == 0)
except Exception as e:
    record("download_results.py --help", False, str(e))

# 8. Policy auto-detection logic
try:
    import download_results as dr
    # ensure function exists
    record("download_results.collect_results exists", hasattr(dr, "collect_results"))
except Exception as e:
    record("download_results module", False, str(e))

print("\n" + "=" * 60)
passed = sum(1 for r in results if r[0] == "PASS")
failed = sum(1 for r in results if r[0] == "FAIL")
print(f"SUMMARY: {passed} PASS | {failed} FAIL")
print("=" * 60)
sys.exit(0 if failed == 0 else 1)

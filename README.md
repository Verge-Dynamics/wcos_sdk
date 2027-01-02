
# WCOS Python SDK

24/7 simulation sandbox & stress-testing SDK by Verge Dynamics for pre-training RL policies across CARLA (cloud headless runs without local 3D GPU overhead) and MuJoCo (local robotics physics with optional --render visualization) — featuring automated fault injection, domain randomization, and curriculum learning.

> [!TIP]
> **Ready to start training?** Jump directly to the step-by-step setup guides below for **[MuJoCo (Local Physics)](#setup--run--mujoco-local-physics--windows--bash)** or **[CARLA (Cloud Headless)](#setup--run--carla-cloud-headless--windows--bash)**.

> [!TIP]
> if you already have started the simulation process, check  `FEATURES_md` for instruction how to start each edge-case scenarios that WCOS provides.

## What Is Included (compact, for training)

- `train_mujoco_example.py` — Multi-hour local MuJoCo RL training loop with domain randomization & curriculum learning.
- `train_rl_example.py` — Multi-hour cloud headless CARLA training loop with crisis rotation & checkpoints.
- `quickstart_mujoco.py` — quickstart_carla.py — Fast smoke tests to verify local physics and cloud API connection.
- `download_results.py` — Collects trained policies, telemetry, and summaries into a .zip archive.

## Setup & Run — MuJoCo (Local Physics — Windows / Bash)

-  Clone the repository and enter the directory:
   `git clone https://github.com/Verge-Dynamics/wcos_sdk.git
   cd wcos_sdk/wcos-client-pack`

-  Install dependencies:
`pip install mujoco`

(Optional for Stable-Baselines3: pip install gymnasium numpy stable-baselines3)

> [!IMPORTANT]
> You must set WCOS_API_KEY in your terminal session before running any training or smoke-test scripts.

-  Set your API key:
 for powershell: `$env:WCOS_API_KEY="your-alpha-api-key"`


- for bash: `export WCOS_API_KEY="your-alpha-api-key"`


-  Run simulation:
`python train_mujoco_example.py` --hours 1 --task cartpole (renders by default; add --headless to disable)

-  Save results after the run:
`python download_results.py --out ./results`

## What WCOS adds to MuJoCo:
• Domain randomization: Dynamic mass, friction, gravity, damping, and actuator gains.

• Edge-case scenarios: actuator_failure, sensor_noise, external_perturbation, terrain_roughness, payload_shift, and delayed_control.

• Curriculum learning: Auto-escalates difficulty based on policy success rate.

• Safety layer: Torque/velocity limits, collision penalties, and early termination.

• Multi-task registry: Extensible support for cartpole and reacher.

• Flexible rendering: Headless by default, optional visualization via --render.


## Setup & Run — CARLA (Cloud Headless - Windows / Bash)

-  Clone the repository and enter the directory:
`git clone https://github.com/Verge-Dynamics/wcos_sdk.git
cd wcos_sdk/wcos-client-pack`

-  Install dependency:
`pip install requests`

> [!IMPORTANT]
> You must set WCOS_API_KEY in your terminal session before running any training or smoke-test scripts.

-  Set your API key:
 for powershell: `$env:WCOS_API_KEY="your-alpha-api-key"`


- for bash: `export WCOS_API_KEY="your-alpha-api-key" `

-  Run simulation:
`python quickstart_carla.py`
`python train_rl_example.py --hours 7`

-  Save results after the run:
`python download_results.py --session-id <session_id> --out ./results`

## What WCOS adds to CARLA:
• Crisis rotation: road_blockage, sudden_pedestrian, signal_failure, and storm_surge.

• Fault tolerance: Auto-retry on transient network drops.

• Checkpoints: Automatic saving every 50 episodes, on interrupt, or on time limit.

• Custom model hook: Easy agent.act(obs) replacement for PyTorch/JAX policies.

• Live telemetry export: Data streaming via /dataset/export.

## Roadmap
## Roadmap & Releases

* **Current (`v0.2.5-alpha`):** Live 3D MuJoCo viewer & explicit `--scenario` / `--crisis` CLI controls — [view all releases](https://github.com/Verge-Dynamics/wcos_sdk/releases).
* **Next (`v0.3.0-alpha`):** Sim-to-Real Safety Reports (`wcos_report.py`), `quadruped` & `manipulator` tasks, and modular scenario plugins, are on the way to release in January!


## Alpha Access & License
Open a GitHub Issue in https://github.com/zheton85-web/wcos_sdk/issues to request a personal alpha API key. Released under the MIT License.

- If you find WCOS useful for your robotics or driving research, consider giving the repo a ⭐ to help others discover it


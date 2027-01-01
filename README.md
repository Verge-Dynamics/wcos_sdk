
# WCOS Python SDK

24/7 simulation sandbox & stress-testing SDK by Verge Dynamics for pre-training RL policies across CARLA (cloud headless runs without local 3D GPU overhead) and MuJoCo (local robotics physics with optional --render visualization) — featuring automated fault injection, domain randomization, and curriculum learning.

> [!TIP]
> **Ready to start training?** Jump directly to the step-by-step setup guides below for **[MuJoCo (Local Physics)](#setup--run--mujoco-local-physics--windows--bash)** or **[CARLA (Cloud Headless)](#setup--run--carla-cloud-headless--windows--bash)**.


## What Is Included
- `train_carla_example.py`: Primary multi-hour online RL training loop (`LightweightRLPolicy`) with automatic crisis scenario rotation and policy checkpointing.
- `wcos_sdk.py`: Core REST client (`WCOSClient`) and native RL environment (`WCOSEnv`).
- `wcos_gym.py`: Gymnasium / Stable-Baselines3 wrapper (`WCOSGymEnv`) for custom PPO/SAC pipelines.
- `quickstart_carla.py`: 5-step smoke test to verify API key authentication and live telemetry.
- `QUICKSTART.md`: Local setup and troubleshooting guide.
- `download_results.py`: After training finishes, collect the run's artefacts (learned policy + server telemetry + summary) into a single downloadable zip. Not part of the simulation process.
- `train_mujoco_example.py`: Multi-hour MuJoCo RL training loop with domain randomization, edge-case scenarios, and curriculum learning.
- `wcos_mujoco.py`: Local MuJoCo physics env (WCOSMujocoEnv) with domain randomization and edge-case scenarios.
- `wcos_mujoco_gym.py`: Gymnasium wrapper for MuJoCo tasks.
- `quickstart_mujoco.py`: MuJoCo smoke test (optional --render).
- `verify_pack.py`: One-command verification of CARLA + MuJoCo readiness (no network/training).

## Setup & Run — MuJoCo (Local Physics — Windows / Bash)

-  Clone the repository and enter the directory:powershell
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

-  Clone the repository and enter the directory:powershell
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
`python train_carla_example.py --hours 7`

-  Save results after the run:
`python download_results.py --session-id <session_id> --out ./results`

## What WCOS adds to CARLA:
• Crisis rotation: road_blockage, sudden_pedestrian, signal_failure, and storm_surge.

• Fault tolerance: Auto-retry on transient network drops.

• Checkpoints: Automatic saving every 50 episodes, on interrupt, or on time limit.

• Custom model hook: Easy agent.act(obs) replacement for PyTorch/JAX policies.

• Live telemetry export: Data streaming via /dataset/export.

## Roadmap
working on v0.3.0-alpha.

## Alpha Access & License
Open a GitHub Issue in https://github.com/zheton85-web/wcos_sdk/issues to request a personal alpha API key. Released under the MIT License.


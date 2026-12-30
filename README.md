# WCOS Python SDK

24/7 cloud headless simulation sandbox by Verge Dynamics for pre-training collision-avoidance driving policies in multi-hour runs before deploying to CARLA — without local 3D GPU overhead.

## What Is Included
- `train_carla_example.py`: Primary multi-hour online RL training loop (`LightweightRLPolicy`) with automatic crisis scenario rotation and policy checkpointing.
- `wcos_sdk.py`: Core REST client (`WCOSClient`) and native RL environment (`WCOSEnv`).
- `wcos_gym.py`: Gymnasium / Stable-Baselines3 wrapper (`WCOSGymEnv`) for custom PPO/SAC pipelines.
- `quickstart_carla.py`: 5-step smoke test to verify API key authentication and live telemetry.
- `QUICKSTART.md`: Local setup and troubleshooting guide.
- `download_results.py`: After training finishes, collect the run's artefacts (learned policy + server telemetry + summary) into a single downloadable zip. Not part of the simulation process.


## Setup & Run — MuJoCo (Local Physics)

- 1. Clone the repository and enter the directory:powershell
   `git clone https://github.com/zheton85-web/wcos_sdk.git
   cd wcos_sdk/wcos-client-pack`

- 2. Install dependencies:powershell
`pip install mujoco`

(Optional for Stable-Baselines3: pip install gymnasium numpy stable-baselines3)

- 3. Set your API key:powershell
`$env:WCOS_API_KEY="your-alpha-api-key"`

- 4. Run simulation:powershell
`python quickstart_mujoco.py`
`python train_mujoco_example.py --hours 1 --task cartpole`

- 5. Save results after the run:powershell
`python download_results.py --out ./results`

What WCOS adds to MuJoCo:
• Domain randomization: Dynamic mass, friction, gravity, damping, and actuator gains.
• Edge-case scenarios: actuator_failure, sensor_noise, external_perturbation, terrain_roughness, payload_shift, and delayed_control.
• Curriculum learning: Auto-escalates difficulty based on policy success rate.
• Safety layer: Torque/velocity limits, collision penalties, and early termination.
• Multi-task registry: Extensible support for cartpole and reacher.
• Flexible rendering: Headless by default, optional visualization via --render.


## Setup & Run — CARLA (Cloud Headless)

- 1. Clone the repository and enter the directory:powershell
`git clone https://github.com/zheton85-web/wcos_sdk.git
cd wcos_sdk/wcos-client-pack`

- 2. Install dependency:powershell
`pip install requests`

- 3. Set your API key:powershell
`$env:WCOS_API_KEY="your-alpha-api-key"`

- 4. Run simulation:powershell
`python quickstart_carla.py`
`python train_carla_example.py --hours 7`

- 5. Save results after the run:powershell
`python download_results.py --session-id <session_id> --out ./results`

What WCOS adds to CARLA:
• Crisis rotation: road_blockage, sudden_pedestrian, signal_failure, and storm_surge.
• Fault tolerance: Auto-retry on transient network drops.
• Checkpoints: Automatic saving every 50 episodes, on interrupt, or on time limit.
• Custom model hook: Easy agent.act(obs) replacement for PyTorch/JAX policies.
• Live telemetry export: Data streaming via /dataset/export.

## Alpha Access & License
Open a GitHub Issue in https://github.com/zheton85-web/wcos_sdk/issues or reply to our outreach email to request a personal alpha API key. Released under the MIT License.


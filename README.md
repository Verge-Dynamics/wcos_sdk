# WCOS Python SDK

24/7 cloud headless simulation sandbox by Verge Dynamics for pre-training collision-avoidance driving policies in multi-hour runs before deploying to CARLA — without local 3D GPU overhead.

## What Is Included
- `train_carla_example.py`: Primary multi-hour online RL training loop (`LightweightRLPolicy`) with automatic crisis scenario rotation and policy checkpointing.
- `wcos_sdk.py`: Core REST client (`WCOSClient`) and native RL environment (`WCOSEnv`).
- `wcos_gym.py`: Gymnasium / Stable-Baselines3 wrapper (`WCOSGymEnv`) for custom PPO/SAC pipelines.
- `quickstart_carla.py`: 5-step smoke test to verify API key authentication and live telemetry.
- `QUICKSTART.md`: Local setup and troubleshooting guide.
- `download_results.py`: After training finishes, collect the run's artefacts (learned policy + server telemetry + summary) into a single downloadable zip. Not part of the simulation process.

## Setup
1. Clone the repository and enter the package directory:
   git clone https://github.com/zheton85-web/wcos_sdk/tree/main/wcos-client-pack

2. Install the required dependency:
   pip install requests

3. Set your personal alpha API key:
   export WCOS_API_KEY="your-alpha-api-key"

## Multi-Hour RL Pre-Training (`train_rl_example.py`)
Run a continuous 7-hour headless training session out of the box (no PyTorch or local GPU required):

   python train_carla_example.py --hours 7

What happens during the run:
- **Online Policy Optimization:** Uses Evolution Strategies / Policy Search (`LightweightRLPolicy`) to perturb and update policy weights after every episode based on collision-free progress.
- **Crisis Rotation:** Automatically cycles through `road_blockage`, `sudden_pedestrian`, `signal_failure`, and `storm_surge` on every reset.
- **Fault Tolerance & Checkpoints:** Automatically retries transient network drops and saves learned weights plus reward metrics to `wcos_learned_policy.json` every 50 episodes.
- **Custom Model Hook:** Replace `agent.act(obs)` inside `train_carla_example.py` with your own PyTorch / JAX policy network to pre-train before transferring weights to CARLA.

## Download results after the run:
  python download_results.py --session-id <session_id> --out ./results

## Quick Verification & Custom Frameworks (not a part of simualtion process)
- **2-second connection check:**
  python quickstart_carla.py

- **Stable-Baselines3 / Gymnasium (`wcos_gym.py`):**
  Install optional dependencies (`pip install gymnasium numpy stable-baselines3`) and wrap `WCOSGymEnv(base_url="https://verge-9h1f.onrender.com", api_key="your-alpha-api-key")` directly into `PPO("MlpPolicy", env)`.

## Roadmap
- Q1 2027: Multi-domain headless physics support (MuJoCo robotics manipulation & locomotion tasks alongside CARLA).

## Alpha Access & License
Open a GitHub Issue in https://github.com/zheton85-web/wcos_sdk/tree/main/wcos-client-pack or reply to our outreach email to request a personal alpha API key. Released under the MIT License.


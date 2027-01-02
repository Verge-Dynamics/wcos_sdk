## Triggering Specific Edge-Case Scenarios (MuJoCo)

> [!IMPORTANT]
> By default, training rotates across all edge cases with curriculum scaling. To isolate and test a specific anomaly (or run a clean nominal baseline), pass --scenario:

- python train_mujoco_example.py --hours 1 --task cartpole --scenario nominal
  
- python train_mujoco_example.py --hours 1 --task cartpole --scenario actuator_failure
  
- python train_mujoco_example.py --hours 1 --task cartpole --scenario sensor_noise
  
- python train_mujoco_example.py --hours 1 --task cartpole --scenario external_perturbation
  
- python train_mujoco_example.py --hours 1 --task cartpole --scenario terrain_roughness
  
- python train_mujoco_example.py --hours 1 --task cartpole --scenario payload_shift
  
- python train_mujoco_example.py --hours 1 --task cartpole --scenario delayed_control

## Triggering Specific Crisis Scenarios (CARLA)

> [!IMPORTANT]
> By default, CARLA training rotates through all 4 crises. To isolate a specific crisis scenario, pass --crisis:

- python train_carla_example.py --hours 7 --crisis road_blockage
  
- python train_carla_example.py --hours 7 --crisis sudden_pedestrian
  
- python train_carla_example.py --hours 7 --crisis signal_failure
  
- python train_carla_example.py --hours 7 --crisis storm_surge
  

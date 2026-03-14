# Reinforcement Learning for Self-Driving on a Custom Pygame Track

This project implements a complete Reinforcement Learning (RL) system using Stable-Baselines3 (PPO) to train an agent to drive a car around a custom 2D track built with Pygame.

## Project Architecture
- **Environment**: A custom track defined in `tracks/track_1.txt` and a Pygame simulation in `src/car.py` and `src/utils.py`. The car uses LIDAR-like ray-casting distance sensors to detect track walls.
- **Gymnasium Wrapper**: The `CarRacingEnv` in `src/environment.py` acts as a bridge, conforming to the Gymnasium API, mapping the ray distances + velocity to an observation space and mapping discrete actions to car movements.
- **Agent**: A PPO algorithm (`MlpPolicy`) from Stable-Baselines3 trains the agent based on a custom reward function (rewarding speed and punishing collisions).

## Setup Instructions
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Or use Docker:
   ```bash
   docker build -t car-agent .
   docker run car-agent python evaluate.py
   ```

## Execution
- **Train**:
  Run `python train.py`. This trains the agent for 100,000 timesteps and outputs the trained model to `models/ppo_car_agent.zip` and logs to `results/training_log.json` and `results/reward_curve.png`.
- **Evaluate**:
  Run `python evaluate.py`. This loads the trained model and evaluates it, printing the Mean Reward and Standard Deviation.
- **Record Video**:
  Run `python record_video.py`. This creates an MP4 video of the agent driving the car in `results/agent_demonstration.mp4`.

## Parameters
Hyperparameters can be configured in `config.yaml`.

# Reinforcement Learning Agent for Self-Driving on a Custom Pygame Track

This project implements a custom 2D driving environment using **Pygame** and **Gymnasium**, and trains a sensor-based reinforcement learning agent using **Stable-Baselines3 (PPO)** to navigate it autonomously.

## Environment Design

The environment (`CarRacingEnv`) simulates a car on a custom track loaded from `tracks/track_1.txt`. 

### State Representation (Observation Space)
The agent perceives the world through **Ray-casting**. 
- The car casts 5 rays at equal intervals (-90° to 90°) to measure the distance to the nearest track wall.
- The observation space consists of these 5 normalized ray distances plus the car's current normalized velocity, yielding an observation shape of `(6,)`.

### Action Space
The agent has a discrete action space of size 5:
1. `0`: No-op (Do nothing)
2. `1`: Accelerate
3. `2`: Brake
4. `3`: Turn Left
5. `4`: Turn Right

### Reward Shaping
The reward function is designed to encourage safe, forward movement:
- **Collision Penalty**: `-10.0` points for hitting a wall (terminates the episode).
- **Time Penalty**: `-0.01` points per step to encourage the agent to finish quickly and avoid spinning in circles.
- **Speed Reward**: `+0.1 * (velocity / max_velocity)` to encourage faster driving.

## Results

After training the agent using Proximal Policy Optimization (PPO) for 100,000 timesteps, the model learned to successfully navigate the track without colliding.

**Evaluation Performance**:
- **Mean Reward:** 81.46
- **Standard Deviation:** 0.00

### Visuals
**Learning Curve:**
A plot of the mean reward over the training timesteps is available in `results/reward_curve.png`.

**Agent Demonstration:**
A video of the fully trained agent navigating the track for 1 episode can be found in `results/agent_demonstration.mp4`.

## Project Structure
```text
Rl_SelfDriving_Pygame/
├── Dockerfile                  # Containerization instructions
├── README.md                   # Project documentation
├── config.yaml                 # PPO and Environment Hyperparameters
├── evaluate.py                 # Script to evaluate the trained model
├── record_video.py             # Script to record a demonstration of the agent
├── requirements.txt            # Python dependencies
├── train.py                    # Script to train the PPO model
├── models/
│   └── ppo_car_agent.zip       # Final trained model weights
├── results/
│   ├── agent_demonstration.mp4 # Video demonstration
│   ├── reward_curve.png        # Training progression plot
│   └── training_log.json       # Log of training rewards
├── src/
│   ├── car.py                  # Pygame car physics and ray-casting logic
│   ├── environment.py          # Custom Gymnasium environment wrapper
│   └── utils.py                # Helper functions (e.g., track loading)
└── tracks/
    └── track_1.txt             # Custom track boundary coordinates
```

## How to Run Locally

### Prerequisites
* Python 3.10+
* Install dependencies natively:
  ```bash
  pip install -r requirements.txt
  ```

### 1. Train the Agent
To train a new agent from scratch using the hyperparameters defined in `config.yaml`:
```bash
python train.py
```

### 2. Evaluate the Agent
To evaluate the trained model across 20 episodes and print the mean reward:
```bash
python evaluate.py
```

### 3. Record a Demonstration
To output an `.mp4` video of the model playing through the environment:
```bash
python record_video.py
```

## How to Run via Docker
To ensure a consistent environment, you can build and run this project using Docker. By default, the `Dockerfile` is configured to run the evaluation script (`evaluate.py`).

1. **Build the image**:
   ```bash
   docker build -t rl-driving-agent .
   ```
2. **Run the container**:
   ```bash
   docker run --rm rl-driving-agent
   ```
   *Note: Because Docker containers generally do not have access to display servers out-of-the-box, `render_mode="rgb_array"` is the safest mode when executing inside Docker.*

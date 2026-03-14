import os
import json
import yaml
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from src.environment import CarRacingEnv

class LoggingCallback(BaseCallback):
    def __init__(self, check_freq: int, log_dir: str, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.log_dir = log_dir
        self.save_path = os.path.join(log_dir, 'training_log.json')
        self.timesteps = []
        self.mean_rewards = []
        self.episode_rewards = []
        
    def _on_step(self) -> bool:
        # Check if episode is done to collect reward
        if "episode" in self.locals["infos"][0]:
            ep_reward = self.locals["infos"][0]["episode"]["r"]
            self.episode_rewards.append(ep_reward)

        if self.num_timesteps % self.check_freq == 0:
            if len(self.episode_rewards) > 0:
                mean_reward = np.mean(self.episode_rewards[-100:]) # mean of last 100 episodes
            else:
                mean_reward = 0.0
                
            self.timesteps.append(self.num_timesteps)
            self.mean_rewards.append(float(mean_reward))
            
            # Save to JSON
            log_data = {
                "timesteps": self.timesteps,
                "mean_rewards": self.mean_rewards
            }
            with open(self.save_path, 'w') as f:
                json.dump(log_data, f)
                
            if self.verbose > 0:
                print(f"Num timesteps: {self.num_timesteps} - Mean reward: {mean_reward:.2f}")
                
        return True

def plot_learning_curve(log_path, save_path):
    with open(log_path, 'r') as f:
        data = json.load(f)
        
    plt.figure(figsize=(10, 5))
    plt.plot(data['timesteps'], data['mean_rewards'])
    plt.xlabel('Timesteps')
    plt.ylabel('Mean Reward')
    plt.title('Training Progress')
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

def main():
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    ppo_params = config.get('ppo_params', {})
    training_steps = config.get('training', {}).get('total_timesteps', 100000)

    # Ensure directories exist
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)

    # Instantiate Environment
    env = CarRacingEnv()

    # Define the Model
    model = PPO("MlpPolicy", env, verbose=1, **ppo_params)

    # Setup Callback
    log_callback = LoggingCallback(check_freq=5000, log_dir='./results')

    print("Starting training...")
    # Train the Model
    model.learn(total_timesteps=training_steps, callback=log_callback)

    # Save the Model
    model_path = os.path.join('models', 'ppo_car_agent')
    model.save(model_path)
    print(f"Model saved to {model_path}.zip")

    # Plot results
    log_path = os.path.join('results', 'training_log.json')
    plot_path = os.path.join('results', 'reward_curve.png')
    if os.path.exists(log_path):
        plot_learning_curve(log_path, plot_path)
        print(f"Learning curve saved to {plot_path}")

if __name__ == '__main__':
    main()

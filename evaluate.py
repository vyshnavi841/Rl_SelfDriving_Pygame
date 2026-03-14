import os
import yaml
import numpy as np
from stable_baselines3 import PPO

from src.environment import CarRacingEnv

def main():
    model_path = os.path.join("models", "ppo_car_agent.zip")
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Train the model first.")
        return

    print("Loading model for evaluation...")
    env = CarRacingEnv(render_mode="rgb_array") # Can be 'human' to watch
    
    # Load config to get environment params
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        ppo_params = config.get('ppo_params', {})
    except:
        ppo_params = {}
        
    model = PPO.load(model_path, env=env)

    num_episodes = 20
    episode_rewards = []
    
    print(f"Evaluating {num_episodes} episodes...")
    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        total_reward = 0.0
        
        while not done and not truncated:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(int(action))
            total_reward += reward
            
        episode_rewards.append(total_reward)
        
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    
    print(f"Mean Reward: {mean_reward:.2f}")
    print(f"Std Reward: {std_reward:.2f}")
    
if __name__ == '__main__':
    main()

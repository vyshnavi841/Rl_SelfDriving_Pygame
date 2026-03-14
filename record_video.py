import os
from stable_baselines3 import PPO
from gymnasium.wrappers import RecordVideo

from src.environment import CarRacingEnv

def main():
    model_path = os.path.join("models", "ppo_car_agent.zip")
    video_dir = os.path.join("results", "video")
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Train the model first.")
        return
        
    # Ensure results directory exists
    os.makedirs("results", exist_ok=True)
    
    # Base environment
    env = CarRacingEnv(render_mode="rgb_array")
    
    # Wrap environment with RecordVideo
    # We set video_folder to results/
    # We will rename the output file later since RecordVideo uses its own naming convention
    env = RecordVideo(env, video_folder="results", episode_trigger=lambda x: True, name_prefix="agent_demonstration")
    
    model = PPO.load(model_path, env=env)
    
    print("Recording video of 1 episode...")
    obs, info = env.reset()
    done = False
    truncated = False
    
    while not done and not truncated:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(int(action))
        
    env.close()
    
    # Gymnasium wrapper saves as agent_demonstration-episode-0.mp4
    # Requirement: results/agent_demonstration.mp4
    recorded_file = os.path.join("results", "agent_demonstration-episode-0.mp4")
    target_file = os.path.join("results", "agent_demonstration.mp4")
    
    if os.path.exists(recorded_file):
        if os.path.exists(target_file):
            os.remove(target_file)
        os.rename(recorded_file, target_file)
        print(f"Video saved to {target_file}")
    else:
        print("Error: Video was not recorded properly.")

if __name__ == '__main__':
    main()

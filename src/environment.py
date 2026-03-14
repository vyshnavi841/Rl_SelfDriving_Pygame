import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import os
import yaml

from src.car import Car
from src.utils import load_track

class CarRacingEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.width = 800
        self.height = 600
        self.screen = None
        self.clock = None
        
        # Load config to get env_params
        config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")
        try:
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)
            self.num_rays = config.get("env_params", {}).get("num_rays", 5)
            self.max_steps = config.get("env_params", {}).get("max_steps_per_episode", 1000)
            self.ray_length = float(config.get("env_params", {}).get("ray_length", 200.0))
        except:
            self.num_rays = 5
            self.max_steps = 1000
            self.ray_length = 200.0

        # Load Track
        track_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tracks", "track_1.txt")
        self.walls = load_track(track_path)
        
        # Observation Space: ray distances + velocity
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.num_rays + 1,), dtype=np.float32
        )
        
        # Action Space: 0=No-op, 1=Accelerate, 2=Brake, 3=Left, 4=Right
        self.action_space = spaces.Discrete(5)
        
        self.car = None
        self.steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Reset car position to be safely inside the track
        # Track 1 outer: (100,100) to (700,500)
        # Track 1 inner: (200,200) to (600,400)
        # A safe spot is between y=100 and y=200, e.g., x=400, y=150, heading right (angle=0)
        self.car = Car(x=400, y=150, angle=0)
        self.car.num_rays = self.num_rays
        self.car.ray_length = self.ray_length
        self.car.ray_angles = np.linspace(-90, 90, self.num_rays).tolist()
        
        self.steps = 0
        
        obs = self._get_obs()
        info = {}
        
        if self.render_mode == "human":
            self.render()
            
        return obs, info

    def step(self, action):
        self.steps += 1
        
        # 1. Apply action
        if action == 1:
            self.car.accelerate()
        elif action == 2:
            self.car.brake()
        elif action == 3:
            self.car.turn(-1)
        elif action == 4:
            self.car.turn(1)
            
        # 2. Update state
        self.car.update()
        
        obs = self._get_obs()
        
        # 3. Calculate Reward & check Done
        reward = 0.0
        terminated = False
        truncated = False
        
        # Collision check
        if self.car.check_collision(self.walls):
            reward = -10.0
            terminated = True
        else:
            # Time penalty
            reward -= 0.01
            # Progress reward: simple proxy using speed (faster = better)
            # In a real track, checkpoints are better, but speed works for basic testing
            reward += (self.car.velocity / self.car.max_velocity) * 0.1
            
        if self.steps >= self.max_steps:
            truncated = True
            
        info = {}
        
        if self.render_mode == "human":
            self.render()
            
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        # Calculate ray distances
        distances = self.car.cast_rays(self.walls)
        
        # Normalize Distances
        norm_distances = [d / self.car.ray_length for d in distances]
        
        # Normalize Velocity
        norm_velocity = (self.car.velocity - self.car.min_velocity) / (self.car.max_velocity - self.car.min_velocity)
        # Handle division by zero edge case if max == min
        if self.car.max_velocity == self.car.min_velocity:
            norm_velocity = 0.0
            
        obs = np.array(norm_distances + [norm_velocity], dtype=np.float32)
        return obs

    def render(self):
        if self.render_mode is None:
            gym.logger.warn("You are calling render method without specifying any render mode.")
            return

        if self.screen is None:
            pygame.init()
            if self.render_mode == "human":
                pygame.display.init()
                self.screen = pygame.display.set_mode((self.width, self.height))
            else: # rgb_array
                self.screen = pygame.Surface((self.width, self.height))
            self.clock = pygame.time.Clock()

        # Draw background
        self.screen.fill((200, 200, 200)) # Light gray background
        
        # Draw track walls
        for wall in self.walls:
            wx1, wy1, wx2, wy2 = wall
            pygame.draw.line(self.screen, (0, 0, 0), (wx1, wy1), (wx2, wy2), 3)

        # Draw car and rays
        self.car.distances = self.car.cast_rays(self.walls) # Need to cast rays for visual hits
        self.car.draw(self.screen)
        
        if self.render_mode == "human":
            pygame.event.pump()
            self.clock.tick(self.metadata["render_fps"])
            pygame.display.flip()
        elif self.render_mode == "rgb_array":
            return np.transpose(np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2))

    def close(self):
        if self.screen is not None:
            pygame.display.quit()
            pygame.quit()
            self.screen = None

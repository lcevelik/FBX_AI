"""
Camera Framing Agent — PPO Reinforcement Learning for auto-framing.

Automatically track actors within 3D scene using Rule of Thirds composition.
"""

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None

try:
    from stable_baselines3 import PPO
except ImportError:
    PPO = None


if gym is not None:
    class CameraFramingEnv(gym.Env):
        """
        Custom Gymnasium environment for camera framing.
        
        Agent controls camera movement to keep actor in frame
        using cinematographic composition rules.
        """
        
        metadata = {"render_modes": ["human"]}
        
        def __init__(self, render_mode=None):
            super().__init__()
            
            # Action space: camera movement delta (x, y, z, pitch, yaw, fov)
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(6,), dtype=np.float32
            )
            
            # Observation: actor position (3) + camera position (3) + 
            # camera rotation (3) + actor screen position (2) + fov (1)
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32
            )
            
            # Episode state
            self.actor_pos = None
            self.camera_pos = None
            self.camera_rot = None
            self.fov = 50.0
            self.step_count = 0
            self.max_steps = 300
            
            self.render_mode = render_mode
        
        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            
            # Random actor starting position
            self.actor_pos = self.np_random.uniform(-5, 5, size=(3,))
            self.actor_pos[2] = 0  # Actor on ground plane
            
            # Camera starts looking at actor
            self.camera_pos = self.actor_pos + np.array([0, -5, 2])
            self.camera_rot = np.array([0, 0, 0])  # pitch, yaw, roll
            self.fov = 50.0
            self.step_count = 0
            
            obs = self._get_obs()
            return obs, {}
        
        def step(self, action):
            self.step_count += 1
            
            # Apply camera movement
            self.camera_pos += action[:3] * 0.1
            self.camera_rot += action[3:6] * 5.0  # degrees
            self.fov = np.clip(self.fov + action[5] * 2, 20, 120)
            
            # Move actor slightly (simulating real tracking)
            self.actor_pos += self.np_random.uniform(-0.05, 0.05, size=(3,))
            self.actor_pos[2] = 0
            
            # Calculate reward
            reward = self._calculate_framing_reward()
            
            # Check if done
            terminated = False
            truncated = self.step_count >= self.max_steps
            
            obs = self._get_obs()
            info = {"framing_score": reward}
            
            return obs, reward, terminated, truncated, info
        
        def _get_obs(self):
            """Assemble observation vector."""
            screen_pos = self._project_to_screen(self.actor_pos)
            
            return np.concatenate([
                self.actor_pos,           # 3
                self.camera_pos,          # 3
                self.camera_rot,          # 3
                screen_pos,               # 2
                [self.fov / 120.0],       # 1 (normalized)
            ]).astype(np.float32)
        
        def _project_to_screen(self, world_pos):
            """Project 3D world position to 2D screen coordinates (0-1)."""
            # Simple perspective projection
            rel = world_pos - self.camera_pos
            
            # Rotate by camera rotation
            pitch, yaw, _ = np.radians(self.camera_rot)
            
            # Rotate around Y axis (yaw)
            cos_y, sin_y = np.cos(yaw), np.sin(yaw)
            x = rel[0] * cos_y - rel[2] * sin_y
            z = rel[0] * sin_y + rel[2] * cos_y
            y = rel[1]
            
            # Rotate around X axis (pitch)
            cos_p, sin_p = np.cos(pitch), np.sin(pitch)
            y2 = y * cos_p - z * sin_p
            z2 = y * sin_p + z * cos_p
            
            # Perspective divide
            if z2 < 0.1:
                z2 = 0.1
            
            fov_rad = np.radians(self.fov)
            focal = 1.0 / np.tan(fov_rad / 2)
            
            screen_x = (x / z2 * focal + 1) / 2
            screen_y = (-y2 / z2 * focal + 1) / 2
            
            return np.array([screen_x, screen_y])
        
        def _calculate_framing_reward(self):
            """
            Reward for keeping actor in Rule of Thirds box.
            
            Higher reward when actor is near rule-of-thirds intersection points.
            Penalize erratic camera movements.
            """
            screen_pos = self._project_to_screen(self.actor_pos)
            
            # Rule of thirds intersection points
            thirds = [1/3, 2/3]
            
            # Find closest thirds intersection
            min_dist = float("inf")
            for tx in thirds:
                for ty in thirds:
                    dist = np.sqrt(
                        (screen_pos[0] - tx) ** 2 +
                        (screen_pos[1] - ty) ** 2
                    )
                    min_dist = min(min_dist, dist)
            
            # Reward inversely proportional to distance
            framing_reward = 1.0 / (1.0 + min_dist * 5)
            
            # Bonus for keeping actor in frame (0-1 screen space)
            in_frame = all(0 <= p <= 1 for p in screen_pos)
            frame_bonus = 0.5 if in_frame else -0.5
            
            # Penalty for being out of center third (for dynamic shots)
            center_dist = np.sqrt(
                (screen_pos[0] - 0.5) ** 2 +
                (screen_pos[1] - 0.5) ** 2
            )
            center_reward = 0.3 * (1.0 - center_dist)
            
            return framing_reward + frame_bonus + center_reward


def train_framing_agent(
    total_timesteps: int = 100000,
    learning_rate: float = 3e-4,
    model_path: str = "camera_framing_ppo",
):
    """Train the camera framing agent using PPO."""
    if gym is None:
        raise ImportError("gymnasium required. Install with: pip install gymnasium")
    if PPO is None:
        raise ImportError("stable-baselines3 required. Install with: pip install stable-baselines3")
    
    env = CameraFramingEnv()
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        verbose=1,
        tensorboard_log="./tb_logs/",
    )
    
    model.learn(total_timesteps=total_timesteps)
    model.save(model_path)
    
    return model

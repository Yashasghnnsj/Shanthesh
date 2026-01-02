# ============================================================
# RTX 4050 | PPO Disaster Evacuation (Single Script)
# ============================================================

import os
import random
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
import matplotlib.pyplot as plt
import pandas as pd

from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.results_plotter import load_results

# ============================================================
# CUDA SETUP
# ============================================================
if torch.cuda.is_available():
    torch.set_default_device("cuda")
    torch.backends.cudnn.benchmark = True
    print(f"✅ CUDA ENABLED | GPU: {torch.cuda.get_device_name(0)}")
else:
    print("❌ CUDA NOT AVAILABLE")

print("Torch:", torch.__version__)
print("CUDA:", torch.version.cuda)

# ============================================================
# ENVIRONMENT
# ============================================================
class DisasterEvacEnv(gym.Env):
    def __init__(self, grid_size=(20, 20), difficulty="medium"):
        super().__init__()
        self.grid_size = grid_size
        self.difficulty = difficulty
        self.max_steps = {"easy": 250, "medium": 180, "hard": 120}[difficulty]

        self.observation_space = spaces.Box(
            low=0, high=1, shape=(20, 20, 6), dtype=np.float32
        )
        self.action_space = spaces.Discrete(4)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.episode_fire_encounters = 0

        self.agent_pos = np.array([random.randint(3, 16), random.randint(3, 16)])

        self.walls = set()
        for i in range(5, 15):
            if i != 10:
                self.walls.add((i, 7))
                self.walls.add((i, 13))

        fires = {
            "easy": [(10, 10)],
            "medium": [(9, 9), (10, 10), (11, 11)],
            "hard": [(8, 8), (9, 9), (10, 10), (11, 11), (12, 12)],
        }
        self.hazards = fires[self.difficulty]
        self.exits = [(1, 18), (18, 1)]

        self.prev_exit_dist = None
        return self._get_obs(), {}

    def _get_obs(self):
        obs = np.zeros((20, 20, 6), dtype=np.float32)

        x, y = self.agent_pos.astype(int)
        obs[x, y, 0] = 1.0

        for h in self.hazards:
            obs[h[0], h[1], 1] = 1.0

        for e in self.exits:
            obs[e[0], e[1], 2] = 1.0

        for w in self.walls:
            obs[w[0], w[1], 3] = 1.0

        for i in range(20):
            for j in range(20):
                obs[i, j, 4] = min(
                    np.linalg.norm([i - e[0], j - e[1]]) for e in self.exits
                ) / 28.0

                obs[i, j, 5] = min(
                    np.linalg.norm([i - f[0], j - f[1]]) for f in self.hazards
                ) / 14.0

        return np.clip(obs, 0, 1)

    def step(self, action):
        self.steps += 1
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        self.agent_pos = np.clip(
            self.agent_pos + moves[action], 0, 19
        )

        reward = self._reward()
        terminated = self._done()
        truncated = self.steps >= self.max_steps

        return self._get_obs(), reward, terminated, truncated, {}

    def _reward(self):
        exit_dist = min(
            np.linalg.norm(self.agent_pos - np.array(e)) for e in self.exits
        )
        fire_dist = min(
            np.linalg.norm(self.agent_pos - np.array(f)) for f in self.hazards
        ) + 0.5

        if exit_dist < 1.5:
            return 1000.0

        reward = -0.08 * exit_dist
        reward -= 8.0 / fire_dist
        reward -= 0.02 * self.steps

        if self.prev_exit_dist is not None and exit_dist < self.prev_exit_dist:
            reward += 0.5

        self.prev_exit_dist = exit_dist
        return reward

    def _done(self):
        return min(
            np.linalg.norm(self.agent_pos - np.array(e)) for e in self.exits
        ) < 1.5

# ============================================================
# CNN FEATURE EXTRACTOR
# ============================================================
class OptimizedCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        n_channels = observation_space.shape[2]

        self.cnn = nn.Sequential(
            nn.Conv2d(n_channels, 32, 4, 2),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            sample = torch.zeros(1, n_channels, 20, 20)
            n_flatten = self.cnn(sample).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )

    def forward(self, obs):
        obs = obs.permute(0, 3, 1, 2)
        return self.linear(self.cnn(obs))

# ============================================================
# TRAINING SETUP
# ============================================================
os.makedirs("logs", exist_ok=True)
os.makedirs("best_model", exist_ok=True)

def make_env():
    return Monitor(DisasterEvacEnv("medium"))

train_env = DummyVecEnv([make_env for _ in range(4)])
eval_env = DummyVecEnv([make_env])

policy_kwargs = dict(
    features_extractor_class=OptimizedCNN,
    features_extractor_kwargs=dict(features_dim=256),
    net_arch=dict(pi=[128, 128], vf=[128, 128]),
)

model = PPO(
    "CnnPolicy",
    train_env,
    policy_kwargs=policy_kwargs,
    n_steps=512,
    batch_size=64,
    n_epochs=4,
    learning_rate=3e-4,
    gamma=0.99,
    device="cuda",
    verbose=1,
    tensorboard_log="./logs",
)

eval_callback = EvalCallback(
    eval_env,
    best_model_save_path="./best_model",
    log_path="./logs",
    eval_freq=10000,
    n_eval_episodes=5,
)

print("🚀 TRAINING STARTED")
model.learn(total_timesteps=500_000, callback=eval_callback, progress_bar=True)

model.save("C:\\Users\\Yashas H D\\Desktop\\PYTHON\\shanthesh\\models")
print("✅ TRAINING COMPLETE")

# ============================================================
# PLOT RESULTS
# ============================================================
df = load_results("./logs")
plt.plot(df["timesteps"], df["r"].rolling(50).mean())
plt.title("Episode Reward (50-ep MA)")
plt.xlabel("Timesteps")
plt.ylabel("Reward")
plt.grid(True)
plt.show()

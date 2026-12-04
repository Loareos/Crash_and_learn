import numpy as np

MAX_SPEED = 10.0
MAX_STEERING = 0.4189
MAX_LIDAR_DISTANCE = 15.0

def preprocess_observation(obs: dict, info: dict) -> np.ndarray:
    lidar = obs["lidar"]
    velocity = obs["velocity"]
    steering = obs["steering"]
    friction = info["friction_current"]
    progress = obs["progress"]

    lidar = lidar / MAX_LIDAR_DISTANCE
    velocity = np.array([velocity / MAX_SPEED], dtype=np.float32)
    steering = np.array([steering / MAX_STEERING], dtype=np.float32)
    friction = np.array([friction], dtype=np.float32)
    progress = np.array([progress], dtype=np.float32)
    features = np.concatenate([lidar, velocity, steering, friction, progress])

    return features.astype(np.float32)


def calculate_reward(obs, info, action):
    reward = 0.0
    progress_delta = info["progress_delta"][0]
    reward += progress_delta * 100.0
    reward += obs["velocity"] * 0.05
    if info["lap_complete"][0]:
        reward += 1000.0
    if info["collisions"]["wall"][0]:
        reward -= 100.0
    if info["stagnation"][0]:
        reward -= 50.0

    reward -= abs(action[1]) * 0.01
    return reward
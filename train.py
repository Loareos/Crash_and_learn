from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from environment import CrashLearnEnv
import env_simulation as env_sim

import json
import os
import random

NUM_WORKERS = 4
MAPS_DIR = "maps"
AVAILABLE_MAPS = []

for name in os.listdir(MAPS_DIR):
    folder = os.path.join(MAPS_DIR, name)
    if not os.path.isdir(folder):
        continue

    yaml_file = os.path.join(folder, f"{name}_map.yaml")

    if os.path.exists(yaml_file):
        AVAILABLE_MAPS.append(name)

AVAILABLE_MAPS.sort()

class LiveCallBack(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self):
        data = {
            "step": int(self.num_timesteps),
            "workers": []
        }

        xs = self.training_env.get_attr("current_x")
        ys = self.training_env.get_attr("current_y")
        rewards = self.training_env.get_attr("episode_reward")
        maps = self.training_env.get_attr("map_name")

        for i in range(len(xs)):
            data["workers"].append({
                "map": maps[i],
                "x": float(xs[i]),
                "y": float(ys[i]),
                "episode_reward": float(rewards[i])
            })

        with open("live_state.tmp", "w") as f:
            json.dump(data, f)
        os.replace("live_state.tmp", "live_state.json")

        return True

def make_env(map_name):
    def _init():
        return Monitor(
            CrashLearnEnv(map_name=map_name)
        )
    return _init

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    # env = Monitor(CrashLearnEnv())
    selected_maps = random.sample(
        AVAILABLE_MAPS,
        NUM_WORKERS
    )
    env = SubprocVecEnv([
        make_env(map_name)
        for map_name in selected_maps
    ])

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log="./logs",
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
    )
    model.learn(
        total_timesteps=500_000,
        callback=LiveCallBack()
    )
    model.save("models/crashlearn_ppo")
    env.close()

if __name__ == "__main__":
    main()
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from environment import CrashLearnEnv
import env_simulation as env_sim

import json
import os

class LiveCallBack(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self):
        try:
            env = self.training_env.envs[0].unwrapped
            crashed = False
            try:
                crashed = bool(env_sim.get_step_info()["collisions"]["wall"][0])
            except:
                pass
            data = {
                "reward": float(self.locals["rewards"][0]),
                "episode_reward": float(env.episode_reward),
                "step": int(self.num_timesteps),
                "x": float(env.current_x),
                "y": float(env.current_y),
                "crashed": bool(crashed),
                "terminated": bool(self.locals["dones"][0])
            }
            with open("live_state.tmp", "w") as f:
                json.dump(data, f)
            os.replace("live_state.tmp", "live_state.json")
        except Exception as e:
            print(e)

        return True


def main():

    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    env = Monitor(CrashLearnEnv())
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
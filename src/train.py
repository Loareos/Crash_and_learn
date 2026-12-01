from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from src.environment import CrashLearnEnv
import gymnasium as gym

def main():
    env = Monitor(CrashLearnEnv())
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log="./logs",
        )
    model.learn(total_timesteps=500_000)
    model.save("models/crashlearn_ppo")
    env.close()

if __name__ == "__main__":
    main()
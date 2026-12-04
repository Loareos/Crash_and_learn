import gymnasium as gym
from gymnasium import spaces
import numpy as np
import env_simulation as env_sim
from features import (
    preprocess_observation,
    calculate_reward
)

MAX_SPEED = 10.0
MAX_STEERING = 0.4189
MAX_LIDAR_DISTANCE = 15.0

NUM_CARS = 1


def check_terminated(obs: dict, info: dict) -> bool:
    status = info["agent_status"][0]
    if status == 0:
        return True
    if status == 2:
        return True
    if info["stagnation"][0]:
        return True
    return False


class CrashLearnEnv(gym.Env):
    
    metadata = {"render_mode": []}

    def __init__(self, map_name):
        super().__init__()
        self.map_name = map_name
        self.current_x = 0.0
        self.current_y = 0.0 
        self.episode_reward = 0.0
        observation_size = (
            100+
            1+
            1+
            1+
            1
        )

        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(observation_size,),
            dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(2,),
            dtype=np.float32
        )
        self.last_observation = None

    def reset(self, *, seed=None):
        super().reset(seed=seed)
        env_sim.set_map(self.map_name)
        env_sim.reset(NUM_CARS)
        obs = env_sim.get_obs(0)

        self.current_x = env_sim._get_sim()._sim.agents[0].state[0]
        self.current_y = env_sim._get_sim()._sim.agents[0].state[1]
        self.episode_reward = 0.0
        
        info = env_sim.get_step_info()
        state = preprocess_observation(obs, info)
        self.last_observation = state
        return state, info

    def step(self,action):

        action = np.asarray(action, dtype=np.float32)
        target_speed = ((action[0] + 1.0) * 0.5 * MAX_SPEED)
        steering = float(action[1] * MAX_STEERING)
        env_sim.apply_action(
            agent_id=0,
            target_speed=float(target_speed),
            steering=float(steering)
        )
        env_sim.simulation_step()
        obs = env_sim.get_obs(0)
        self.current_x = float(
            env_sim._get_sim()._sim.agents[0].state[0]
        )
        self.current_y = float(
            env_sim._get_sim()._sim.agents[0].state[1]
        )
        info = env_sim.get_step_info()
        state = preprocess_observation(obs, info)
        reward = calculate_reward(obs, info, action)
        self.episode_reward += reward
        terminated = check_terminated(obs, info)
        truncated = False
        self.last_observation = state

        return (state, reward, terminated, truncated, {})

    def render(self):
        pass

    def close(self):
        env_sim.close()
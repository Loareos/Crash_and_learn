import numpy as np
import onnxruntime as ort
import os

MAX_SPEED = 10.0
MAX_STEERING = 0.4189
MAX_LIDAR_DISTANCE = 15.0


class Agent:
    def __init__(self):
        model_path = os.path.join(os.path.dirname(__file__), "model.onnx")

        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )

    def predict(self, obs: dict, info: dict):

        lidar = obs["lidar"] / MAX_LIDAR_DISTANCE

        velocity = np.array(
            [obs["velocity"] / MAX_SPEED],
            dtype=np.float32
        )

        steering = np.array(
            [obs["steering"] / MAX_STEERING],
            dtype=np.float32
        )

        friction = np.array(
            [info["friction_current"]],
            dtype=np.float32
        )

        progress = np.array(
            [obs["progress"]],
            dtype=np.float32
        )

        features = np.concatenate([
            lidar,
            velocity,
            steering,
            friction,
            progress,
        ]).astype(np.float32)

        features = features.reshape(1, 104)

        action = self.session.run(
            None,
            {"obs": features}
        )[0]

        action_speed = float(action[0, 0])
        action_steering = float(action[0, 1])

        target_speed = (
            (action_speed + 1.0) * 0.5 * MAX_SPEED
        )

        steering = (
            action_steering * MAX_STEERING
        )

        return target_speed, steering

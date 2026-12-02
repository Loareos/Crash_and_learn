import torch
import torch.nn as nn
from stable_baselines3 import PPO


class PPOWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()

        self.features_extractor = model.policy.features_extractor
        self.mlp_extractor = model.policy.mlp_extractor
        self.action_net = model.policy.action_net

    def forward(
        self,
        lidar,
        velocity,
        steering,
        progress,
        lap_count,
    ):
        observations = {
            "lidar": lidar,
            "velocity": velocity,
            "steering": steering,
            "progress": progress,
            "lap_count": lap_count,
        }

        # Même prétraitement que Stable-Baselines3.
        # Pour nos Box spaces, cela revient principalement
        # à conserver les tenseurs float32.
        observations = {
            key: value.float()
            for key, value in observations.items()
        }

        # Extraction des features
        features = self.features_extractor(observations)

        # Partie actor du PPO
        latent_pi, _ = self.mlp_extractor(features)

        # Sortie brute du réseau d'action
        action = self.action_net(latent_pi)

        # Bornes des actions du simulateur
        speed = torch.clamp(
            action[:, 0:1],
            -2.0,
            10.0,
        )

        steering = torch.clamp(
            action[:, 1:2],
            -0.4189,
            0.4189,
        )

        return torch.cat([speed, steering], dim=1)


# --------------------------------------------------
# Chargement du modèle entraîné
# --------------------------------------------------

model = PPO.load("models/crashlearn_ppo")
model.policy.eval()

wrapper = PPOWrapper(model)
wrapper.eval()

# --------------------------------------------------
# Entrées fictives pour tracer le réseau
# --------------------------------------------------

dummy_lidar = torch.zeros(1, 100, dtype=torch.float32)
dummy_velocity = torch.zeros(1, 1, dtype=torch.float32)
dummy_steering = torch.zeros(1, 1, dtype=torch.float32)
dummy_progress = torch.zeros(1, 1, dtype=torch.float32)
dummy_lap_count = torch.zeros(1, 1, dtype=torch.float32)


# --------------------------------------------------
# Export ONNX
# --------------------------------------------------

torch.onnx.export(
    wrapper,
    (
        dummy_lidar,
        dummy_velocity,
        dummy_steering,
        dummy_progress,
        dummy_lap_count,
    ),
    "submission/model.onnx",
    input_names=[
        "lidar",
        "velocity",
        "steering",
        "progress",
        "lap_count",
    ],
    output_names=[
        "action",
    ],
    dynamic_axes={
        "lidar": {0: "batch"},
        "velocity": {0: "batch"},
        "steering": {0: "batch"},
        "progress": {0: "batch"},
        "lap_count": {0: "batch"},
        "action": {0: "batch"},
    },
    opset_version=18,
)

print("ONNX model exported to submission/model.onnx")
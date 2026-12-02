import torch
import torch.nn as nn
from stable_baselines3 import PPO


class PPOWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()

        self.features_extractor = model.policy.features_extractor
        self.mlp_extractor = model.policy.mlp_extractor
        self.action_net = model.policy.action_net

    def forward(self, obs):
        features = self.features_extractor(obs)
        latent_pi, _ = self.mlp_extractor(features)
        action = self.action_net(latent_pi)
        
        return action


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

dummy_obs = torch.zeros(1, 104, dtype=torch.float32)

# --------------------------------------------------
# Export ONNX
# --------------------------------------------------

torch.onnx.export(
    wrapper,
    dummy_obs,
    "submission/model.onnx",
    input_names=["obs"],
    output_names=["action"],
    dynamic_axes={
        "obs": {0: "batch"},
        "action": {0: "batch"},
    },
    opset_version=17,
)

print("ONNX model exported to submission/model.onnx")
import torch

class AddGaussianNoise:
    def __init__(self, severity: int = 1):
        self.severity = severity
        self.std_map = {
            1: 0.02,
            2: 0.05,
            3: 0.08,
            4: 0.12,
            5: 0.16,
        }

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        std = self.std_map.get(self.severity, 0.05)
        noise = torch.randn_like(tensor) * std
        corrupted = tensor + noise
        return torch.clamp(corrupted, 0.0, 1.0)
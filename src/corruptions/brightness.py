import torch

class AdjustBrightness:
    def __init__(self, severity: int = 1):
        self.severity = severity
        self.factor_map = {
            1: 0.9,
            2: 0.75,
            3: 0.6,
            4: 0.45,
            5: 0.3,
        }

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        factor = self.factor_map.get(self.severity, 0.75)
        corrupted = tensor * factor
        return torch.clamp(corrupted, 0.0, 1.0)
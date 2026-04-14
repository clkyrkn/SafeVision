import torch

class ApplyOcclusion:
    def __init__(self, severity: int = 1):
        self.severity = severity
        self.size_ratio_map = {
            1: 0.10,
            2: 0.18,
            3: 0.26,
            4: 0.34,
            5: 0.42,
        }

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        _, h, w = tensor.shape
        ratio = self.size_ratio_map.get(self.severity, 0.18)

        occ_h = max(1, int(h * ratio))
        occ_w = max(1, int(w * ratio))

        top = (h - occ_h) // 2
        left = (w - occ_w) // 2

        corrupted = tensor.clone()
        corrupted[:, top:top + occ_h, left:left + occ_w] = 0.0
        return corrupted
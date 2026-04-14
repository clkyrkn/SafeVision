from torchvision.transforms import GaussianBlur

class ApplyBlur:
    def __init__(self, severity: int = 1):
        self.severity = severity
        self.kernel_map = {
            1: 3,
            2: 5,
            3: 7,
            4: 9,
            5: 11,
        }
        kernel_size = self.kernel_map.get(self.severity, 5)
        self.blur = GaussianBlur(kernel_size=kernel_size, sigma=(0.1, 2.0))

    def __call__(self, tensor):
        return self.blur(tensor)
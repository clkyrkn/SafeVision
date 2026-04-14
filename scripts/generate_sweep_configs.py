import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import yaml

def create_config(corruption: str, severity: int):
    config = {
        "seed": 42,
        "dataset": {
            "name": "gtsrb",
            "image_size": 224,
            "batch_size": 64,
            "num_workers": 4
        },
        "model": {
            "name": "resnet18",
            "num_classes": 43,
            "pretrained": True
        },
        "evaluation": {
            "corruption": corruption,
            "severity": severity,
            "output_dir": f"outputs/{corruption}_s{severity}"
        }
    }

    return config


def main():
    config_dir = Path("configs")
    config_dir.mkdir(parents=True, exist_ok=True)

    corruptions = ["blur", "noise", "brightness", "occlusion"]
    severities = [1, 2, 3, 4, 5]

    for corruption in corruptions:
        for severity in severities:
            config = create_config(corruption, severity)
            output_path = config_dir / f"{corruption}_s{severity}.yaml"

            with open(output_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(config, f, sort_keys=False)

            print(f"Created {output_path}")


if __name__ == "__main__":
    main()
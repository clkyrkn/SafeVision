import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import subprocess

def main():
    corruptions = ["blur", "noise", "brightness", "occlusion"]
    severities = [1, 2, 3, 4, 5]

    for corruption in corruptions:
        for severity in severities:
            config_path = Path(f"configs/{corruption}_s{severity}.yaml")

            if not config_path.exists():
                print(f"Skipping missing config: {config_path}")
                continue

            print(f"\nRunning: corruption={corruption}, severity={severity}")
            subprocess.run(
                ["python", "scripts/run_eval.py", "--config", str(config_path)],
                check=True
            )


if __name__ == "__main__":
    main()
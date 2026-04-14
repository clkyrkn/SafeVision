import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import os
import json
import torch
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from src.utils.config import load_config
from src.data.gtsrb_loader import get_gtsrb_dataloaders
from src.models.model_loader import get_model
from src.evaluation.calibration import expected_calibration_error


def evaluate(model, dataloader, device):
    model.eval()

    all_preds = []
    all_labels = []
    all_confidences = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            confidences, preds = torch.max(probs, dim=1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_confidences.extend(confidences.cpu().numpy().tolist())

    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    avg_confidence = sum(all_confidences) / len(all_confidences)
    ece = expected_calibration_error(all_confidences, all_preds, all_labels, n_bins=10)

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "avg_confidence": avg_confidence,
        "ece": ece
    }


def main():
    config = load_config("configs/baseline.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    _, test_loader = get_gtsrb_dataloaders(
        image_size=config["dataset"]["image_size"],
        batch_size=config["dataset"]["batch_size"],
        num_workers=config["dataset"]["num_workers"]
    )

    model = get_model(
        model_name=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=config["model"]["pretrained"]
    )

    checkpoint_path = Path("outputs/fine_tuning/best_resnet18_gtsrb_layer4_fc.pth")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)

    metrics = evaluate(model, test_loader, device)

    output_dir = Path(config["evaluation"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "metrics.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print("Evaluation complete.")
    print(json.dumps(metrics, indent=4))


if __name__ == "__main__":
    main()
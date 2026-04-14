import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import argparse
import json
import torch
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from src.utils.config import load_config
from src.data.gtsrb_loader import get_gtsrb_dataloaders
from src.models.model_loader import get_model
from src.evaluation.calibration import expected_calibration_error


def evaluate(model, dataloader, device, corruption: str, severity: int):
    model.eval()

    all_preds = []
    all_labels = []
    all_confidences = []
    sample_records = []

    sample_index = 0

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            confidences, preds = torch.max(probs, dim=1)

            preds_list = preds.cpu().numpy().tolist()
            labels_list = labels.cpu().numpy().tolist()
            confidences_list = confidences.cpu().numpy().tolist()

            all_preds.extend(preds_list)
            all_labels.extend(labels_list)
            all_confidences.extend(confidences_list)

            for pred, label, conf in zip(preds_list, labels_list, confidences_list):
                sample_records.append({
                    "sample_index": sample_index,
                    "true_label": label,
                    "pred_label": pred,
                    "confidence": conf,
                    "correct": int(pred == label),
                    "corruption": corruption,
                    "severity": severity
                })
                sample_index += 1

    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    avg_confidence = sum(all_confidences) / len(all_confidences)
    ece = expected_calibration_error(all_confidences, all_preds, all_labels, n_bins=10)

    metrics = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "avg_confidence": avg_confidence,
        "ece": ece
    }

    return metrics, sample_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    args = parser.parse_args()

    config = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    corruption = config["evaluation"]["corruption"]
    severity = config["evaluation"]["severity"]

    _, test_loader = get_gtsrb_dataloaders(
        image_size=config["dataset"]["image_size"],
        batch_size=config["dataset"]["batch_size"],
        num_workers=config["dataset"]["num_workers"],
        corruption=corruption,
        severity=severity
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

    metrics, sample_records = evaluate(model, test_loader, device, corruption, severity)

    output_dir = Path(config["evaluation"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics["corruption"] = corruption
    metrics["severity"] = severity

    output_path = output_dir / "metrics.json"
    samples_path = output_dir / "sample_predictions.csv"
    pd.DataFrame(sample_records).to_csv(samples_path, index=False)
    print(f"Saved sample predictions to {samples_path}")
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print("Evaluation complete.")
    print(json.dumps(metrics, indent=4))


if __name__ == "__main__":
    main()
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="Path to sample_predictions.csv")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)

    output_dir = input_path.parent
    failures = df[df["correct"] == 0].copy()

    # En yüksek confidence ile yapılan yanlışlar
    high_conf_wrong = failures.sort_values(by="confidence", ascending=False).head(20)
    high_conf_wrong_path = output_dir / "high_confidence_wrong.csv"
    high_conf_wrong.to_csv(high_conf_wrong_path, index=False)

    # Sınıf bazlı hata sayısı
    class_failure_counts = failures.groupby("true_label").size().reset_index(name="failure_count")
    class_failure_counts = class_failure_counts.sort_values(by="failure_count", ascending=False)
    class_failure_counts_path = output_dir / "class_failure_counts.csv"
    class_failure_counts.to_csv(class_failure_counts_path, index=False)

    # Predict edilen yanlış sınıf dağılımı
    pred_failure_counts = failures.groupby("pred_label").size().reset_index(name="predicted_failure_count")
    pred_failure_counts = pred_failure_counts.sort_values(by="predicted_failure_count", ascending=False)
    pred_failure_counts_path = output_dir / "predicted_failure_counts.csv"
    pred_failure_counts.to_csv(pred_failure_counts_path, index=False)

    print(f"Saved high-confidence wrong predictions to {high_conf_wrong_path}")
    print(f"Saved class failure counts to {class_failure_counts_path}")
    print(f"Saved predicted failure counts to {pred_failure_counts_path}")


if __name__ == "__main__":
    main()
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import json
import pandas as pd
import matplotlib.pyplot as plt


def load_metrics(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_all_metrics(outputs_dir: Path) -> pd.DataFrame:
    rows = []

    for metrics_path in outputs_dir.glob("*/metrics.json"):
        metrics = load_metrics(metrics_path)

        folder_name = metrics_path.parent.name

        row = {
            "condition": folder_name,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "avg_confidence": metrics["avg_confidence"],
            "ece": metrics.get("ece", None),
            "corruption": metrics.get("corruption", "none"),
            "severity": metrics.get("severity", 0),
        }

        rows.append(row)

    if not rows:
        raise ValueError("No metrics.json files found in outputs directory.")

    df = pd.DataFrame(rows)

    if "baseline" in df["condition"].values:
        df.loc[df["condition"] == "baseline", "condition"] = "clean"

    clean_rows = df[df["corruption"] == "none"]
    if clean_rows.empty:
        clean_rows = df[df["condition"] == "clean"]

    if clean_rows.empty:
        raise ValueError("No clean baseline found in summary data.")

    clean_row = clean_rows.iloc[0]

    df["accuracy_drop"] = clean_row["accuracy"] - df["accuracy"]
    df["macro_f1_drop"] = clean_row["macro_f1"] - df["macro_f1"]
    df["confidence_drop"] = clean_row["avg_confidence"] - df["avg_confidence"]

    if pd.notna(clean_row["ece"]):
        df["ece_increase"] = df["ece"] - clean_row["ece"]
    else:
        df["ece_increase"] = None

    df = df.sort_values(by=["corruption", "severity", "condition"]).reset_index(drop=True)

    return df


def save_summary(df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "summary.csv"
    json_path = output_dir / "summary.json"

    df.to_csv(csv_path, index=False)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(df.to_dict(orient="records"), f, indent=4)

    print(f"Saved summary CSV to {csv_path}")
    print(f"Saved summary JSON to {json_path}")


def plot_bar_for_severity_2(df: pd.DataFrame, metric: str, output_path: Path, title: str):
    filtered = df[(df["severity"] == 2) | (df["corruption"] == "none")].copy()

    filtered["label"] = filtered.apply(
        lambda row: "clean" if row["corruption"] == "none" else f"{row['corruption']}_s{row['severity']}",
        axis=1
    )

    plt.figure(figsize=(10, 5))
    plt.bar(filtered["label"], filtered[metric])
    plt.title(title)
    plt.ylabel(metric)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print(f"Saved plot to {output_path}")


def plot_severity_curves(df: pd.DataFrame, metric: str, output_path: Path, title: str):
    plt.figure(figsize=(10, 5))

    corruption_types = [c for c in df["corruption"].unique() if c != "none"]

    for corruption in corruption_types:
        sub = df[df["corruption"] == corruption].sort_values("severity")
        plt.plot(sub["severity"], sub[metric], marker="o", label=corruption)

    plt.title(title)
    plt.xlabel("Severity")
    plt.ylabel(metric)
    plt.xticks([1, 2, 3, 4, 5])
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print(f"Saved plot to {output_path}")


def main():
    outputs_dir = Path("outputs")
    summary_dir = outputs_dir / "summary"

    df = collect_all_metrics(outputs_dir)
    print(df)

    save_summary(df, summary_dir)

    plot_bar_for_severity_2(
        df,
        metric="accuracy",
        output_path=summary_dir / "accuracy_comparison_severity2.png",
        title="Accuracy Comparison (Clean + Severity 2)"
    )

    plot_bar_for_severity_2(
        df,
        metric="macro_f1",
        output_path=summary_dir / "macro_f1_comparison_severity2.png",
        title="Macro F1 Comparison (Clean + Severity 2)"
    )

    plot_bar_for_severity_2(
        df,
        metric="avg_confidence",
        output_path=summary_dir / "confidence_comparison_severity2.png",
        title="Average Confidence Comparison (Clean + Severity 2)"
    )

    plot_bar_for_severity_2(
        df,
        metric="ece",
        output_path=summary_dir / "ece_comparison_severity2.png",
        title="ECE Comparison (Clean + Severity 2)"
    )

    plot_severity_curves(
        df,
        metric="accuracy",
        output_path=summary_dir / "accuracy_vs_severity.png",
        title="Accuracy vs Severity"
    )

    plot_severity_curves(
        df,
        metric="macro_f1",
        output_path=summary_dir / "macro_f1_vs_severity.png",
        title="Macro F1 vs Severity"
    )

    plot_severity_curves(
        df,
        metric="avg_confidence",
        output_path=summary_dir / "confidence_vs_severity.png",
        title="Average Confidence vs Severity"
    )

    plot_severity_curves(
        df,
        metric="ece",
        output_path=summary_dir / "ece_vs_severity.png",
        title="ECE vs Severity"
    )


if __name__ == "__main__":
    main()
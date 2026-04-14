# SafeVision

SafeVision is a reproducible computer vision robustness toolkit for evaluating image classification models under common image corruptions and distribution shifts.

## Goal

The project aims to measure how reliable a vision model remains when inputs are degraded by perturbations such as:

- Gaussian noise
- Blur
- Brightness shift
- Occlusion

The first version focuses on:

- **Dataset:** GTSRB
- **Task:** Image classification
- **Model:** ResNet18
- **Metrics:** Accuracy, Macro F1, Average Confidence, ECE
- **Interface:** CLI + Streamlit dashboard

## Planned Features

- Baseline evaluation on clean data
- Corruption-based robustness testing with severity levels
- Confidence and calibration analysis
- Failure case inspection
- Exportable plots and reports
- Interactive Streamlit dashboard

## Project Structure

```text
SafeVision/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
├── src/
├── scripts/
├── app/
├── outputs/
├── examples/
└── tests/
# SafeVision

**SafeVision** is a computer vision robustness and calibration analysis toolkit for traffic sign classification under visual corruptions.

It evaluates how a fine-tuned image classification model behaves under common distribution shifts such as **blur**, **brightness changes**, **Gaussian noise**, and **occlusion**. In addition to standard performance metrics, it analyzes **confidence calibration** and **failure patterns** through an interactive **Streamlit dashboard**.

---

## Dashboard Preview

### Overview
![SafeVision dashboard overview](assets/dashboard_overview.png)

### Failure Analysis
![SafeVision failure analysis view](assets/failure_analysis_view.png)

---

## Highlights

- Fine-tuned **ResNet18** on **GTSRB**
- Robustness evaluation under:
  - Gaussian blur
  - Brightness shift
  - Gaussian noise
  - Occlusion
- Severity sweep across levels **1 to 5**
- Metrics:
  - Accuracy
  - Macro F1
  - Average Confidence
  - Expected Calibration Error (**ECE**)
- Failure analysis:
  - High-confidence wrong predictions
  - Class-level failure counts
  - Predicted failure counts
- Interactive **Streamlit dashboard**

---

## Why this project?

Strong clean accuracy alone is not enough for safety-critical vision systems.  
Models should also be evaluated for:

- robustness under degraded inputs
- confidence behavior under corruption
- calibration reliability
- class-dependent failure patterns

SafeVision was built as a lightweight and reproducible toolkit for this purpose.

---

## Method

### 1. Baseline training
A pretrained **ResNet18** model is adapted for the **43-class GTSRB** traffic sign classification task.

### 2. Fine-tuning
The model is first trained with the classifier head only, then improved through partial fine-tuning of deeper layers.

### 3. Corruption evaluation
The fine-tuned model is evaluated on corrupted versions of the GTSRB test set under multiple corruption types and severity levels.

### 4. Calibration analysis
For each condition, SafeVision computes **Expected Calibration Error (ECE)** to measure whether confidence remains trustworthy under degradation.

### 5. Failure analysis
The toolkit records sample-level predictions and identifies:
- high-confidence wrong predictions
- class-dependent failure patterns
- dominant incorrect predicted classes

---

## Main Findings

The current experiments show a clear pattern:

- **Blur** and **brightness shift** have relatively small impact on both performance and calibration.
- **Noise** and **occlusion** cause strong degradation in:
  - accuracy
  - macro F1
  - confidence reliability
  - calibration
- Under severe noise and occlusion, the model can produce **high-confidence misclassifications**
- Failure patterns are not random:
  - some true classes are much more vulnerable than others
  - some corruptions cause the model to collapse toward a smaller set of predicted classes

---

## Example Results

### Clean baseline
- Accuracy: **0.9060**
- Macro F1: **0.8438**
- Avg Confidence: **0.9403**
- ECE: **0.0343**

### Severity-2 comparison

| Condition | Accuracy | Macro F1 | Avg Confidence | ECE |
|---|---:|---:|---:|---:|
| Clean | 0.9060 | 0.8438 | 0.9403 | 0.0343 |
| Blur s2 | 0.8989 | 0.8397 | 0.9320 | 0.0338 |
| Brightness s2 | 0.9016 | 0.8328 | 0.9351 | 0.0344 |
| Noise s2 | 0.4234 | 0.3409 | 0.7484 | 0.3251 |
| Occlusion s2 | 0.4591 | 0.3378 | 0.7300 | 0.2708 |

---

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
└── assets/
```

---

## Installation

```bash
git clone https://github.com/clkyrkn/SafeVision.git
cd SafeVision

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

### Train classifier head only
```bash
python scripts/train_model.py
```

### Fine-tune deeper layers
```bash
python scripts/fine_tune_model.py
```

### Run clean baseline evaluation
```bash
python scripts/run_baseline.py
```

### Run a single corruption evaluation
```bash
python scripts/run_eval.py --config configs/noise_s2.yaml
```

### Generate sweep configs
```bash
python scripts/generate_sweep_configs.py
```

### Run full severity sweep
```bash
python scripts/run_severity_sweep.py
```

### Summarize results and generate plots
```bash
python scripts/summarize_results.py
```

### Run failure analysis
```bash
python scripts/analyze_failures.py --input outputs/noise_s2/sample_predictions.csv
```

### Launch dashboard
```bash
streamlit run app/streamlit_app.py
```

---

## Failure Analysis Outputs

For selected evaluated conditions, SafeVision can generate:

- `high_confidence_wrong.csv`
- `class_failure_counts.csv`
- `predicted_failure_counts.csv`

These outputs help inspect not only whether the model fails, but also **how** it fails.

---

## Future Work

Possible next improvements:

- reliability diagrams
- class-wise robustness visualization
- corrupted sample viewer
- model comparison (e.g. ResNet18 vs MobileNet)
- cleaner dashboard styling and richer visual analytics

---

## Tech Stack

- Python
- PyTorch
- Torchvision
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit

---

## Author

Developed by **Yarkin Colak**.
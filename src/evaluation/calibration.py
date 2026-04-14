import numpy as np


def expected_calibration_error(confidences, predictions, labels, n_bins: int = 10) -> float:
    """
    Computes Expected Calibration Error (ECE).

    Args:
        confidences: list or array of confidence scores
        predictions: list or array of predicted class indices
        labels: list or array of true class indices
        n_bins: number of bins for calibration

    Returns:
        ece: float
    """
    confidences = np.array(confidences)
    predictions = np.array(predictions)
    labels = np.array(labels)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]

        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(predictions[in_bin] == labels[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return float(ece)
from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np


def evaluate_predictions(
    predictions: Iterable[str],
    groundtruths: Iterable[str | Sequence[str]],
    is_classification: bool,
) -> tuple[float, float | None]:
    """Return accuracy and macro-F1 for classification-style option selection."""
    accs = []
    recalls = defaultdict(list)
    precisions = defaultdict(list)

    for prediction, groundtruth in zip(predictions, groundtruths):
        prediction = prediction.strip()
        if isinstance(groundtruth, list):
            normalized_groundtruth = [gt.strip() for gt in groundtruth]
            is_correct = prediction in normalized_groundtruth
            recall_key = normalized_groundtruth[0] if normalized_groundtruth else ""
        else:
            normalized_groundtruth = groundtruth.strip()
            is_correct = prediction == normalized_groundtruth
            recall_key = normalized_groundtruth

        accs.append(is_correct)
        if is_classification:
            recalls[recall_key].append(is_correct)
            precisions[prediction].append(is_correct)

    accuracy = float(np.mean(accs)) if accs else 0.0
    if not is_classification:
        return accuracy, None

    f1s = []
    for label in recalls:
        precision = float(np.mean(precisions[label])) if label in precisions else 1.0
        recall = float(np.mean(recalls[label]))
        if precision + recall == 0:
            f1s.append(0.0)
        else:
            f1s.append(2 * precision * recall / (precision + recall))

    return accuracy, float(np.mean(f1s)) if f1s else 0.0

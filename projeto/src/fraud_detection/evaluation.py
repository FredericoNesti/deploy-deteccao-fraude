import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class FraudEvaluator:
    """ROC-AUC/AP usam probabilidades; métricas de decisão usam um limiar fixo."""

    def __init__(self, threshold: float = 0.5):
        if not 0 < threshold < 1:
            raise ValueError("O limiar deve estar entre 0 e 1.")
        self.threshold = threshold

    def evaluate(self, target, probabilities) -> dict:
        predictions = (np.asarray(probabilities) >= self.threshold).astype(int)
        return {
            "roc_auc": float(roc_auc_score(target, probabilities)),
            "average_precision": float(average_precision_score(target, probabilities)),
            "precision": float(precision_score(target, predictions, zero_division=0)),
            "recall": float(recall_score(target, predictions, zero_division=0)),
            "f1": float(f1_score(target, predictions, zero_division=0)),
            "threshold": self.threshold,
            "confusion_matrix": confusion_matrix(target, predictions, labels=[0, 1]).tolist(),
        }

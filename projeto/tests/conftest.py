import pandas as pd
import pytest
from sklearn.datasets import make_classification

from fraud_detection.config import FEATURES


@pytest.fixture
def transactions():
    x, y = make_classification(
        n_samples=1000, n_features=30, n_informative=8, weights=[0.85, 0.15], random_state=42
    )
    frame = pd.DataFrame(x, columns=FEATURES)
    frame["Time"] = frame["Time"].abs() * 3600
    frame["Amount"] = frame["Amount"].abs() * 100
    frame["Class"] = y
    return frame

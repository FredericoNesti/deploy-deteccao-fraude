import pandas as pd
import pytest
import yaml
from sklearn.datasets import make_classification

from fraud_detection.api.service import Settings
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


@pytest.fixture
def api_environment(tmp_path, transactions):
    configs, data, output = (tmp_path / name for name in ("configs", "data", "artifacts"))
    configs.mkdir()
    data.mkdir()
    (configs / "random_forest.yaml").write_text(
        yaml.safe_dump(
            {
                "model_type": "random_forest",
                "n_estimators": 5,
                "n_jobs": 1,
            }
        )
    )
    manifest = configs / "serving.yaml"
    manifest.write_text("models: {}\n")
    transactions.to_csv(data / "train.csv", index=False)
    # Um conjunto separado para testar o modelo carregado, sem ajustar o estimador.
    transactions.iloc[::3].to_csv(data / "test.csv", index=False)
    return Settings(configs, data, output, manifest)

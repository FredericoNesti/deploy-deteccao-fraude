from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
TARGET = "Class"
MODEL_NAMES = ("random_forest", "adaboost", "catboost", "xgboost", "lightgbm", "lightgbm_cv")


@dataclass(frozen=True)
class TrainingConfig:
    """Parâmetros do notebook; validação equivale a 20% do conjunto sem teste."""

    data_path: Path = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
    output_dir: Path = PROJECT_ROOT / "artifacts"
    models: tuple[str, ...] = ("random_forest", "adaboost")
    random_state: int | None = 2018
    test_size: float = 0.20
    valid_size: float = 0.20
    n_estimators: int = 100
    max_rounds: int = 1000
    early_stopping: int = 50
    folds: int = 5
    n_jobs: int = 4
    threshold: float = 0.5

    def __post_init__(self):
        if not self.models or set(self.models) - set(MODEL_NAMES):
            raise ValueError(f"Escolha modelos entre: {', '.join(MODEL_NAMES)}")
        if not 0 < self.test_size < 1 or not 0 < self.valid_size < 1:
            raise ValueError("As frações de teste e validação devem estar entre 0 e 1.")
        if not 0 < self.threshold < 1:
            raise ValueError("O limiar deve estar entre 0 e 1.")
        if min(self.n_estimators, self.max_rounds, self.early_stopping) < 1 or self.folds < 2:
            raise ValueError("Iterações devem ser positivas e folds deve ser >= 2.")

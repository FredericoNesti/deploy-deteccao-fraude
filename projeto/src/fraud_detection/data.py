import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from fraud_detection.config import FEATURES, TARGET, TrainingConfig

logger = logging.getLogger(__name__)


class KaggleDownloader:
    """Baixa apenas creditcard.csv usando a biblioteca oficial KaggleHub."""

    dataset = "mlg-ulb/creditcardfraud"

    def download(self, destination: Path, force: bool = False) -> Path:
        destination = Path(destination)
        target = destination / "creditcard.csv"
        if target.is_file() and not force:
            logger.info("Reutilizando %s", target)
            return target
        destination.mkdir(parents=True, exist_ok=True)
        # Mantém também o cache do Kaggle dentro da pasta de dados ignorada.
        os.environ.setdefault("KAGGLEHUB_CACHE", str(destination.resolve() / ".kagglehub"))
        import kagglehub

        logger.info("Baixando %s para %s", self.dataset, target)
        try:
            source = Path(
                kagglehub.dataset_download(
                    self.dataset, path="creditcard.csv", force_download=force
                )
            )
        except Exception as exc:
            raise RuntimeError(
                "Não foi possível baixar os dados do Kaggle. Verifique a conexão e, se "
                "solicitado, aceite os termos do dataset e configure KAGGLE_API_TOKEN "
                "ou ~/.kaggle/kaggle.json."
            ) from exc
        # Uma falha durante a cópia não substitui um CSV existente por arquivo parcial.
        with TemporaryDirectory(dir=destination) as temporary:
            staged = Path(temporary) / "creditcard.csv"
            shutil.copyfile(source, staged)
            staged.replace(target)
        return target


@dataclass
class DataSplit:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


class CreditCardDataset:
    """Valida o contrato dos dados e cria partições estratificadas reproduzíveis."""

    @staticmethod
    def validate(frame: pd.DataFrame, labeled: bool = True) -> pd.DataFrame:
        columns = FEATURES + ([TARGET] if labeled else [])
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(f"Colunas ausentes: {', '.join(sorted(missing))}")
        selected = frame.loc[:, columns]
        if selected.empty:
            raise ValueError("O arquivo não contém transações.")
        if not all(pd.api.types.is_numeric_dtype(selected[c]) for c in columns):
            raise ValueError("As colunas devem conter valores numéricos.")
        if not np.isfinite(selected.to_numpy(dtype=float)).all():
            raise ValueError("Os dados contêm valores nulos ou infinitos.")
        if labeled and set(selected[TARGET].unique()) != {0, 1}:
            raise ValueError("Class deve conter as duas classes: 0 e 1.")
        return selected

    def load(self, path: Path) -> pd.DataFrame:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Dados ausentes em {path}. Execute: fraude download")
        return self.validate(pd.read_csv(path))

    def split(self, frame: pd.DataFrame, config: TrainingConfig) -> DataSplit:
        try:
            train, test = train_test_split(
                frame,
                test_size=config.test_size,
                random_state=config.random_state,
                stratify=frame[TARGET],
            )
            train, valid = train_test_split(
                train,
                test_size=config.valid_size,
                random_state=config.random_state,
                stratify=train[TARGET],
            )
        except ValueError as exc:
            raise ValueError(
                "Não há exemplos suficientes por classe para dividir os dados."
            ) from exc
        if any(set(part[TARGET].unique()) != {0, 1} for part in (train, valid, test)):
            raise ValueError("Cada partição precisa conter as duas classes; use mais exemplos.")
        return DataSplit(train, valid, test)

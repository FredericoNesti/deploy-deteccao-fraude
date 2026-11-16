import json
import logging
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd

from fraud_detection.config import TARGET, TrainingConfig
from fraud_detection.data import CreditCardDataset
from fraud_detection.evaluation import FraudEvaluator
from fraud_detection.models import ModelTrainer

logger = logging.getLogger(__name__)


class FraudTrainingPipeline:
    """Compara na validação e avalia somente o vencedor no teste reservado."""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.dataset = CreditCardDataset()
        self.trainer = ModelTrainer(config)
        self.evaluator = FraudEvaluator(config.threshold)

    def run(self) -> dict:
        frame = self.dataset.load(self.config.data_path)
        split = self.dataset.split(frame, self.config)
        output = self.config.output_dir
        output.mkdir(parents=True, exist_ok=True)
        results, best_model, best_score = {}, None, -1.0
        packages = {"pandas", "numpy", "scikit-learn", "joblib", "deteccao-fraude"}
        for name in self.config.models:
            if name in ("catboost", "xgboost"):
                packages.add(name)
            elif name.startswith("lightgbm"):
                packages.add("lightgbm")
        for name in dict.fromkeys(self.config.models):
            logger.info("Treinando %s", name)
            model, cross_validation = self.trainer.train(name, split.train, split.valid)
            metrics = self.evaluator.evaluate(split.valid[TARGET], model.predict_proba(split.valid))
            results[name] = {"validation": metrics, **cross_validation}
            pd.DataFrame(
                {
                    "feature": model.features,
                    "importance": model.feature_importances,
                }
            ).sort_values("importance", ascending=False).to_csv(
                output / f"{name}_feature_importance.csv", index=False
            )
            # Average Precision é mais informativa no conjunto fortemente desbalanceado.
            if metrics["average_precision"] > best_score:
                best_model, best_score = model, metrics["average_precision"]
        report = {
            "config": asdict(self.config),
            "split_rows": {k: len(getattr(split, k)) for k in ("train", "valid", "test")},
            "class_counts": {
                k: getattr(split, k)[TARGET].value_counts().to_dict()
                for k in ("train", "valid", "test")
            },
            "selection_metric": "validation.average_precision",
            "models": results,
            "best_model": best_model.name,
            "test": self.evaluator.evaluate(
                split.test[TARGET], best_model.predict_proba(split.test)
            ),
            "versions": {
                "python": platform.python_version(),
                **{package: version(package) for package in sorted(packages)},
            },
        }
        joblib.dump(best_model, output / "model.joblib")
        (output / "metrics.json").write_text(
            json.dumps(report, indent=2, default=str, ensure_ascii=False), encoding="utf-8"
        )
        return report


class FraudPredictor:
    """Carrega o modelo exportado e mantém a mesma ordem de features do treino."""

    def __init__(self, model_path: Path):
        self.model = joblib.load(model_path)

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        features = CreditCardDataset.validate(frame, labeled=False)
        probabilities = self.model.predict_proba(features)
        return pd.DataFrame(
            {
                "fraud_probability": probabilities,
                "prediction": (probabilities >= self.model.threshold).astype(int),
            },
            index=frame.index,
        )

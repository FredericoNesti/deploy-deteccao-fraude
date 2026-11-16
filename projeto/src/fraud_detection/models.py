from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from fraud_detection.config import FEATURES, TARGET, TrainingConfig
from fraud_detection.evaluation import FraudEvaluator


class ModelFactory:
    """Centraliza os algoritmos e hiperparâmetros extraídos do notebook."""

    def __init__(self, config: TrainingConfig):
        self.config = config

    def create(self, name: str):
        c = self.config
        common = {"random_state": c.random_state, "n_jobs": c.n_jobs}
        try:
            if name == "random_forest":
                return RandomForestClassifier(n_estimators=c.n_estimators, **common)
            if name == "adaboost":
                # SAMME.R foi removido do sklearn; a implementação atual usa SAMME.
                return AdaBoostClassifier(
                    n_estimators=c.n_estimators, learning_rate=0.8, random_state=c.random_state
                )
            if name == "catboost":
                from catboost import CatBoostClassifier

                return CatBoostClassifier(
                    iterations=min(500, c.max_rounds),
                    learning_rate=0.02,
                    depth=12,
                    eval_metric="AUC",
                    random_seed=c.random_state,
                    bagging_temperature=0.2,
                    thread_count=c.n_jobs,
                    verbose=False,
                    allow_writing_files=False,
                )
            if name == "xgboost":
                from xgboost import XGBClassifier

                return XGBClassifier(
                    n_estimators=c.max_rounds,
                    learning_rate=0.039,
                    max_depth=2,
                    subsample=0.8,
                    colsample_bytree=0.9,
                    objective="binary:logistic",
                    eval_metric="auc",
                    early_stopping_rounds=c.early_stopping,
                    **common,
                )
            if name in ("lightgbm", "lightgbm_cv"):
                from lightgbm import LGBMClassifier

                if name == "lightgbm":
                    return LGBMClassifier(
                        n_estimators=c.max_rounds,
                        objective="binary",
                        learning_rate=0.05,
                        num_leaves=7,
                        max_depth=4,
                        min_child_samples=100,
                        max_bin=100,
                        subsample=0.9,
                        subsample_freq=1,
                        colsample_bytree=0.7,
                        min_child_weight=0,
                        scale_pos_weight=150,
                        verbosity=-1,
                        **common,
                    )
                return LGBMClassifier(
                    n_estimators=2 * c.max_rounds,
                    objective="binary",
                    learning_rate=0.01,
                    num_leaves=80,
                    colsample_bytree=0.98,
                    subsample=0.78,
                    reg_alpha=0.04,
                    reg_lambda=0.073,
                    subsample_for_bin=50,
                    min_split_gain=0.025,
                    min_child_weight=40,
                    min_child_samples=510,
                    verbosity=-1,
                    **common,
                )
        except ImportError as exc:
            raise RuntimeError(
                f"O modelo {name} requer dependências extras. Execute: pip install -e '.[boosting]'"
            ) from exc
        raise ValueError(f"Modelo desconhecido: {name}")


@dataclass
class FraudModel:
    """Um estimador ou ensemble dos folds com o mesmo contrato de inferência."""

    name: str
    estimators: list
    features: tuple[str, ...] = tuple(FEATURES)
    threshold: float = 0.5

    def predict_proba(self, frame) -> np.ndarray:
        x = frame.loc[:, list(self.features)]
        return np.mean([model.predict_proba(x)[:, 1] for model in self.estimators], axis=0)

    def predict(self, frame) -> np.ndarray:
        return (self.predict_proba(frame) >= self.threshold).astype(int)

    @property
    def feature_importances(self) -> np.ndarray:
        return np.mean([model.feature_importances_ for model in self.estimators], axis=0)


class ModelTrainer:
    """Treina sem acesso ao teste; early stopping recebe apenas a validação."""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.factory = ModelFactory(config)

    def _fit(self, name, train, valid):
        model = self.factory.create(name)
        options = {}
        if name.startswith("lightgbm"):
            from lightgbm import early_stopping, log_evaluation

            patience = self.config.early_stopping * (2 if name == "lightgbm" else 1)
            options = {
                "eval_set": [(valid[FEATURES], valid[TARGET])],
                "eval_metric": "auc",
                "callbacks": [early_stopping(patience, verbose=False), log_evaluation(0)],
            }
        elif name in ("xgboost", "catboost"):
            options = {"eval_set": [(valid[FEATURES], valid[TARGET])], "verbose": False}
            if name == "catboost":
                options["early_stopping_rounds"] = self.config.early_stopping
        model.fit(train[FEATURES], train[TARGET], **options)
        return model

    def train(self, name, train, valid) -> tuple[FraudModel, dict]:
        if name != "lightgbm_cv":
            model = self._fit(name, train, valid)
            return FraudModel(name, [model], threshold=self.config.threshold), {}
        if train[TARGET].value_counts().min() < self.config.folds:
            raise ValueError("Cada classe do treino precisa ter ao menos um exemplo por fold.")
        splitter = StratifiedKFold(
            n_splits=self.config.folds, shuffle=True, random_state=self.config.random_state
        )
        estimators, scores = [], []
        oof = np.zeros(len(train))
        evaluator = FraudEvaluator(self.config.threshold)
        for train_idx, valid_idx in splitter.split(train[FEATURES], train[TARGET]):
            fold_train, fold_valid = train.iloc[train_idx], train.iloc[valid_idx]
            model = self._fit(name, fold_train, fold_valid)
            estimators.append(model)
            oof[valid_idx] = model.predict_proba(fold_valid[FEATURES])[:, 1]
            scores.append(evaluator.evaluate(fold_valid[TARGET], oof[valid_idx]))
        # Importâncias e predições vêm dos modelos de cada fold, não de um clf externo.
        return FraudModel(name, estimators, threshold=self.config.threshold), {
            "folds": scores,
            "out_of_fold": evaluator.evaluate(train[TARGET], oof),
        }

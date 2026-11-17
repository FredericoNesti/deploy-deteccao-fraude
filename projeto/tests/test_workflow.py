import json
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_detection.cli import main
from fraud_detection.config import FEATURES, TrainingConfig
from fraud_detection.data import CreditCardDataset, KaggleDownloader
from fraud_detection.evaluation import FraudEvaluator
from fraud_detection.models import ModelTrainer
from fraud_detection.pipeline import FraudPredictor, FraudTrainingPipeline


def test_split_has_no_overlap_and_is_reproducible(transactions):
    dataset, config = CreditCardDataset(), TrainingConfig()
    split = dataset.split(transactions, config)
    repeat = dataset.split(transactions, config)
    parts = [set(getattr(split, name).index) for name in ("train", "valid", "test")]
    assert [len(part) for part in parts] == [640, 160, 200]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    assert set.union(*parts) == set(transactions.index)
    for name in ("train", "valid", "test"):
        part = getattr(split, name)
        assert abs(part.Class.mean() - transactions.Class.mean()) < 0.02
        pd.testing.assert_frame_equal(part, getattr(repeat, name))


@pytest.mark.parametrize("problem", ["missing_column", "null", "infinite", "text", "one_class"])
def test_dataset_contract(transactions, problem):
    if problem == "missing_column":
        transactions = transactions.drop(columns="V1")
    elif problem == "null":
        transactions.loc[0, "V1"] = np.nan
    elif problem == "infinite":
        transactions.loc[0, "V1"] = np.inf
    elif problem == "text":
        transactions["V1"] = "invalid"
    else:
        transactions["Class"] = 0
    with pytest.raises(ValueError):
        CreditCardDataset.validate(transactions)


def test_auc_uses_probabilities_instead_of_thresholded_predictions():
    metrics = FraudEvaluator().evaluate([0, 1, 0, 1], [0.1, 0.4, 0.2, 0.3])
    assert metrics["roc_auc"] == 1
    assert metrics["average_precision"] == 1
    assert metrics["recall"] == 0
    assert metrics["confusion_matrix"] == [[2, 0], [2, 0]]


def test_download_is_idempotent_and_force_replaces_atomically(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    source.write_text("Time,Class\n1,0\n")
    destination = tmp_path / "data"
    monkeypatch.setenv("KAGGLEHUB_CACHE", str(tmp_path / "cache"))
    with patch("kagglehub.dataset_download", return_value=str(source)) as download:
        downloader = KaggleDownloader()
        result = downloader.download(destination)
        assert result.read_bytes() == source.read_bytes()
        downloader.download(destination)
        assert download.call_count == 1
        downloader.download(destination, force=True)
        assert download.call_count == 2
        download.side_effect = RuntimeError("connection failed")
        with pytest.raises(RuntimeError, match="Kaggle"):
            downloader.download(destination, force=True)
        assert result.read_bytes() == source.read_bytes()


def test_pipeline_export_reload_and_cli_predictions(tmp_path, transactions):
    path = tmp_path / "creditcard.csv"
    transactions.to_csv(path, index=False)
    output = tmp_path / "artifacts"
    config = TrainingConfig(data_path=path, output_dir=output, n_estimators=5, n_jobs=1)
    report = FraudTrainingPipeline(config).run()
    assert report["best_model"] in config.models
    assert "test" not in report["models"][report["best_model"]]
    assert 0 <= report["test"]["average_precision"] <= 1
    saved = json.loads((output / "metrics.json").read_text())
    assert saved["split_rows"] == {"train": 640, "valid": 160, "test": 200}
    model = joblib.load(output / "model.joblib")
    # Inferência aceita transações sem Class e reordena as features pelo contrato salvo.
    batch = transactions.loc[:9, list(reversed(FEATURES))]
    predictions = FraudPredictor(output / "model.joblib").predict(batch)
    np.testing.assert_allclose(predictions.fraud_probability, model.predict_proba(batch))
    assert predictions.prediction.isin([0, 1]).all()
    batch.to_csv(tmp_path / "batch.csv", index=False)
    assert (
        main(
            [
                "predict",
                "--input",
                str(tmp_path / "batch.csv"),
                "--model-path",
                str(output / "model.joblib"),
                "--output",
                str(tmp_path / "predictions.csv"),
            ]
        )
        == 0
    )
    assert len(pd.read_csv(tmp_path / "predictions.csv")) == 10


@pytest.mark.parametrize(
    "name,package",
    [
        ("catboost", "catboost"),
        ("xgboost", "xgboost"),
        ("lightgbm", "lightgbm"),
        ("lightgbm_cv", "lightgbm"),
    ],
)
def test_boosting_models_fit_and_predict(transactions, name, package):
    pytest.importorskip(package)
    config = TrainingConfig(max_rounds=3, early_stopping=2, folds=2, n_jobs=1)
    split = CreditCardDataset().split(transactions, config)
    model, details = ModelTrainer(config).train(name, split.train, split.valid)
    probabilities = model.predict_proba(split.test)
    assert probabilities.shape == (len(split.test),)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert model.feature_importances.shape == (30,)
    if name == "lightgbm_cv":
        assert len(model.estimators) == len(details["folds"]) == 2
        assert "out_of_fold" in details


def test_eda_generates_tables_and_figures(tmp_path, transactions):
    from fraud_detection.eda import ExploratoryAnalysis

    ExploratoryAnalysis().run(transactions, tmp_path)
    assert (tmp_path / "feature_distributions.png").stat().st_size > 0
    assert (tmp_path / "correlation.png").stat().st_size > 0
    hourly = pd.read_csv(tmp_path / "hourly_statistics.csv")
    assert hourly["count"].sum() == len(transactions)
    assert "Hour" not in transactions.columns


def test_cli_trains_each_yaml_without_http_and_preserves_unique_bundles(tmp_path, transactions):
    import yaml

    data = tmp_path / "creditcard.csv"
    transactions.to_csv(data, index=False)
    output = tmp_path / "bundles"
    names = []
    for index, threshold in enumerate((0.5, 0.8), start=1):
        config = tmp_path / f"random_forest-v{index}.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "model_type": "random_forest",
                    "n_estimators": index * 2,
                    "n_jobs": 1,
                    "random_state": None,
                    "threshold": threshold,
                }
            )
        )
        assert (
            main(
                [
                    "train",
                    "--config",
                    str(config),
                    "--data-path",
                    str(data),
                    "--output-dir",
                    str(output),
                ]
            )
            == 0
        )
    bundles = list((output / "random_forest").iterdir())
    assert len(bundles) == 2
    for bundle in bundles:
        metadata = json.loads((bundle / "metadata.json").read_text())
        resolved = yaml.safe_load((bundle / "configuration.yaml").read_text())
        name = metadata["model_file"]
        assert f"-n{resolved['n_estimators']}-seednull-t" in name
        assert metadata["threshold"] == resolved["threshold"]
        assert joblib.load(bundle / name).threshold == resolved["threshold"]
        names.append(name)
    assert len(set(names)) == 2

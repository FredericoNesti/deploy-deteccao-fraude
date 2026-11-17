import json
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from fraud_detection.api.app import create_app
from fraud_detection.config import FEATURES


@pytest.mark.parametrize(
    "payload,status",
    [
        ("payload.json", 200),
        ("payload_fraude.json", 200),
        ("payload_limiar.json", 200),
        ("payload_sem_v1.json", 422),
        ("payload_tipo_invalido.json", 422),
        ("payload_json_quebrado.json", 422),
    ],
)
def test_example_payloads(api_environment, trained, payload, status):
    content = (Path(__file__).resolve().parents[1] / "examples" / payload).read_bytes()
    with TestClient(create_app(api_environment)) as client:
        response = client.post(
            "/v1/predict", content=content, headers={"Content-Type": "application/json"}
        )
        assert response.status_code == status, response.text
        if status == 200:
            expected_threshold = json.loads(content).get("threshold", 0.9)
            assert response.json()["threshold"] == expected_threshold
        else:
            assert response.json()["error"]["code"] == "validation_error"


@pytest.fixture
def trained(api_environment):
    with TestClient(create_app(api_environment)) as client:
        response = client.post(
            "/v1/train",
            json={
                "model_type": "random_forest",
                "configuration_artifact": "random_forest.yaml",
                "dataset": "train.csv",
            },
        )
        assert response.status_code == 201, response.text
        assert client.get("/health/ready").status_code == 503  # Treinar não promove o modelo.
    result = response.json()
    api_environment.manifest_path.write_text(
        yaml.safe_dump(
            {
                "models": {"random_forest": result["artifact_directory"]},
            }
        )
    )
    return result


def test_liveness_and_readiness_without_artifact(api_environment):
    with patch("fraud_detection.api.service.FraudTrainingPipeline.run") as train:
        with TestClient(create_app(api_environment)) as client:
            for path in ("/health", "/health/live"):
                assert client.get(path).json()["status"] == "alive"
            response = client.get("/health/ready")
            assert response.status_code == 503
            assert response.json() == {"status": "not_ready", "loaded_models": []}
            assert client.get("/v1/models/random_forest").status_code == 503
        train.assert_not_called()


def test_train_bundle_and_known_inference(api_environment, trained, transactions):
    from pathlib import Path

    bundle = Path(trained["artifact_directory"])
    metadata = json.loads((bundle / "metadata.json").read_text())
    assert metadata["threshold"] == 0.9
    assert metadata["features"] == FEATURES
    assert {metadata["model_file"], "metadata.json", "configuration.yaml", "metrics.json"} <= set(
        trained["files"]
    )
    frame = transactions.loc[[0], FEATURES]
    expected = float(
        joblib.load(
            bundle / json.loads((bundle / "metadata.json").read_text())["model_file"]
        ).predict_proba(frame)[0]
    )
    with TestClient(create_app(api_environment)) as client:
        assert client.get("/health/ready").status_code == 200
        assert (
            client.get("/v1/models/random_forest").json()["model_version"]
            == trained["model_version"]
        )
        body = {
            "model_type": "random_forest",
            "configuration_artifact": "random_forest.yaml",
            "transaction": frame.iloc[0].to_dict(),
        }
        response = client.post("/v1/predict", json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["threshold"] == 0.9
        assert result["fraud_probability"] == pytest.approx(expected)
        assert result["prediction"] == int(expected >= 0.9)
        assert result["model_version"] == trained["model_version"]
        changed = client.post("/v1/predict", json={**body, "threshold": 0.1}).json()
        assert changed["fraud_probability"] == result["fraud_probability"]
        assert changed["prediction"] == int(expected >= 0.1)
        assert client.get("/v1/models/random_forest").json()["threshold"] == 0.9
        with patch("fraud_detection.api.service.FraudTrainingPipeline.run") as training:
            response = client.post(
                "/v1/test",
                json={
                    "model_type": "random_forest",
                    "configuration_artifact": "random_forest.yaml",
                    "dataset": "test.csv",
                    "threshold": 0.3,
                },
            )
            assert response.status_code == 200, response.text
            assert response.json()["metrics"]["threshold"] == 0.3
            assert response.json()["rows"] == 334
            training.assert_not_called()


@pytest.mark.parametrize("threshold", [-1, 0, 1, 1.1, "0.9", True, None])
def test_invalid_threshold_is_rejected(api_environment, threshold):
    with TestClient(create_app(api_environment)) as client:
        response = client.post(
            "/v1/train",
            json={
                "model_type": "random_forest",
                "configuration_artifact": "random_forest.yaml",
                "threshold": threshold,
            },
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"


@pytest.mark.parametrize("mutation", ["missing", "text", "boolean", "negative", "extra"])
def test_invalid_transactions(api_environment, transactions, mutation):
    transaction = transactions.loc[0, FEATURES].to_dict()
    if mutation == "missing":
        del transaction["V1"]
    elif mutation == "text":
        transaction["V1"] = "1.0"
    elif mutation == "boolean":
        transaction["V1"] = True
    elif mutation == "negative":
        transaction["Amount"] = -1
    else:
        transaction["Class"] = 1
    with TestClient(create_app(api_environment)) as client:
        response = client.post(
            "/v1/predict",
            json={
                "model_type": "random_forest",
                "configuration_artifact": "random_forest.yaml",
                "transaction": transaction,
            },
        )
        assert response.status_code == 422


def test_configuration_and_path_errors(api_environment, trained):
    with TestClient(create_app(api_environment)) as client:
        base = {"model_type": "random_forest", "configuration_artifact": "random_forest.yaml"}
        assert client.post("/v1/test", json={**base, "dataset": "../train.csv"}).status_code == 422
        assert client.post("/v1/test", json={**base, "dataset": "missing.csv"}).status_code == 404
        assert (
            client.post(
                "/v1/test",
                json={
                    **base,
                    "model_type": "adaboost",
                    "dataset": "test.csv",
                },
            ).status_code
            == 409
        )
        config_path = api_environment.config_dir / "random_forest.yaml"
        config_path.write_text("model_type: random_forest\nn_estimators: 99\n")
        assert client.post("/v1/test", json={**base, "dataset": "test.csv"}).status_code == 409


def test_corrupt_artifact_is_not_loaded(api_environment, trained):
    from pathlib import Path

    (
        Path(trained["artifact_directory"])
        / next(name for name in trained["files"] if name.endswith(".joblib"))
    ).write_bytes(b"corrupt")
    with patch("fraud_detection.api.service.joblib.load") as load:
        with TestClient(create_app(api_environment)) as client:
            assert client.get("/health/live").status_code == 200
            assert client.get("/health/ready").status_code == 503
        load.assert_not_called()


def test_explicit_training_threshold(api_environment):
    with TestClient(create_app(api_environment)) as client:
        response = client.post(
            "/v1/train",
            json={
                "model_type": "random_forest",
                "configuration_artifact": "random_forest.yaml",
                "dataset": "train.csv",
                "threshold": 0.65,
            },
        )
        assert response.status_code == 201
        assert response.json()["test_metrics"]["threshold"] == 0.65


def test_training_with_null_random_state(api_environment):
    from pathlib import Path

    config_path = api_environment.config_dir / "random_forest.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["random_state"] = None
    config_path.write_text(yaml.safe_dump(config))
    with TestClient(create_app(api_environment)) as client:
        response = client.post(
            "/v1/train",
            json={
                "model_type": "random_forest",
                "configuration_artifact": "random_forest.yaml",
                "dataset": "train.csv",
            },
        )
        assert response.status_code == 201, response.text
    bundle = Path(response.json()["artifact_directory"])
    assert yaml.safe_load((bundle / "configuration.yaml").read_text())["random_state"] is None
    assert json.loads((bundle / "metrics.json").read_text())["config"]["random_state"] is None
    assert (
        joblib.load(bundle / json.loads((bundle / "metadata.json").read_text())["model_file"])
        .estimators[0]
        .random_state
        is None
    )


def test_unique_model_filenames_include_configuration(api_environment):
    config_path = api_environment.config_dir / "random_forest.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["random_state"] = None
    config_path.write_text(yaml.safe_dump(config))
    names = []
    with TestClient(create_app(api_environment)) as client:
        for _ in range(2):
            response = client.post(
                "/v1/train",
                json={
                    "model_type": "random_forest",
                    "configuration_artifact": "random_forest.yaml",
                    "dataset": "train.csv",
                    "threshold": 0.65,
                },
            )
            assert response.status_code == 201, response.text
            result = response.json()
            bundle = Path(result["artifact_directory"])
            metadata = json.loads((bundle / "metadata.json").read_text())
            name = metadata["model_file"]
            assert name == f"random_forest-n5-seednull-t0p65-{result['model_version']}.joblib"
            assert name in result["files"] and (bundle / name).is_file()
            assert not (bundle / "model.joblib").exists()
            names.append(name)
    assert len(set(names)) == 2


def test_legacy_bundle_without_model_filename(api_environment, trained):
    bundle = Path(trained["artifact_directory"])
    path = bundle / "metadata.json"
    metadata = json.loads(path.read_text())
    (bundle / metadata.pop("model_file")).rename(bundle / "model.joblib")
    path.write_text(json.dumps(metadata))
    with TestClient(create_app(api_environment)) as client:
        assert client.get("/health/ready").status_code == 200
        assert client.get("/v1/models/random_forest").json()["model_file"] == "model.joblib"


def test_openapi_defines_routes_and_default_threshold(api_environment):
    with TestClient(create_app(api_environment)) as client:
        schema = client.get("/openapi.json").json()
        assert {"/v1/train", "/v1/predict", "/v1/test", "/health", "/health/ready"} <= set(
            schema["paths"]
        )
        for name in ("TrainRequest", "PredictRequest", "TestRequest"):
            assert (
                schema["components"]["schemas"][name]["properties"]["threshold"]["default"] == 0.9
            )


def test_non_finite_features_are_rejected():
    from fraud_detection.api.schemas import Transaction

    with pytest.raises(ValueError):
        Transaction(**dict.fromkeys(FEATURES, np.inf))

"""Contrato HTTP completo e regressão com transações reais reservadas do dataset."""

import hashlib
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from fraud_detection.api.app import create_app
from fraud_detection.api.schemas import (
    ErrorResponse,
    HealthResponse,
    ModelMetadata,
    PredictionResponse,
    TrainResponse,
)
from fraud_detection.api.schemas import (
    TestResponse as EvaluationResponse,
)
from fraud_detection.config import FEATURES, MODEL_NAMES

FIXTURES = Path(__file__).parent / "fixtures"
BASE = {"model_type": "random_forest", "configuration_artifact": "random_forest.yaml"}


def assert_contract(response, status, schema):
    assert response.status_code == status, response.text
    assert response.headers["content-type"] == "application/json"
    body = response.json()
    schema.model_validate(body, strict=True)
    assert set(body) == set(schema.model_fields)
    return body


def test_real_dataset_provenance_and_independent_examples():
    provenance = json.loads((FIXTURES / "provenance.json").read_text())
    for name, checksum in provenance["files_sha256"].items():
        assert hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest() == checksum
    indices = provenance["row_indices_zero_based"]
    assert not set(indices["training"]) & set(indices["examples"])
    train = pd.read_csv(FIXTURES / "creditcard_train.csv")
    examples = pd.read_csv(FIXTURES / "creditcard_examples.csv")
    assert train.Class.value_counts().to_dict() == {0: 200, 1: 200}
    assert examples.Class.tolist() == [0, 1]
    assert list(examples.columns) == [*FEATURES, "Class"]
    assert train.merge(examples, on=FEATURES).empty


def test_complete_lifecycle_with_real_fraud_and_non_fraud(api_environment):
    for source, target in [
        ("creditcard_train.csv", "train.csv"),
        ("creditcard_examples.csv", "test.csv"),
    ]:
        shutil.copyfile(FIXTURES / source, api_environment.data_dir / target)
    # Modelo pequeno, determinístico e ajustado somente nas 400 linhas de treino.
    (api_environment.config_dir / "random_forest.yaml").write_text(
        yaml.safe_dump({"model_type": "random_forest", "n_estimators": 32, "n_jobs": 1})
    )
    with TestClient(create_app(api_environment)) as client:
        for path in ("/health", "/health/live"):
            assert assert_contract(client.get(path), 200, HealthResponse) == {
                "status": "alive",
                "loaded_models": [],
            }
        assert_contract(client.get("/health/ready"), 503, HealthResponse)
        trained = assert_contract(
            client.post("/v1/train", json={**BASE, "dataset": "train.csv"}),
            201,
            TrainResponse,
        )
        assert_contract(client.get("/health/ready"), 503, HealthResponse)
        assert_contract(client.get("/v1/models/random_forest"), 503, ErrorResponse)

    bundle = Path(trained["artifact_directory"])
    api_environment.manifest_path.write_text(
        yaml.safe_dump({"models": {"random_forest": str(bundle)}})
    )
    metadata_file = json.loads((bundle / "metadata.json").read_text())
    model = joblib.load(bundle / metadata_file["model_file"])
    examples = pd.read_csv(FIXTURES / "creditcard_examples.csv")
    with TestClient(create_app(api_environment)) as client:
        assert assert_contract(client.get("/health/ready"), 200, HealthResponse) == {
            "status": "ready",
            "loaded_models": ["random_forest"],
        }
        metadata = assert_contract(client.get("/v1/models/random_forest"), 200, ModelMetadata)
        assert metadata["features"] == FEATURES
        assert metadata["model_version"] == trained["model_version"]
        with patch("fraud_detection.api.service.FraudTrainingPipeline.run") as train:
            for _, row in examples.iterrows():
                response = client.post(
                    "/v1/predict",
                    json={
                        **BASE,
                        "transaction": row[FEATURES].to_dict(),
                    },
                )
                result = assert_contract(response, 200, PredictionResponse)
                assert result["model_version"] == trained["model_version"]
                assert result["model_type"] == "random_forest"
                assert result["threshold"] == 0.9
                assert 0 <= result["fraud_probability"] <= 1
                assert result["fraud_probability"] == pytest.approx(
                    model.predict_proba(pd.DataFrame([row[FEATURES]]))[0]
                )
                assert result["prediction"] == int(row.Class)
                assert result["decision"] == ("fraud" if row.Class else "not_fraud")
            evaluated = assert_contract(
                client.post("/v1/test", json={**BASE, "dataset": "test.csv"}),
                200,
                EvaluationResponse,
            )
            assert evaluated["rows"] == 2
            assert evaluated["model_version"] == trained["model_version"]
            assert evaluated["metrics"]["confusion_matrix"] == [[1, 0], [0, 1]]
            assert evaluated["metrics"]["threshold"] == 0.9
            assert evaluated["metrics"]["roc_auc"] == 1
            assert evaluated["metrics"]["average_precision"] == 1
            train.assert_not_called()


@pytest.mark.parametrize("endpoint", ["train", "predict", "test"])
@pytest.mark.parametrize(
    "mutation",
    [
        "missing_model",
        "unknown_model",
        "missing_config",
        "path_config",
        "extra",
        "threshold_zero",
        "threshold_one",
        "threshold_string",
        "threshold_bool",
        "threshold_null",
        "missing_payload",
        "path_dataset",
    ],
)
def test_request_contract_on_all_operations(api_environment, endpoint, mutation):
    body = {**BASE}
    if endpoint == "predict":
        body["transaction"] = dict.fromkeys(FEATURES, 0)
    else:
        body["dataset"] = "train.csv"
    if mutation == "missing_model":
        del body["model_type"]
    elif mutation == "unknown_model":
        body["model_type"] = "unsupported"
    elif mutation == "missing_config":
        del body["configuration_artifact"]
    elif mutation == "path_config":
        body["configuration_artifact"] = "../random_forest.yaml"
    elif mutation == "extra":
        body["unexpected"] = 1
    elif mutation.startswith("threshold_"):
        body["threshold"] = {
            "zero": 0,
            "one": 1,
            "string": "0.9",
            "bool": True,
            "null": None,
        }[mutation.removeprefix("threshold_")]
    elif mutation == "missing_payload":
        if endpoint == "train":
            # No treino o dataset é opcional; JSON sem corpo é inválido nas três rotas.
            body = None
        else:
            del body["transaction" if endpoint == "predict" else "dataset"]
    else:
        body["dataset"] = "../train.csv"
    with TestClient(create_app(api_environment)) as client:
        result = assert_contract(client.post(f"/v1/{endpoint}", json=body), 422, ErrorResponse)
        assert result["error"]["code"] == "validation_error"


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("invalid", [None, True, "1.0"])
def test_every_feature_requires_a_number(api_environment, feature, invalid):
    transaction = {**dict.fromkeys(FEATURES, 0), feature: invalid}
    with TestClient(create_app(api_environment)) as client:
        result = assert_contract(
            client.post(
                "/v1/predict",
                json={
                    **BASE,
                    "transaction": transaction,
                },
            ),
            422,
            ErrorResponse,
        )
        assert result["error"]["code"] == "validation_error"


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_every_feature_rejects_non_finite_values(feature, value):
    from fraud_detection.api.schemas import Transaction

    with pytest.raises(ValueError):
        Transaction(**{**dict.fromkeys(FEATURES, 0), feature: value})


@pytest.mark.parametrize(
    "status,code,case",
    [
        (404, "file_not_found", "missing_config"),
        (404, "file_not_found", "missing_dataset"),
        (409, "model_type_mismatch", "mismatch"),
        (409, "training_busy", "busy"),
        (422, "invalid_configuration", "bad_yaml"),
        (422, "invalid_configuration", "wrong_extension"),
        (422, "invalid_data", "invalid_dataset"),
        (500, "internal_error", "internal"),
    ],
)
def test_error_envelopes(api_environment, status, code, case):
    body = {**BASE, "dataset": "train.csv"}
    if case == "missing_config":
        body["configuration_artifact"] = "missing.yaml"
    elif case == "missing_dataset":
        body["dataset"] = "missing.csv"
    elif case == "mismatch":
        body["model_type"] = "adaboost"
    elif case == "bad_yaml":
        (api_environment.config_dir / "random_forest.yaml").write_text("invalid: [")
    elif case == "wrong_extension":
        (api_environment.config_dir / "config.txt").write_text("model_type: random_forest")
        body["configuration_artifact"] = "config.txt"
    elif case == "invalid_dataset":
        (api_environment.data_dir / "train.csv").write_text("Time,Class\n0,0\n")
    with TestClient(create_app(api_environment), raise_server_exceptions=False) as client:
        lock = client.app.state.service.training_lock
        if case == "busy":
            lock.acquire()
        try:
            if case == "internal":
                with patch(
                    "fraud_detection.api.service.FraudTrainingPipeline.run",
                    side_effect=RuntimeError("private diagnostic"),
                ):
                    response = client.post("/v1/train", json=body)
                assert "private diagnostic" not in response.text
            else:
                response = client.post("/v1/train", json=body)
            assert assert_contract(response, status, ErrorResponse)["error"]["code"] == code
        finally:
            if case == "busy":
                lock.release()


def test_documented_routes_and_http_errors(api_environment):
    with TestClient(create_app(api_environment)) as client:
        for path in ("/docs", "/redoc"):
            assert client.get(path).status_code == 200
        schema = client.get("/openapi.json").json()
        routes = {
            "/health": ("get", "HealthResponse", "200"),
            "/health/live": ("get", "HealthResponse", "200"),
            "/health/ready": ("get", "HealthResponse", "200"),
            "/v1/models/{model_type}": ("get", "ModelMetadata", "200"),
            "/v1/models": ("get", "ModelListResponse", "200"),
            "/v1/train": ("post", "TrainResponse", "201"),
            "/v1/predict": ("post", "PredictionResponse", "200"),
            "/v1/test": ("post", "TestResponse", "200"),
        }
        assert set(schema["paths"]) == set(routes)
        for path, (method, model, status) in routes.items():
            responses = schema["paths"][path][method]["responses"]
            assert responses[status]["content"]["application/json"]["schema"] == {
                "$ref": f"#/components/schemas/{model}",
            }
        for model in ("TrainRequest", "PredictRequest", "TestRequest"):
            contract = schema["components"]["schemas"][model]
            assert contract["additionalProperties"] is False
            field = contract["properties"]["model_type"]
            choices = next(item["enum"] for item in field.get("anyOf", [field]) if "enum" in item)
            assert set(choices) == set(MODEL_NAMES)
            assert contract["properties"]["threshold"]["default"] == 0.9
        transaction = schema["components"]["schemas"]["Transaction"]
        assert set(transaction["required"]) == set(FEATURES)
        assert transaction["additionalProperties"] is False
        for response, status in [(client.get("/unknown"), 404), (client.get("/v1/train"), 405)]:
            assert assert_contract(response, status, ErrorResponse)["error"]["code"] == "http_error"
        assert_contract(client.get("/v1/models/unknown"), 404, ErrorResponse)

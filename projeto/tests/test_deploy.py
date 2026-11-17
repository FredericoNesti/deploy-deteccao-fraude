import importlib.util
import io
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_generated_parameters_wire_all_template_inputs():
    template = json.loads((ROOT / "infra/containerapp.json").read_text())
    generator = module("azure_parameters")
    environment = {
        name: f"value-{name}"
        for name in (
            "AZURE_CONTAINER_APP_NAME",
            "AZURE_LOCATION",
            "AZURE_CONTAINERAPPS_ENVIRONMENT_ID",
            "AZURE_RUNTIME_IDENTITY_ID",
            "AZURE_RUNTIME_CLIENT_ID",
            "IMAGE",
            "ACR_SERVER",
            "MODEL_STORAGE_ACCOUNT_URL",
            "MODEL_STORAGE_CONTAINER",
            "GITHUB_SHA",
        )
    }
    receipt = {"manifest_blob": "releases/commit/serving.json", "manifest_sha256": "a" * 64}
    generated = generator.parameters(receipt, environment)["parameters"]
    assert set(generated) == set(template["parameters"])
    assert generated["image"]["value"] == environment["IMAGE"]
    assert generated["manifestSha256"]["value"] == receipt["manifest_sha256"]
    first = generator.parameters({**receipt, "default_model_name": "rf-v1"}, environment)
    second = generator.parameters({**receipt, "default_model_name": "rf-v2"}, environment)
    assert first["parameters"]["revisionSuffix"] != second["parameters"]["revisionSuffix"]
    assert first == generator.parameters({**receipt, "default_model_name": "rf-v1"}, environment)
    referenced = set(re.findall(r"parameters\('([^']+)'\)", json.dumps(template)))
    assert referenced <= set(template["parameters"])
    app = template["resources"][0]["properties"]
    assert app["configuration"]["activeRevisionsMode"] == "Single"
    assert "traffic" not in app["configuration"]["ingress"]
    for probe in app["template"]["containers"][0]["probes"]:
        assert 1 <= probe["failureThreshold"] <= 10  # Limite da API ARM utilizada.


def test_smoke_rejects_old_healthy_release_and_checks_all_aliases(monkeypatch):
    smoke = module("smoke_release")
    commit = "a" * 40
    manifest = {
        "models": {
            "rf-v1": {"model_version": "v1", "files": {"first.joblib": "1" * 64}},
            "rf-v2": {"model_version": "v2", "files": {"second.joblib": "2" * 64}},
        }
    }
    metadata = [
        {
            "model_name": "rf-v1",
            "model_version": "v1",
            "model_file": "first.joblib",
            "model_sha256": "1" * 64,
            "threshold": 0.5,
        },
        {
            "model_name": "rf-v2",
            "model_version": "v2",
            "model_file": "second.joblib",
            "model_sha256": "2" * 64,
            "threshold": 0.8,
        },
    ]
    requests = []

    class Response(io.BytesIO):
        def __init__(self, body, release):
            super().__init__(json.dumps(body).encode())
            self.headers = {"X-Release-Commit": release}

    def opener(request, timeout):
        requests.append(request)
        if request.full_url.endswith("/health/ready"):
            return Response({"status": "ready", "loaded_models": ["rf-v1", "rf-v2"]}, commit)
        if request.full_url.endswith("/v1/models"):
            return Response({"models": metadata}, commit)
        body = json.loads(request.data)
        return Response(
            {
                "model_name": body["model_name"],
                "model_version": manifest["models"][body["model_name"]]["model_version"],
                "fraud_probability": 0.1,
                "prediction": 0,
            },
            commit,
        )

    monkeypatch.setattr(smoke, "urlopen", opener)
    smoke.check("https://example.invalid", commit, manifest, {"transaction": {"Time": 0}})
    bodies = [json.loads(request.data) for request in requests if request.data]
    assert [body["model_name"] for body in bodies] == ["rf-v1", "rf-v2"]
    assert [body["threshold"] for body in bodies] == [0.5, 0.8]

    monkeypatch.setattr(
        smoke,
        "urlopen",
        lambda *_args, **_kwargs: Response(
            {"status": "ready", "loaded_models": ["rf-v1", "rf-v2"]},
            "b" * 40,
        ),
    )
    with pytest.raises(ValueError, match="outra release"):
        smoke.check("https://example.invalid", commit, manifest, {"transaction": {}})


def test_smoke_rejects_model_with_wrong_checksum(monkeypatch):
    smoke = module("smoke_release")

    def response(url, commit, body=None):
        if url.endswith("/health/ready"):
            return {"status": "ready", "loaded_models": ["rf-v1"]}
        return {
            "models": [
                {
                    "model_name": "rf-v1",
                    "model_version": "v1",
                    "model_file": "model.joblib",
                    "model_sha256": "bad",
                }
            ]
        }

    monkeypatch.setattr(smoke, "request", response)
    with pytest.raises(ValueError, match="checksum"):
        smoke.check(
            "https://example.invalid",
            "a" * 40,
            {
                "models": {
                    "rf-v1": {"model_version": "v1", "files": {"model.joblib": "good"}},
                }
            },
            {"transaction": {}},
        )

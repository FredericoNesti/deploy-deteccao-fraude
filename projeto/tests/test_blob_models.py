import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from fastapi.testclient import TestClient

from fraud_detection.api.app import create_app
from fraud_detection.api.schemas import BlobModelReference, ServingManifest, TrainRequest
from fraud_detection.api.service import FraudService
from fraud_detection.artifacts import validate_bundle
from fraud_detection.blob_models import (
    AzureBlobStore,
    materialize_bundle,
    publish_release,
    read_release_manifest,
    upload_model,
)
from fraud_detection.cli import main
from fraud_detection.config import FEATURES
from fraud_detection.push_models import manifest_from_push, sync_push


class MemoryStore:
    """Storage com blobs imutáveis; usa os mesmos bytes publicados e consumidos."""

    def __init__(self):
        self.blobs = {}

    def upload(self, name, source):
        content = Path(source).read_bytes()
        if name in self.blobs and self.blobs[name] != content:
            raise ValueError("Versão imutável já existe.")
        self.blobs[name] = content

    def download(self, name, destination):
        Path(destination).write_bytes(self.blobs[name])

    def read(self, name, max_bytes=1024 * 1024):
        data = self.blobs[name]
        assert len(data) <= max_bytes
        return data


@pytest.fixture
def bundle(api_environment):
    result = FraudService(api_environment).train(
        TrainRequest(
            model_type="random_forest",
            configuration_artifact="random_forest.yaml",
            dataset="train.csv",
            threshold=0.4,
        )
    )
    return Path(result["artifact_directory"])


def test_upload_release_and_two_model_versions_served_by_name(
    api_environment, bundle, tmp_path, monkeypatch
):
    second = FraudService(api_environment).train(
        TrainRequest(
            model_type="random_forest",
            configuration_artifact="random_forest.yaml",
            dataset="train.csv",
            threshold=0.7,
        )
    )
    store, manifest = MemoryStore(), tmp_path / "cloud-serving.yaml"
    upload_model(store, bundle, "rf-v1", manifest)
    upload_model(store, second["artifact_directory"], "rf-v2", manifest)
    commit = "a" * 40
    release = publish_release(store, manifest, commit, tmp_path / "release")
    # Repetir a release não altera os blobs nem o manifesto.
    assert publish_release(store, manifest, commit, tmp_path / "retry") == release
    settings = replace(
        api_environment,
        manifest_blob=release["manifest_blob"],
        manifest_sha256=release["manifest_sha256"],
        model_cache_dir=tmp_path / "cache",
    )
    monkeypatch.setenv("RELEASE_COMMIT", commit)
    with (
        patch("fraud_detection.api.service.store_from_environment", return_value=store),
        TestClient(create_app(settings)) as client,
    ):
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.headers["X-Release-Commit"] == commit
        assert ready.json()["loaded_models"] == ["rf-v1", "rf-v2"]
        assert len(client.get("/v1/models").json()["models"]) == 2
        expected = {
            "rf-v1": validate_bundle(bundle).model_version,
            "rf-v2": second["model_version"],
        }
        for alias, version in expected.items():
            response = client.post(
                "/v1/predict",
                json={
                    "model_name": alias,
                    "transaction": dict.fromkeys(FEATURES, 0),
                },
            )
            assert response.status_code == 200, response.text
            assert response.json()["model_name"] == alias
            assert response.json()["model_version"] == version
            assert client.get(f"/v1/models/{alias}").json()["model_version"] == version
        assert (
            client.post(
                "/v1/predict",
                json={
                    "model_name": "not-approved",
                    "transaction": dict.fromkeys(FEATURES, 0),
                },
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/v1/predict",
                json={
                    "model_name": "../rf-v1",
                    "transaction": dict.fromkeys(FEATURES, 0),
                },
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/predict",
                json={
                    "model_name": "rf-v1",
                    "model_type": "adaboost",
                    "transaction": dict.fromkeys(FEATURES, 0),
                },
            ).status_code
            == 409
        )


def test_corrupt_remote_joblib_is_rejected_before_deserialization(
    api_environment, bundle, tmp_path
):
    store, manifest = MemoryStore(), tmp_path / "manifest.yaml"
    reference = upload_model(store, bundle, "rf-v1", manifest)
    metadata = validate_bundle(bundle)
    store.blobs[f"{reference.prefix}/{metadata.model_file}"] = b"corrupt joblib"
    with (
        patch("fraud_detection.api.service.store_from_environment", return_value=store),
        patch("fraud_detection.api.service.joblib.load") as load,
        TestClient(create_app(replace(api_environment, manifest_path=manifest))) as client,
    ):
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503
        assert (
            client.post(
                "/v1/predict",
                json={
                    "model_name": "rf-v1",
                    "transaction": dict.fromkeys(FEATURES, 0),
                },
            ).status_code
            == 503
        )
        load.assert_not_called()


def test_manifest_digest_failure_keeps_liveness_without_serving_old_model(
    api_environment, tmp_path
):
    store = MemoryStore()
    store.blobs["releases/current/serving.json"] = b'{"models":{}}'
    settings = replace(
        api_environment, manifest_blob="releases/current/serving.json", manifest_sha256="0" * 64
    )
    with (
        patch("fraud_detection.api.service.store_from_environment", return_value=store),
        TestClient(create_app(settings)) as client,
    ):
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503


def test_partial_upload_does_not_change_local_manifest(bundle, tmp_path):
    class FailedStore(MemoryStore):
        def upload(self, name, source):
            raise ConnectionError("upload interrupted")

    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("models: {}\n")
    with pytest.raises(ConnectionError):
        upload_model(FailedStore(), bundle, "rf-v1", manifest)
    assert manifest.read_text() == "models: {}\n"


def test_publishing_never_overwrites_existing_version(bundle, tmp_path):
    store, manifest = MemoryStore(), tmp_path / "manifest.yaml"
    reference = upload_model(store, bundle, "rf-v1", manifest)
    key = f"{reference.prefix}/metrics.json"
    store.blobs[key] = b"different stored bytes"
    with pytest.raises(ValueError, match="imutável"):
        upload_model(store, bundle, "rf-v1", manifest)


@pytest.mark.parametrize(
    "field,value",
    [("prefix", "../models"), ("prefix", "models//v1"), ("files", {"../evil.joblib": "0" * 64})],
)
def test_blob_reference_disallows_paths(field, value):
    reference = {
        "prefix": "models/v1",
        "model_type": "random_forest",
        "model_version": "v1",
        "files": {
            name: "0" * 64 for name in ("metadata.json", "configuration.yaml", "metrics.json")
        },
    }
    reference[field] = value
    with pytest.raises(ValueError):
        BlobModelReference.model_validate(reference)


def test_release_rejects_empty_or_local_manifest(tmp_path):
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("models: {}")
    with pytest.raises(ValueError, match="Publique"):
        publish_release(MemoryStore(), manifest, "a" * 40, tmp_path / "release")
    manifest.write_text("models: {random_forest: /local/model}")
    with pytest.raises(TypeError, match="azure_blob"):
        publish_release(MemoryStore(), manifest, "a" * 40, tmp_path / "release")


def test_cli_upload_and_release_without_real_azure(bundle, tmp_path, monkeypatch):
    store, manifest = MemoryStore(), tmp_path / "manifest.yaml"
    monkeypatch.setenv("MODEL_STORAGE_ACCOUNT_URL", "https://example.blob.core.windows.net")
    with patch("fraud_detection.blob_models.AzureBlobStore", return_value=store):
        assert (
            main(
                [
                    "models",
                    "upload",
                    "--bundle",
                    str(bundle),
                    "--name",
                    "rf-v1",
                    "--manifest",
                    str(manifest),
                ]
            )
            == 0
        )
        assert (
            main(
                [
                    "models",
                    "release",
                    "--manifest",
                    str(manifest),
                    "--release",
                    "a" * 40,
                    "--output-dir",
                    str(tmp_path / "release"),
                ]
            )
            == 0
        )
    content = ServingManifest.model_validate(yaml.safe_load(manifest.read_text()))
    assert content.models["rf-v1"].model_version == validate_bundle(bundle).model_version


def test_public_environment_disables_training_and_evaluation(api_environment):
    settings = replace(api_environment, enable_training_api=False, enable_evaluation_api=False)
    with TestClient(create_app(settings)) as client:
        for path in ("train", "test"):
            response = client.post(
                f"/v1/{path}",
                json={
                    "model_type": "random_forest",
                    "configuration_artifact": "random_forest.yaml",
                    "dataset": "train.csv",
                },
            )
            assert response.status_code == 403


def test_sdk_uses_managed_identity_and_enforces_immutable_upload(tmp_path):
    pytest.importorskip("azure.identity")
    from azure.core.exceptions import ResourceExistsError

    source = tmp_path / "file"
    source.write_bytes(b"content")
    with (
        patch("azure.identity.ManagedIdentityCredential") as credential,
        patch("azure.storage.blob.BlobServiceClient") as client,
    ):
        store = AzureBlobStore(
            "https://example.blob.core.windows.net",
            "models",
            auth_mode="managed_identity",
            client_id="runtime-id",
        )
        credential.assert_called_once_with(client_id="runtime-id")
        blob = client.return_value.get_container_client.return_value.get_blob_client.return_value
        blob.upload_blob.side_effect = ResourceExistsError("exists")
        blob.download_blob.return_value.readinto.side_effect = lambda stream: stream.write(
            b"content"
        )
        store.upload("version/file", source)
        assert blob.upload_blob.call_args.kwargs["overwrite"] is False
        blob.download_blob.return_value.readinto.side_effect = lambda stream: stream.write(
            b"changed"
        )
        with pytest.raises(ValueError, match="imutável"):
            store.upload("version/file", source)


def test_download_rejects_missing_joblib_and_wrong_version(bundle, tmp_path):
    store, manifest = MemoryStore(), tmp_path / "manifest.yaml"
    reference = upload_model(store, bundle, "rf-v1", manifest)
    wrong = reference.model_copy(update={"model_version": "wrong"})
    with pytest.raises(ValueError, match="Versão"):
        materialize_bundle(store, wrong, tmp_path / "download")


def test_release_manifest_requires_digest():
    data = json.dumps({"models": {}}).encode()
    store = MemoryStore()
    store.blobs["manifest"] = data
    with pytest.raises(ValueError, match="obrigatório"):
        read_release_manifest(store, "manifest", None)
    assert read_release_manifest(store, "manifest", hashlib.sha256(data).hexdigest()).models == {}


def test_sync_push_uploads_all_joblibs_and_pins_a_commit(api_environment, bundle, tmp_path):
    import joblib

    root = bundle.parents[1]
    legacy = root / "legacy.joblib"
    legacy.write_bytes(b"legacy model bytes")
    config = api_environment.config_dir / "random_forest-v1.yaml"
    config.write_text((bundle / "configuration.yaml").read_text())
    store = MemoryStore()
    commit = "a" * 40
    receipt = sync_push(store, root, api_environment.config_dir, commit)
    assert len(receipt["joblibs"]) == 2
    for item in receipt["joblibs"]:
        assert store.blobs[item["blob"]] == (root / item["file"]).read_bytes()
    assert (
        next(item for item in receipt["joblibs"] if item["file"] == "legacy.joblib")["servable"]
        is False
    )
    assert receipt == sync_push(store, root, api_environment.config_dir, commit)
    manifest = manifest_from_push(store, commit)
    model_file = validate_bundle(bundle).model_file
    assert set(manifest.models) >= {"rf-v1", model_file}
    release = publish_release(store, None, commit, tmp_path / "release", from_push=True)
    assert release["model_names"] == sorted(manifest.models)
    settings = replace(
        api_environment,
        manifest_blob=release["manifest_blob"],
        manifest_sha256=release["manifest_sha256"],
        model_cache_dir=tmp_path / "cache",
    )
    service = FraudService(settings)
    service.registry.store = store
    with patch("fraud_detection.api.service.joblib.load", wraps=joblib.load) as load:
        service.registry.load()
    assert load.call_count == 1  # Alias amigável e filename compartilham o mesmo modelo.
    assert service.registry.loaded["rf-v1"][0] is service.registry.loaded[model_file][0]
    assert service.registry.ready


def test_sync_push_refuses_new_snapshot_for_same_commit(api_environment, bundle):
    store = MemoryStore()
    root = bundle.parents[1]
    commit = "a" * 40
    first = sync_push(store, root, api_environment.config_dir, commit)
    (root / "new.joblib").write_bytes(b"new model")
    with pytest.raises(ValueError, match="imutável"):
        sync_push(store, root, api_environment.config_dir, commit)
    stored = json.loads(store.read(f"pushes/{commit}/inventory.json"))
    assert stored == first


def test_sync_push_requires_models_and_complete_bundle(tmp_path):
    with pytest.raises(ValueError, match="Nenhum joblib"):
        sync_push(MemoryStore(), tmp_path, tmp_path, "a" * 40)
    (tmp_path / "model.joblib").write_bytes(b"legacy")
    with pytest.raises(ValueError, match="falta um bundle"):
        sync_push(MemoryStore(), tmp_path, tmp_path, "a" * 40)


def test_missing_or_tampered_push_snapshot_is_rejected(api_environment, bundle):
    store = MemoryStore()
    with pytest.raises(ValueError, match="pre-push"):
        manifest_from_push(store, "a" * 40)
    sync_push(store, bundle.parents[1], api_environment.config_dir, "a" * 40)
    store.blobs[f"pushes/{'a' * 40}/serving.json"] = b'{"models":{}}'
    with pytest.raises(ValueError, match="Checksum"):
        manifest_from_push(store, "a" * 40)


def test_deploy_default_model_can_be_overridden_per_request(api_environment, bundle):
    second = FraudService(api_environment).train(
        TrainRequest(
            model_type="random_forest",
            configuration_artifact="random_forest.yaml",
            dataset="train.csv",
            threshold=0.7,
        )
    )
    api_environment.manifest_path.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "rf-v1": str(bundle),
                    "rf-v2": second["artifact_directory"],
                }
            }
        )
    )
    settings = replace(api_environment, default_model_name="rf-v1")
    with TestClient(create_app(settings)) as client:
        assert client.get("/health/ready").status_code == 200
        assert client.get("/v1/models").json()["default_model_name"] == "rf-v1"
        transaction = dict.fromkeys(FEATURES, 0)
        default = client.post("/v1/predict", json={"transaction": transaction})
        assert default.status_code == 200
        assert default.json()["model_name"] == "rf-v1"
        override = client.post(
            "/v1/predict", json={"transaction": transaction, "model_name": "rf-v2"}
        )
        assert override.status_code == 200
        assert override.json()["model_name"] == "rf-v2"
        assert override.json()["model_version"] == second["model_version"]
    with TestClient(create_app(api_environment)) as client:
        response = client.post("/v1/predict", json={"transaction": transaction})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "model_selection_required"
    with TestClient(create_app(replace(api_environment, default_model_name="missing"))) as client:
        assert client.get("/health/ready").status_code == 503


def test_release_rejects_missing_default_before_publishing(bundle, tmp_path):
    store = MemoryStore()
    manifest = tmp_path / "manifest.yaml"
    upload_model(store, bundle, "rf-v1", manifest)
    with pytest.raises(ValueError, match="Modelo padrão"):
        publish_release(store, manifest, "a" * 40, tmp_path / "release", default_model="rf-v2")
    assert not any(name.startswith("releases/") for name in store.blobs)

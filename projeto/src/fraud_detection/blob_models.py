"""Publicação imutável e download verificado de bundles no Azure Blob Storage."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from uuid import uuid4

import yaml

from fraud_detection.api.schemas import BlobModelReference, ServingManifest
from fraud_detection.artifacts import file_hash, validate_bundle


class AzureBlobStore:
    def __init__(self, account_url, container, auth_mode="default", client_id=None):
        parsed = urlparse(account_url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.query
            or parsed.path not in ("", "/")
        ):
            raise ValueError("Informe a URL HTTPS da conta, sem SAS, caminhos ou credenciais.")
        if parsed.username or parsed.password:
            raise ValueError("Não informe credenciais na URL do Storage.")
        try:
            from azure.identity import DefaultAzureCredential, ManagedIdentityCredential
            from azure.storage.blob import BlobServiceClient
        except ImportError as exc:
            raise RuntimeError("Instale a integração: pip install -e '.[azure]'") from exc
        if auth_mode == "managed_identity":
            credential = ManagedIdentityCredential(client_id=client_id)
        elif auth_mode == "default":
            credential = DefaultAzureCredential(exclude_interactive_browser_credential=True)
        else:
            raise ValueError("AZURE_AUTH_MODE deve ser default ou managed_identity.")
        self.service = BlobServiceClient(account_url, credential=credential)
        self.container = self.service.get_container_client(container)

    def read(self, name, max_bytes=1024 * 1024):
        download = self.container.get_blob_client(name).download_blob()
        if download.size > max_bytes:
            raise ValueError("Manifesto excede o tamanho permitido.")
        return download.readall()

    def download(self, name, destination):
        with Path(destination).open("wb") as stream:
            self.container.get_blob_client(name).download_blob().readinto(stream)

    def upload(self, name, source):
        from azure.core.exceptions import ResourceExistsError

        client = self.container.get_blob_client(name)
        try:
            with Path(source).open("rb") as stream:
                client.upload_blob(stream, overwrite=False)
        except ResourceExistsError:
            # Repetir publicação é permitido somente se os bytes forem idênticos.
            with TemporaryDirectory() as temporary:
                existing = Path(temporary) / "existing"
                self.download(name, existing)
                if file_hash(existing) != file_hash(source):
                    raise ValueError(f"Tentativa de sobrescrever versão imutável: {name}") from None


def publish_bundle(store, directory, prefix):
    directory = Path(directory)
    metadata = validate_bundle(directory)
    paths = sorted(directory.iterdir())
    if any(not path.is_file() or path.is_symlink() for path in paths):
        raise ValueError("O bundle deve conter apenas arquivos regulares, sem subpastas.")
    reference = BlobModelReference(
        prefix=prefix,
        model_type=metadata.model_type,
        model_version=metadata.model_version,
        files={path.name: file_hash(path) for path in paths},
    )
    # Metadados são publicados por último; o manifesto só é alterado após sucesso completo.
    for path in sorted(paths, key=lambda path: path.name == "metadata.json"):
        store.upload(f"{prefix}/{path.name}", path)
        if file_hash(path) != reference.files[path.name]:
            raise ValueError("Bundle mudou durante a publicação.")
    return reference


def materialize_bundle(store, reference, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "bundle"
        staged.mkdir()
        for name, expected in reference.files.items():
            path = staged / name
            store.download(f"{reference.prefix}/{name}", path)
            if file_hash(path) != expected:
                raise ValueError(f"Checksum inválido no Storage: {name}")
        metadata = validate_bundle(staged)
        if metadata.model_file not in reference.files:
            raise ValueError("Modelo não consta no inventário aprovado.")
        if (
            metadata.model_type != reference.model_type
            or metadata.model_version != reference.model_version
        ):
            raise ValueError("Versão/tipo do bundle diverge do manifesto.")
        staged.rename(destination)
    return destination


def upload_model(store, bundle, model_name, manifest_path):
    metadata = validate_bundle(Path(bundle))
    # Valida o alias antes de qualquer upload.
    ServingManifest.model_validate({"models": {model_name: "/placeholder"}})
    reference = publish_bundle(
        store, bundle, f"candidates/{metadata.model_type}/{metadata.model_version}"
    )
    path = Path(manifest_path)
    manifest = (
        ServingManifest.model_validate(yaml.safe_load(path.read_text()))
        if path.exists()
        else ServingManifest()
    )
    manifest.models[model_name] = reference
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        staged.write_text(yaml.safe_dump(manifest.model_dump(mode="json"), sort_keys=True))
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return reference


def publish_release(store, manifest_path, release, output, from_push=False, default_model=None):
    # O release identifica o commit; não aceita caminhos ou aliases mutáveis.
    if len(release) != 40 or any(c not in "0123456789abcdef" for c in release):
        raise ValueError("A release deve ser o SHA completo de 40 caracteres do commit.")
    if from_push:
        from fraud_detection.push_models import manifest_from_push

        manifest = manifest_from_push(store, release)
    else:
        manifest = ServingManifest.model_validate(yaml.safe_load(Path(manifest_path).read_text()))
    if not manifest.models:
        raise ValueError("Publique ao menos um bundle com 'fraude models upload' antes do deploy.")
    if default_model is not None and default_model not in manifest.models:
        raise ValueError(f"Modelo padrão não consta no snapshot: {default_model}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    published = ServingManifest()
    for name, reference in sorted(manifest.models.items()):
        if not isinstance(reference, BlobModelReference):
            raise TypeError(
                "Deploy cloud aceita apenas referências azure_blob, nunca paths locais."
            )
        cached = materialize_bundle(store, reference, output / f"{name}-{uuid4().hex}")
        published.models[name] = publish_bundle(store, cached, f"releases/{release}/models/{name}")
    blob = f"releases/{release}/serving.json"
    path = output / "serving.json"
    path.write_text(json.dumps(published.model_dump(mode="json"), sort_keys=True, indent=2) + "\n")
    store.upload(blob, path)
    receipt = {
        "manifest_blob": blob,
        "manifest_sha256": file_hash(path),
        "model_names": sorted(published.models),
        "default_model_name": default_model,
    }
    (output / "release.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def store_from_environment():
    return AzureBlobStore(
        os.environ["MODEL_STORAGE_ACCOUNT_URL"],
        os.getenv("MODEL_STORAGE_CONTAINER", "models"),
        os.getenv("AZURE_AUTH_MODE", "default"),
        os.getenv("AZURE_CLIENT_ID"),
    )


def read_release_manifest(store, blob, expected_sha256):
    if not expected_sha256 or len(expected_sha256) != 64:
        raise ValueError("MODEL_MANIFEST_SHA256 é obrigatório para manifests remotos.")
    data = store.read(blob)
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Checksum do manifesto remoto inválido.")
    manifest = ServingManifest.model_validate_json(data)
    if any(not isinstance(reference, BlobModelReference) for reference in manifest.models.values()):
        raise ValueError("Manifesto remoto deve conter apenas referências azure_blob.")
    return manifest

"""Snapshot dos joblibs locais associado ao commit enviado pelo git pre-push."""

import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from pydantic import ValidationError

from fraud_detection.api.schemas import ModelConfiguration, ServingManifest
from fraud_detection.artifacts import file_hash, validate_bundle
from fraud_detection.blob_models import publish_bundle, read_release_manifest

logger = logging.getLogger(__name__)


def validate_commit(commit):
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise ValueError("Informe o SHA completo do commit que será enviado.")


def sync_push(store, artifacts_dir, config_dir, commit):
    validate_commit(commit)
    root = Path(artifacts_dir).resolve()
    paths = sorted(root.rglob("*.joblib"))
    if not paths:
        raise ValueError(f"Nenhum joblib encontrado em {root}; treine antes de fazer o push.")
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("Joblibs devem ser arquivos regulares, sem symlinks.")
    manifest = ServingManifest()
    bundles = {}
    inventory = []
    original_hashes = {path: file_hash(path) for path in paths}
    for directory in sorted(
        {path.parent for path in paths if (path.parent / "metadata.json").exists()}
    ):
        metadata = validate_bundle(directory)
        reference = publish_bundle(
            store, directory, f"candidates/{metadata.model_type}/{metadata.model_version}"
        )
        if (
            metadata.model_file in manifest.models
            and manifest.models[metadata.model_file] != reference
        ):
            raise ValueError("Dois bundles usam o mesmo nome de modelo com conteúdos diferentes.")
        manifest.models[metadata.model_file] = reference
        bundles[directory] = (metadata, reference)
    for path in paths:
        sha = original_hashes[path]
        if path.parent in bundles:
            metadata, reference = bundles[path.parent]
            blob = f"{reference.prefix}/{path.name}"
            servable = path.name == metadata.model_file
            if reference.files[path.name] != sha:
                raise ValueError("Um joblib mudou durante o snapshot; aguarde o treino terminar.")
        else:
            # Joblib legado/avulso é armazenado, mas não é servido sem bundle validado.
            blob = f"archives/{sha}/{path.name}"
            store.upload(blob, path)
            servable = False
        if file_hash(path) != sha:
            raise ValueError("Um joblib mudou durante o upload; faça um novo snapshot.")
        inventory.append(
            {
                "file": path.relative_to(root).as_posix(),
                "sha256": sha,
                "blob": blob,
                "servable": servable,
                "bytes": path.stat().st_size,
            }
        )
    if not manifest.models:
        raise ValueError("Joblibs enviados, mas falta um bundle com metadados para servir a API.")

    # Aliases amigáveis apontam à versão mais recente que corresponde exatamente ao YAML.
    # O nome completo do joblib continua disponível para selecionar qualquer versão.
    for config_path in sorted(Path(config_dir).glob("*.yaml")):
        try:
            config = ModelConfiguration.model_validate(yaml.safe_load(config_path.read_text()))
        except (ValidationError, yaml.YAMLError):
            continue  # Manifests de serving não são configurações de treinamento.
        matching = []
        for directory, (metadata, reference) in bundles.items():
            saved = ModelConfiguration.model_validate(
                yaml.safe_load((directory / "configuration.yaml").read_text())
            )
            if saved == config:
                matching.append((metadata.model_version, reference))
        if matching:
            alias = config_path.stem.replace("random_forest-", "rf-")
            if alias not in manifest.models:
                manifest.models[alias] = max(matching, key=lambda item: item[0])[1]
    # Valida também os nomes derivados dos YAMLs antes de publicar o manifesto final.
    manifest = ServingManifest.model_validate(manifest.model_dump(mode="json"))
    for path, sha in original_hashes.items():
        if file_hash(path) != sha:
            raise ValueError("Modelo local mudou antes de concluir o snapshot.")
    with TemporaryDirectory() as temporary:
        manifest_file = Path(temporary) / "serving.json"
        manifest_file.write_text(
            json.dumps(manifest.model_dump(mode="json"), sort_keys=True, indent=2) + "\n"
        )
        receipt = {
            "commit": commit,
            "manifest_sha256": file_hash(manifest_file),
            "joblibs": inventory,
            "model_names": sorted(manifest.models),
        }
        inventory_file = Path(temporary) / "inventory.json"
        inventory_file.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
        # O manifesto é o marcador final. Rerun com os mesmos bytes é idempotente;
        # modelos diferentes no mesmo commit exigem um novo commit.
        store.upload(f"pushes/{commit}/inventory.json", inventory_file)
        store.upload(f"pushes/{commit}/serving.json", manifest_file)
    logger.info("Snapshot de %s joblibs publicado para o commit %s", len(paths), commit)
    return receipt


def manifest_from_push(store, commit):
    validate_commit(commit)
    try:
        inventory = json.loads(store.read(f"pushes/{commit}/inventory.json"))
        if inventory["commit"] != commit:
            raise ValueError("Inventário aponta para outro commit.")
        return read_release_manifest(
            store, f"pushes/{commit}/serving.json", inventory["manifest_sha256"]
        )
    except Exception as exc:
        if (
            isinstance(exc, (KeyError, FileNotFoundError))
            or getattr(exc, "status_code", None) == 404
        ):
            raise ValueError(
                "Snapshot não encontrado: instale o pre-push ou execute 'fraude models sync'."
            ) from exc
        raise

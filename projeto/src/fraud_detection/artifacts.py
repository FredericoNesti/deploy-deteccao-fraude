"""Identidade e integridade de bundles, compartilhadas por treino, Storage e serving."""

import hashlib
import json
from pathlib import Path

import yaml

from fraud_detection.api.schemas import ModelConfiguration, ModelMetadata
from fraud_detection.config import FEATURES


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configuration_hash(config: ModelConfiguration) -> str:
    content = json.dumps(
        config.model_dump(exclude={"threshold"}), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(content.encode()).hexdigest()


def validate_bundle(directory: Path) -> ModelMetadata:
    """Verifica bytes e contrato antes de qualquer desserialização de joblib."""
    metadata_path = directory / "metadata.json"
    if metadata_path.is_symlink():
        raise ValueError("Symlink não permitido no bundle.")
    metadata = ModelMetadata.model_validate_json(metadata_path.read_text())
    for name in (metadata.model_file, "configuration.yaml", "metrics.json"):
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Arquivo obrigatório ausente ou inválido: {name}")
    config = ModelConfiguration.model_validate(
        yaml.safe_load((directory / "configuration.yaml").read_text())
    )
    if metadata.features != FEATURES or metadata.model_type != config.model_type:
        raise ValueError("Contrato de features ou tipo incompatível.")
    if metadata.configuration_sha256 != configuration_hash(config):
        raise ValueError("Checksum da configuração inválido.")
    if metadata.threshold != config.threshold:
        raise ValueError("Limiar incompatível com a configuração salva.")
    if metadata.model_sha256 != file_hash(directory / metadata.model_file):
        raise ValueError("Checksum do modelo inválido.")
    return metadata

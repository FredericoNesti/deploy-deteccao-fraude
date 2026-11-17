import logging
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

import joblib
import pandas as pd
import yaml

from fraud_detection.api.schemas import BlobModelReference, ModelConfiguration, ServingManifest
from fraud_detection.artifacts import configuration_hash, file_hash, validate_bundle
from fraud_detection.blob_models import (
    materialize_bundle,
    read_release_manifest,
    store_from_environment,
)
from fraud_detection.config import FEATURES, MODEL_NAMES, PROJECT_ROOT, TARGET, TrainingConfig
from fraud_detection.data import CreditCardDataset
from fraud_detection.evaluation import FraudEvaluator
from fraud_detection.models import FraudModel
from fraud_detection.pipeline import FraudTrainingPipeline

logger = logging.getLogger(__name__)


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message
        super().__init__(message)


@dataclass(frozen=True)
class Settings:
    config_dir: Path
    data_dir: Path
    output_dir: Path
    manifest_path: Path
    model_cache_dir: Path = Path("/tmp/fraud-models")
    manifest_blob: str | None = None
    manifest_sha256: str | None = None
    enable_training_api: bool = True
    enable_evaluation_api: bool = True
    default_model_name: str | None = None

    @classmethod
    def from_environment(cls):
        return cls(
            config_dir=Path(os.getenv("CONFIG_DIR", PROJECT_ROOT / "configs")),
            data_dir=Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data" / "raw")),
            output_dir=Path(
                os.getenv("TRAINING_OUTPUT_DIR", PROJECT_ROOT / "artifacts" / "training")
            ),
            manifest_path=Path(
                os.getenv("MODEL_MANIFEST", PROJECT_ROOT / "configs" / "serving.yaml")
            ),
            model_cache_dir=Path(os.getenv("MODEL_CACHE_DIR", "/tmp/fraud-models")),
            manifest_blob=os.getenv("MODEL_MANIFEST_BLOB"),
            manifest_sha256=os.getenv("MODEL_MANIFEST_SHA256"),
            enable_training_api=os.getenv("ENABLE_TRAINING_API", "true").lower() == "true",
            enable_evaluation_api=os.getenv("ENABLE_EVALUATION_API", "true").lower() == "true",
            default_model_name=os.getenv("DEFAULT_MODEL_NAME") or None,
        )


def resolve_file(root: Path, name: str) -> Path:
    candidate = (root / name).resolve()
    if not candidate.is_relative_to(root.resolve()) or not candidate.is_file():
        raise ServiceError(
            404, "file_not_found", "Arquivo não encontrado no diretório configurado."
        )
    return candidate


class ArtifactRegistry:
    """Snapshot dos artefatos definidos no Docker, carregado uma vez no startup."""

    def __init__(self, manifest_path: Path, settings=None, store=None):
        self.manifest_path = manifest_path
        self.settings = settings
        self.store = store
        self.loaded = {}
        self.expected: set[str] = set()

    def load(self):
        self.loaded.clear()
        self.expected.clear()
        if self.settings and self.settings.manifest_blob:
            try:
                self.store = self.store or store_from_environment()
                manifest = read_release_manifest(
                    self.store, self.settings.manifest_blob, self.settings.manifest_sha256
                )
            except Exception:
                logger.exception("Não foi possível carregar o manifesto do Storage")
                return  # Liveness disponível, readiness 503; nunca usa versão antiga.
        else:
            manifest = ServingManifest.model_validate(
                yaml.safe_load(self.manifest_path.read_text())
            )
        # Manifesto inválido é erro de configuração: impede a inicialização.
        self.expected = set(manifest.models)
        if self.settings and self.settings.default_model_name:
            self.expected.add(self.settings.default_model_name)
        materialized = {}
        deserialized = {}
        for model_name, reference in manifest.models.items():
            try:
                if isinstance(reference, BlobModelReference):
                    self.store = self.store or store_from_environment()
                    cache = (
                        self.settings.model_cache_dir
                        if self.settings
                        else Path("/tmp/fraud-models")
                    )
                    content_key = (
                        reference.model_type,
                        reference.model_version,
                        tuple(sorted(reference.files.items())),
                    )
                    if content_key not in materialized:
                        materialized[content_key] = materialize_bundle(
                            self.store, reference, cache / model_name / uuid4().hex
                        )
                    path = materialized[content_key]
                else:
                    path = Path(reference)
                    if not path.is_absolute():
                        path = self.manifest_path.parent / path
                metadata = validate_bundle(path)
                model_file = path / metadata.model_file
                if model_name in MODEL_NAMES and metadata.model_type != model_name:
                    raise ValueError("Tipo de modelo ou contrato de features incompatível.")
                model_key = (metadata.model_type, metadata.model_version, metadata.model_sha256)
                model = deserialized.get(model_key)
                if model is None:
                    model = joblib.load(model_file)
                if (
                    not isinstance(model, FraudModel)
                    or model.name != metadata.model_type
                    or list(model.features) != FEATURES
                    or model.threshold != metadata.threshold
                ):
                    raise ValueError("Modelo incompatível com os metadados.")
                deserialized[model_key] = model
                self.loaded[model_name] = (
                    model,
                    metadata.model_copy(update={"model_name": model_name}),
                )
            except Exception:
                # Um artefato ausente/corrompido deixa readiness indisponível, sem treinar.
                logger.exception("Não foi possível carregar o artefato de %s", model_name)

    @property
    def ready(self) -> bool:
        return bool(self.loaded) and set(self.loaded) == self.expected

    def get(self, model_type: str, named=False):
        if named and model_type not in self.expected and model_type not in MODEL_NAMES:
            raise ServiceError(404, "model_not_found", "Nome de modelo não consta no manifesto.")
        if model_type not in self.loaded:
            raise ServiceError(503, "model_unavailable", "O modelo solicitado não está carregado.")
        return self.loaded[model_type]


class FraudService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.registry = ArtifactRegistry(settings.manifest_path, settings=settings)
        self.training_lock = Lock()

    def configuration(self, request) -> ModelConfiguration:
        path = resolve_file(self.settings.config_dir, request.configuration_artifact)
        if path.suffix not in (".yaml", ".yml"):
            raise ServiceError(422, "invalid_configuration", "A configuração deve ser YAML.")
        try:
            config = ModelConfiguration.model_validate(yaml.safe_load(path.read_text()))
        except (ValueError, yaml.YAMLError) as exc:
            raise ServiceError(422, "invalid_configuration", "Configuração YAML inválida.") from exc
        if request.model_type is not None and config.model_type != request.model_type:
            raise ServiceError(
                409, "model_type_mismatch", "O tipo diverge do YAML de configuração."
            )
        return config

    def serving_model(self, request):
        selected = request.model_name
        if (
            selected is None
            and request.model_type is None
            and request.configuration_artifact is None
        ):
            selected = self.settings.default_model_name
        if selected is not None:
            model, metadata = self.registry.get(selected, named=True)
            if request.model_type is not None and request.model_type != metadata.model_type:
                raise ServiceError(
                    409, "model_type_mismatch", "O alias aponta para outro tipo de modelo."
                )
            if request.configuration_artifact is None:
                return model, metadata
            config = self.configuration(request)
            if configuration_hash(config) != metadata.configuration_sha256:
                raise ServiceError(
                    409, "configuration_mismatch", "Configuração incompatível com o alias."
                )
            return model, metadata
        if request.model_type is None:
            raise ServiceError(
                422,
                "model_selection_required",
                "Informe model_name ou configure DEFAULT_MODEL_NAME no deploy.",
            )
        config = self.configuration(request)
        model, metadata = self.registry.get(request.model_type)
        if configuration_hash(config) != metadata.configuration_sha256:
            raise ServiceError(
                409,
                "configuration_mismatch",
                "A configuração difere da usada no treino do artefato.",
            )
        return model, metadata

    def train(self, request) -> dict:
        from fraud_detection.api.schemas import ModelMetadata

        config = self.configuration(request).model_copy(update={"threshold": request.threshold})
        data_path = resolve_file(self.settings.data_dir, request.dataset)
        if not self.training_lock.acquire(blocking=False):
            raise ServiceError(
                409, "training_busy", "Já existe um treino em execução neste processo."
            )
        try:
            version = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:12]
            output_root = self.settings.output_dir
            output_root.mkdir(parents=True, exist_ok=True)
            destination = output_root / request.model_type / version
            # Publica a pasta somente depois de todos os arquivos estarem prontos.
            with TemporaryDirectory(dir=output_root) as temporary:
                staging = Path(temporary) / "bundle"
                options = config.model_dump(exclude={"model_type"})
                training = TrainingConfig(
                    data_path=data_path, output_dir=staging, models=(request.model_type,), **options
                )
                report = FraudTrainingPipeline(training).run()
                seed = "null" if config.random_state is None else str(config.random_state)
                threshold = str(config.threshold).replace(".", "p")
                model_filename = (
                    f"{request.model_type}-n{config.n_estimators}-seed{seed}"
                    f"-t{threshold}-{version}.joblib"
                )
                model_file = staging / model_filename
                (staging / "model.joblib").rename(model_file)
                (staging / "configuration.yaml").write_text(yaml.safe_dump(config.model_dump()))
                metadata = ModelMetadata(
                    model_type=request.model_type,
                    model_version=version,
                    trained_at=datetime.now(UTC).isoformat(),
                    features=FEATURES,
                    threshold=config.threshold,
                    configuration_sha256=configuration_hash(config),
                    model_file=model_filename,
                    model_sha256=file_hash(model_file),
                    metrics=report["test"],
                    library_versions=report["versions"],
                )
                (staging / "metadata.json").write_text(metadata.model_dump_json(indent=2))
                destination.parent.mkdir(parents=True, exist_ok=True)
                staging.rename(destination)
            return {
                "model_type": request.model_type,
                "model_version": version,
                "artifact_directory": str(destination),
                "files": sorted(path.name for path in destination.iterdir()),
                "test_metrics": report["test"],
            }
        finally:
            self.training_lock.release()

    def predict(self, request) -> dict:
        model, metadata = self.serving_model(request)
        frame = pd.DataFrame([request.transaction.model_dump()], columns=FEATURES)
        probability = float(model.predict_proba(frame)[0])
        prediction = int(probability >= request.threshold)
        return {
            "model_name": metadata.model_name,
            "model_type": model.name,
            "model_version": metadata.model_version,
            "fraud_probability": probability,
            "prediction": prediction,
            "decision": "fraud" if prediction else "not_fraud",
            "threshold": request.threshold,
        }

    def test(self, request) -> dict:
        model, metadata = self.serving_model(request)
        path = resolve_file(self.settings.data_dir, request.dataset)
        frame = CreditCardDataset().load(path)
        metrics = FraudEvaluator(request.threshold).evaluate(
            frame[TARGET], model.predict_proba(frame)
        )
        return {
            "model_name": metadata.model_name,
            "model_type": model.name,
            "model_version": metadata.model_version,
            "rows": len(frame),
            "metrics": metrics,
        }

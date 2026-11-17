import hashlib
import json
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

from fraud_detection.api.schemas import ModelConfiguration, ModelMetadata, ServingManifest
from fraud_detection.config import FEATURES, PROJECT_ROOT, TARGET, TrainingConfig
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
        )


def resolve_file(root: Path, name: str) -> Path:
    candidate = (root / name).resolve()
    if not candidate.is_relative_to(root.resolve()) or not candidate.is_file():
        raise ServiceError(
            404, "file_not_found", "Arquivo não encontrado no diretório configurado."
        )
    return candidate


def configuration_hash(config: ModelConfiguration) -> str:
    # O limiar é um parâmetro de decisão por chamada; não altera o estimador ajustado.
    content = json.dumps(
        config.model_dump(exclude={"threshold"}), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(content.encode()).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ArtifactRegistry:
    """Snapshot dos artefatos definidos no Docker, carregado uma vez no startup."""

    def __init__(self, manifest_path: Path):
        self.manifest_path = manifest_path
        self.loaded: dict[str, tuple[FraudModel, ModelMetadata]] = {}
        self.expected: set[str] = set()

    def load(self):
        # Manifesto inválido é erro de configuração: impede a inicialização.
        manifest = ServingManifest.model_validate(yaml.safe_load(self.manifest_path.read_text()))
        self.expected = set(manifest.models)
        for model_type, directory in manifest.models.items():
            try:
                path = Path(directory)
                if not path.is_absolute():
                    path = self.manifest_path.parent / path
                metadata = ModelMetadata.model_validate_json((path / "metadata.json").read_text())
                model_file = path / metadata.model_file
                if metadata.model_type != model_type or metadata.features != FEATURES:
                    raise ValueError("Tipo de modelo ou contrato de features incompatível.")
                if file_hash(model_file) != metadata.model_sha256:
                    raise ValueError("Checksum do modelo inválido.")
                model = joblib.load(model_file)
                if (
                    not isinstance(model, FraudModel)
                    or model.name != model_type
                    or list(model.features) != FEATURES
                    or model.threshold != metadata.threshold
                ):
                    raise ValueError("Modelo incompatível com os metadados.")
                self.loaded[model_type] = (model, metadata)
            except Exception:
                # Um artefato ausente/corrompido deixa readiness indisponível, sem treinar.
                logger.exception("Não foi possível carregar o artefato de %s", model_type)

    @property
    def ready(self) -> bool:
        return bool(self.loaded) and set(self.loaded) == self.expected

    def get(self, model_type: str):
        if model_type not in self.loaded:
            raise ServiceError(503, "model_unavailable", "O modelo solicitado não está carregado.")
        return self.loaded[model_type]


class FraudService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.registry = ArtifactRegistry(settings.manifest_path)
        self.training_lock = Lock()

    def configuration(self, request) -> ModelConfiguration:
        path = resolve_file(self.settings.config_dir, request.configuration_artifact)
        if path.suffix not in (".yaml", ".yml"):
            raise ServiceError(422, "invalid_configuration", "A configuração deve ser YAML.")
        try:
            config = ModelConfiguration.model_validate(yaml.safe_load(path.read_text()))
        except (ValueError, yaml.YAMLError) as exc:
            raise ServiceError(422, "invalid_configuration", "Configuração YAML inválida.") from exc
        if config.model_type != request.model_type:
            raise ServiceError(
                409, "model_type_mismatch", "O tipo diverge do YAML de configuração."
            )
        return config

    def serving_model(self, request):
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
            "model_type": model.name,
            "model_version": metadata.model_version,
            "rows": len(frame),
            "metrics": metrics,
        }

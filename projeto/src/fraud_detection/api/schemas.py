from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    create_model,
    model_validator,
)

from fraud_detection.config import FEATURES

ModelType = Literal["random_forest", "adaboost", "catboost", "xgboost", "lightgbm", "lightgbm_cv"]
FileName = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")]
Number = Annotated[StrictFloat | StrictInt, Field(allow_inf_nan=False)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


# O mesmo contrato de features usado no treinamento gera o contrato OpenAPI.
Transaction = create_model(
    "Transaction",
    __base__=Contract,
    **{
        feature: (
            Annotated[Number, Field(ge=0)] if feature in ("Time", "Amount") else Number,
            ...,
        )
        for feature in FEATURES
    },
)


class ModelRequest(Contract):
    model_type: ModelType
    configuration_artifact: FileName = Field(description="Nome do YAML em CONFIG_DIR")
    threshold: float = Field(
        default=0.9,
        gt=0,
        lt=1,
        allow_inf_nan=False,
        strict=True,
        description="Classifica como fraude quando probabilidade >= threshold",
    )


class TrainRequest(ModelRequest):
    dataset: FileName = Field(default="creditcard.csv", description="CSV rotulado em DATA_DIR")


class ServingRequest(Contract):
    model_name: FileName | None = Field(default=None, description="Alias permitido pelo manifesto")
    model_type: ModelType | None = None
    configuration_artifact: FileName | None = None
    threshold: float = Field(default=0.9, gt=0, lt=1, allow_inf_nan=False, strict=True)

    @model_validator(mode="after")
    def require_model_selection(self):
        if self.model_name is None and (
            (self.model_type is None) != (self.configuration_artifact is None)
        ):
            raise ValueError("Informe model_type e configuration_artifact juntos, ou model_name.")
        return self


class PredictRequest(ServingRequest):
    transaction: Transaction


class TestRequest(ServingRequest):
    dataset: FileName = Field(description="CSV rotulado e independente em DATA_DIR")


class PredictionResponse(Contract):
    model_name: str | None = None
    model_type: ModelType
    model_version: str
    fraud_probability: float
    prediction: Literal[0, 1]
    decision: Literal["fraud", "not_fraud"]
    threshold: float


class Metrics(Contract):
    roc_auc: float
    average_precision: float
    precision: float
    recall: float
    f1: float
    threshold: float
    confusion_matrix: list[list[int]]


class TrainResponse(Contract):
    model_type: ModelType
    model_version: str
    artifact_directory: str
    files: list[str]
    test_metrics: Metrics


class TestResponse(Contract):
    model_name: str | None = None
    model_type: ModelType
    model_version: str
    rows: int
    metrics: Metrics


class ModelConfiguration(Contract):
    """YAML declarativo: não permite escolher paths de saída nem executar código."""

    model_type: ModelType
    random_state: int | None = 2018
    test_size: float = Field(default=0.2, gt=0, lt=1)
    valid_size: float = Field(default=0.2, gt=0, lt=1)
    n_estimators: int = Field(default=100, ge=1, le=10000)
    max_rounds: int = Field(default=1000, ge=1, le=10000)
    early_stopping: int = Field(default=50, ge=1)
    folds: int = Field(default=5, ge=2, le=20)
    n_jobs: int = Field(default=2, ge=1, le=32)
    threshold: float = Field(default=0.9, gt=0, lt=1)


Sha256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
BlobPrefix = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_./-]{0,1023}$")]


class BlobModelReference(Contract):
    source: Literal["azure_blob"] = "azure_blob"
    prefix: BlobPrefix
    model_type: ModelType
    model_version: FileName
    files: dict[FileName, Sha256] = Field(min_length=3)

    @model_validator(mode="after")
    def validate_prefix_and_files(self):
        if any(part in ("", ".", "..") for part in self.prefix.split("/")):
            raise ValueError("Prefixo Blob inválido.")
        if not {"metadata.json", "configuration.yaml", "metrics.json"} <= self.files.keys():
            raise ValueError("Bundle incompleto.")
        return self


class ServingManifest(Contract):
    models: dict[FileName, str | BlobModelReference] = Field(default_factory=dict)


class ModelMetadata(Contract):
    model_name: str | None = None
    artifact_format_version: Literal[1] = 1
    model_type: ModelType
    model_version: str
    trained_at: str
    features: list[str]
    threshold: float = Field(gt=0, lt=1)
    configuration_sha256: str
    model_file: FileName = "model.joblib"
    model_sha256: str
    metrics: Metrics
    library_versions: dict[str, str]


class ModelListResponse(Contract):
    default_model_name: str | None = None
    models: list[ModelMetadata]


class HealthResponse(Contract):
    status: Literal["alive", "ready", "not_ready"]
    loaded_models: list[str] = Field(default_factory=list)


class ErrorDetail(Contract):
    code: str
    message: str


class ErrorResponse(Contract):
    error: ErrorDetail

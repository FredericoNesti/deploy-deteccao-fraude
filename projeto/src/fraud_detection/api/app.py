import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from fraud_detection.api.schemas import (
    ErrorResponse,
    FileName,
    HealthResponse,
    ModelListResponse,
    ModelMetadata,
    PredictionResponse,
    PredictRequest,
    TestRequest,
    TestResponse,
    TrainRequest,
    TrainResponse,
)
from fraud_detection.api.service import FraudService, ServiceError, Settings

logger = logging.getLogger(__name__)


def error(status: int, code: str, message: str):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        service = FraudService(settings or Settings.from_environment())
        service.registry.load()
        app.state.service = service
        yield

    app = FastAPI(
        title="API de Detecção de Fraude",
        version="1.0.0",
        lifespan=lifespan,
        description=(
            "Treino explícito e inferência com artefatos carregados na inicialização. "
            "O limiar de classificação padrão é 0.9. Nenhum treino ocorre no startup."
        ),
        responses={status: {"model": ErrorResponse} for status in (403, 404, 409, 422, 500, 503)},
    )

    @app.middleware("http")
    async def release_header(request, call_next):
        response = await call_next(request)
        if commit := os.getenv("RELEASE_COMMIT"):
            response.headers["X-Release-Commit"] = commit
        return response

    @app.exception_handler(ServiceError)
    async def service_error(request, exc):
        return error(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        fields = ", ".join(".".join(str(p) for p in item["loc"]) for item in exc.errors())
        return error(422, "validation_error", f"Entrada inválida. Verifique: {fields}")

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return error(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(ValueError)
    async def value_error(request, exc):
        return error(422, "invalid_data", str(exc))

    @app.exception_handler(Exception)
    async def unexpected_error(request, exc):
        logger.exception("Erro não tratado", exc_info=exc)
        return error(500, "internal_error", "Falha interna ao processar a solicitação.")

    @app.get("/health", response_model=HealthResponse, tags=["health"])
    @app.get("/health/live", response_model=HealthResponse, tags=["health"])
    def live():
        return HealthResponse(status="alive")

    @app.get(
        "/health/ready",
        response_model=HealthResponse,
        tags=["health"],
        responses={503: {"model": HealthResponse}},
    )
    def ready(request: Request):
        registry = request.app.state.service.registry
        result = HealthResponse(
            status="ready" if registry.ready else "not_ready", loaded_models=sorted(registry.loaded)
        )
        return JSONResponse(status_code=200 if registry.ready else 503, content=result.model_dump())

    @app.get("/v1/models/{model_type}", response_model=ModelMetadata, tags=["models"])
    def metadata(model_type: FileName, request: Request):
        return request.app.state.service.registry.get(model_type, named=True)[1]

    @app.get("/v1/models", response_model=ModelListResponse, tags=["models"])
    def models(request: Request):
        return {
            "default_model_name": request.app.state.service.settings.default_model_name,
            "models": [
                entry[1] for _, entry in sorted(request.app.state.service.registry.loaded.items())
            ],
        }

    @app.post("/v1/train", response_model=TrainResponse, status_code=201, tags=["models"])
    def train(body: TrainRequest, request: Request):
        if not request.app.state.service.settings.enable_training_api:
            raise ServiceError(403, "training_disabled", "Treino HTTP desabilitado neste ambiente.")
        return request.app.state.service.train(body)

    @app.post("/v1/predict", response_model=PredictionResponse, tags=["models"])
    def predict(body: PredictRequest, request: Request):
        return request.app.state.service.predict(body)

    @app.post("/v1/test", response_model=TestResponse, tags=["models"])
    def test(body: TestRequest, request: Request):
        if not request.app.state.service.settings.enable_evaluation_api:
            raise ServiceError(
                403, "evaluation_disabled", "Avaliação HTTP desabilitada neste ambiente."
            )
        return request.app.state.service.test(body)

    return app


app = create_app()

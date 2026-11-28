from fastapi import FastAPI

from app.api.http.routes import router
from app.api.ports.prediction import PredictionPort
from app.api.services.service import PredictionService


def create_app(prediction_port: PredictionPort | None = None) -> FastAPI:
    app = FastAPI(title="Predição de risco cardíaco")
    app.state.prediction_service = (
        PredictionService(prediction_port) if prediction_port is not None else None
    )
    app.include_router(router)
    return app


app = create_app()

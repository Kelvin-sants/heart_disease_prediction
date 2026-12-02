from pathlib import Path

from fastapi import FastAPI

from app.api.adapters.joblib_prediction import JoblibPredictionAdapter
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


MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "heart_pipeline.joblib"
app = create_app(JoblibPredictionAdapter(MODEL_PATH))

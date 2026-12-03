from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.adapters.joblib_prediction import JoblibPredictionAdapter
from app.api.http.routes import router
from app.api.ports.prediction import PredictionPort
from app.api.services.service import PredictionService


def create_app(
    prediction_port: PredictionPort | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="Predição de risco cardíaco")
    app.state.prediction_service = (
        PredictionService(prediction_port) if prediction_port is not None else None
    )
    app.include_router(router)
    app.include_router(router, prefix="/api")
    if static_dir is not None:
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="web")
    return app


MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "heart_pipeline.joblib"
WEB_DIST_PATH = Path(__file__).resolve().parents[1] / "web" / "dist"
app = create_app(
    JoblibPredictionAdapter(MODEL_PATH),
    WEB_DIST_PATH if WEB_DIST_PATH.is_dir() else None,
)

from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.domain.patient import PatientData
from app.api.http.schemas import PatientFeatures, PredictionResponse
from app.api.services.service import PredictionService


router = APIRouter()


def get_prediction_service(request: Request) -> PredictionService:
    service = request.app.state.prediction_service
    if service is None:
        raise HTTPException(status_code=503, detail="Modelo não configurado")
    return service



#rota para testar se a API está de pé
@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/predict", response_model=PredictionResponse)
def predict(
    patient: PatientFeatures,
    service: PredictionService = Depends(get_prediction_service),
) -> PredictionResponse:
    patient_data = PatientData(**patient.model_dump())
    result = service.predict(patient_data)
    return PredictionResponse(
        HeartDisease=result.HeartDisease,
        probability=result.probability,
        threshold=result.threshold,
    )

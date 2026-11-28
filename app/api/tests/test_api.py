import unittest

from fastapi.testclient import TestClient

from app.api.domain.patient import PatientData
from app.api.main import create_app
from app.api.services.service import PredictionService


PATIENT = {
    "Age": 40,
    "Sex": "M",
    "ChestPainType": "ATA",
    "RestingBP": 140,
    "Cholesterol": 289,
    "FastingBS": 0,
    "RestingECG": "Normal",
    "MaxHR": 172,
    "ExerciseAngina": "N",
    "Oldpeak": 0.0,
    "ST_Slope": "Up",
}


class FakePredictionPort:
    def __init__(self, result: int):
        self.result = result
        self.received_patient = None

    def predict(self, patient: PatientData) -> int:
        self.received_patient = patient
        return self.result


class ApiTest(unittest.TestCase):
    def test_health(self):
        response = TestClient(create_app()).get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_predict_delegates_patient_to_injected_port(self):
        port = FakePredictionPort(result=1)
        response = TestClient(create_app(port)).post("/predict", json=PATIENT)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"HeartDisease": 1})
        self.assertEqual(port.received_patient, PatientData(**PATIENT))

    def test_predict_returns_503_until_adapter_is_configured(self):
        response = TestClient(create_app()).post("/predict", json=PATIENT)
        self.assertEqual(response.status_code, 503)

    def test_predict_schema_matches_dataset_features(self):
        schema = create_app().openapi()
        request_schema = schema["components"]["schemas"]["PatientFeatures"]
        self.assertEqual(set(request_schema["required"]), set(PATIENT))
        self.assertEqual(set(request_schema["properties"]), set(PATIENT))

    def test_predict_rejects_invalid_patient_data(self):
        client = TestClient(create_app(FakePredictionPort(result=0)))
        cases = [
            {key: value for key, value in PATIENT.items() if key != "Age"},
            {**PATIENT, "Unknown": 123},
            {**PATIENT, "Sex": "X"},
        ]
        for patient in cases:
            with self.subTest(patient=patient):
                response = client.post("/predict", json=patient)
                self.assertEqual(response.status_code, 422)

    def test_service_rejects_prediction_outside_binary_classes(self):
        service = PredictionService(FakePredictionPort(result=2))
        with self.assertRaises(ValueError):
            service.predict(PatientData(**PATIENT))


if __name__ == "__main__":
    unittest.main()

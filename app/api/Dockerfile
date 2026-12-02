FROM python:3.14-slim

WORKDIR /workspace

COPY app/api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/api ./app/api
COPY models/heart_pipeline.joblib ./models/heart_pipeline.joblib

EXPOSE 8000

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

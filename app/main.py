"""Веб-сервис: сдадут ли квартиру за 14 дней.
Запуск: uv run uvicorn app.main:app
"""

from fastapi import FastAPI
from app.predictor import RentalPredictor     
from app.schemas import RentalRequest         
from app.config import settings

app = FastAPI(title="Аренда в Астане: сдадут ли за 14 дней")


predictor = RentalPredictor(settings.model_path)
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: RentalRequest):
    proba = predictor.predict(req.model_dump())
    return {
        "rented_proba": round(proba, 3),
        "rented_14": proba >= 0.5
    }
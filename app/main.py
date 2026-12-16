"""Веб-сервис: сдадут ли квартиру за 14 дней.
Запуск: uv run uvicorn app.main:app
"""

from fastapi import FastAPI


app = FastAPI(title="Аренда в Астане: сдадут ли за 14 дней")


@app.get("/health")
def health():
    return {"status": "ok"}
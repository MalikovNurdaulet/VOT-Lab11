"""Контракт сервиса: какие данные принимает /predict."""

from typing import Literal

from pydantic import BaseModel, Field


class RentalRequest(BaseModel):
    """Десять признаков объявления — те же, на которых обучалась модель."""

    district: Literal["Алматы", "Байконур", "Есиль", "Нура", "Сарыарка"]
    rooms: int = Field(ge=1, le=6)
    area: float = Field(gt=0)
    floor: int = Field(ge=1)
    floors: int = Field(ge=1)
    year: int | None = None
    furniture: Literal["yes", "no"] | None = None
    dist_center: float = Field(ge=0)
    price: float = Field(gt=0)
    photos: int = Field(ge=0)
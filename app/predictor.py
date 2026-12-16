"""Готовая обёртка над обученной моделью."""

import joblib
import numpy as np
import pandas as pd


class RentalPredictor:
    """Загружает модель и оценивает вероятность сдачи квартиры."""

    def __init__(self, path: str):
        self.model = joblib.load(path)

    @property
    def features(self) -> list[str]:
        return list(self.model.feature_names_in_)

    def predict(self, data: dict) -> float:
        X = pd.DataFrame([data], columns=self.features)
        X = X.where(X.notna(), np.nan)
        return float(self.model.predict_proba(X)[0, 1])
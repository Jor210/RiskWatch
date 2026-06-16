# app/ml/classifier.py
"""
ML-классификатор фрода.

Загружает обученную модель и считает вероятность
мошеннической транзакции по признакам, рассчитанным
в fraud_engine.calculate_features.

Возвращает оценку в той же шкале 0-100, что и rule_engine.
"""

import os
import threading

import joblib
import pandas as pd

# Путь к модели относительно этого файла
_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "model.joblib"
)

_lock = threading.Lock()
_artifact = None


def _load_artifact():
    """Загрузка модели с потокобезопасным кэшированием."""
    global _artifact

    if _artifact is None:
        with _lock:
            if _artifact is None:
                if not os.path.exists(_MODEL_PATH):
                    raise FileNotFoundError(
                        f"ML-модель не найдена по пути {_MODEL_PATH}. "
                        "Сначала обучите модель через ml/train_model.py"
                    )

                _artifact = joblib.load(_MODEL_PATH)

    return _artifact


def _to_feature_vector(features, feature_columns):
    """
    Преобразует объект TransactionFeatures в вектор для модели.
    """
    row = []

    for column in feature_columns:
        if isinstance(features, dict):
            value = features.get(column)
        else:
            value = getattr(features, column)

        # Преобразуем bool в int
        if isinstance(value, bool):
            value = int(value)

        row.append(value)

    return row


def predict_ml_risk(features):
    """
    Возвращает словарь:
        {
            "ml_score": float (0-100),
            "ml_risk_level": "LOW" | "MEDIUM" | "HIGH",
            "ml_fraud_probability": float (0-1)
        }

    features: объект TransactionFeatures или словарь с признаками
    """
    artifact = _load_artifact()
    model = artifact["model"]
    feature_columns = artifact["features"]

    # Преобразуем признаки в DataFrame
    X = pd.DataFrame(
        [_to_feature_vector(features, feature_columns)],
        columns=feature_columns,
    )

    # Получаем вероятность мошенничества
    fraud_probability = float(model.predict_proba(X)[0][1])

    # Конвертируем в score от 0 до 100
    ml_score = round(fraud_probability * 100, 2)

    # Определяем уровень риска
    if ml_score < 40:
        ml_risk_level = "LOW"
    elif ml_score < 80:
        ml_risk_level = "MEDIUM"
    else:
        ml_risk_level = "HIGH"

    return {
        "ml_score": ml_score,
        "ml_risk_level": ml_risk_level,
        "ml_fraud_probability": fraud_probability,
    }
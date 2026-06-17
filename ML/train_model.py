import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.joblib")

# Колонки признаков (все кроме is_fraud)
FEATURE_COLUMNS = [
    'transactions_last_10_minutes',
    'transactions_last_hour',
    'transactions_last_day',
    'total_amount_last_hour',
    'total_amount_last_day',
    'average_amount_last_day',
    'unique_receivers_last_day',
    'receiver_is_new',
    'receiver_transaction_count',
    'transaction_hour',
    'amount_deviation',
    'is_night_transaction',
    'is_international',
    'same_account'
]

TARGET_COLUMN = "is_fraud"


def load_and_prepare_data(csv_path="dataset.csv"):
    """
    Загрузка и подготовка данных из CSV файла
    """
    print(f"Загрузка данных из {csv_path}...")
    df = pd.read_csv(csv_path)

    print(f"Загружено {len(df)} строк")
    print(f"Колонки в датасете: {df.columns.tolist()}")

    # Базовая информация о данных
    print("\n=== Информация о датасете ===")
    print(f"Размер: {df.shape}")
    print(f"\nСтатистика по целевой переменной:")
    print(df[TARGET_COLUMN].value_counts())
    print(f"Доля мошеннических транзакций: {df[TARGET_COLUMN].mean():.4f}")

    # Проверка на пропущенные значения
    missing_values = df[FEATURE_COLUMNS + [TARGET_COLUMN]].isnull().sum()
    if missing_values.sum() > 0:
        print(f"\nОбнаружены пропущенные значения:\n{missing_values[missing_values > 0]}")
        print("Заполняем пропущенные значения нулями...")
        df = df.fillna(0)

    return df


def train():
    # Загружаем и подготавливаем данные
    df = load_and_prepare_data("dataset.csv")

    # Проверяем наличие всех необходимых колонок
    missing_features = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_features:
        raise ValueError(f"Следующие колонки не найдены в датасете: {missing_features}")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Целевая колонка '{TARGET_COLUMN}' не найдена в датасете!")

    # Подготавливаем данные
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    print(f"\n=== Статистика данных ===")
    print(f"Количество признаков: {X.shape[1]}")
    print(f"Количество образцов: {X.shape[0]}")
    print(f"\nСтатистика признаков:")
    print(X.describe())

    # Разделяем данные на обучающую и тестовую выборки (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print(f"\n=== Размер выборок ===")
    print(f"Обучающая выборка: {X_train.shape[0]} строк")
    print(f"Тестовая выборка: {X_test.shape[0]} строк")
    print(f"Доля мошенничества в обучающей: {y_train.mean():.4f}")
    print(f"Доля мошенничества в тестовой: {y_test.mean():.4f}")

    # Создаем и обучаем модель Random Forest
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=1  # Показывает прогресс обучения
    )

    print("\n=== Начало обучения модели ===")
    model.fit(X_train, y_train)

    # Оценка модели
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n=== Результаты на тестовой выборке ===")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, digits=3, target_names=['Не мошенничество', 'Мошенничество']))

    print(f"\nROC AUC: {roc_auc_score(y_test, y_proba):.4f}")

    # Матрица ошибок
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nМатрица ошибок:")
    print(f"True Negatives: {cm[0, 0]}")
    print(f"False Positives: {cm[0, 1]}")
    print(f"False Negatives: {cm[1, 0]}")
    print(f"True Positives: {cm[1, 1]}")

    # Важность признаков
    print("\n=== Важность признаков (топ-15) ===")
    feature_importance = sorted(
        zip(FEATURE_COLUMNS, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True
    )

    for name, importance in feature_importance:
        print(f"{name:35s} {importance:.4f}")

    # Сохраняем модель и список признаков
    model_data = {
        "model": model,
        "features": FEATURE_COLUMNS,
        "feature_importances": dict(feature_importance)
    }
    joblib.dump(model_data, MODEL_PATH)
    print(f"\nМодель успешно сохранена в {MODEL_PATH}")

    return model


def predict_new_transaction(model_data, transaction_features):
    """
    Функция для предсказания на новых транзакциях
    transaction_features: словарь или список значений в том же порядке, что и FEATURE_COLUMNS
    """
    model = model_data["model"]
    features = model_data["features"]

    # Преобразуем входные данные в DataFrame
    if isinstance(transaction_features, dict):
        df = pd.DataFrame([transaction_features])[features]
    else:
        df = pd.DataFrame([transaction_features], columns=features)

    # Предсказываем вероятность мошенничества
    fraud_probability = model.predict_proba(df)[0, 1]
    fraud_prediction = model.predict(df)[0]

    return {
        "is_fraud": bool(fraud_prediction),
        "fraud_probability": float(fraud_probability)
    }


if __name__ == "__main__":
    # Обучение модели
    model = train()

    # Пример использования для предсказания
    print("\n=== Пример предсказания ===")
    sample_transaction = {
        'transactions_last_10_minutes': 8,
        'transactions_last_hour': 12,
        'transactions_last_day': 25,

        'total_amount_last_hour': 1500000,
        'total_amount_last_day': 5000000,

        'average_amount_last_day': 50000,

        'unique_receivers_last_day': 15,

        'receiver_is_new': 1,

        'receiver_transaction_count': 0,

        'transaction_hour': 2,

        'amount_deviation': 8,

        'is_night_transaction': 1,

        'is_international': 1,

        'same_account': 1
    }

    model_data = joblib.load(MODEL_PATH)
    prediction = predict_new_transaction(model_data, sample_transaction)
    print(f"Предсказание: {'Мошенничество' if prediction['is_fraud'] else 'Не мошенничество'}")
    print(f"Вероятность мошенничества: {prediction['fraud_probability']:.4f}")
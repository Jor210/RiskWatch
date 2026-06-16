from sqlalchemy.orm import Session
from app.repositories.transaction_repository import TransactionRepository
from app.repositories.user_repository import UserRepository
from app.repositories.features_repository import FeaturesRepository
from app.repositories.fraud_result_repository import FraudResultRepository
from app.schemas import TransactionCreate
from app.fraud_engine import calculate_features
from app.rule_engine import calculate_risk
from app.ml import predict_ml_risk
from typing import Dict, Any


class FraudDetectionService:
    def __init__(
        self,
        transaction_repo: TransactionRepository,
        user_repo: UserRepository,
        features_repo: FeaturesRepository,
        fraud_result_repo: FraudResultRepository,
    ):
        self.transaction_repo = transaction_repo
        self.user_repo = user_repo
        self.features_repo = features_repo
        self.fraud_result_repo = fraud_result_repo

    def process_transaction(self, transaction_data: TransactionCreate) -> Dict[str, Any]:
        # Получаем отправителя и получателя
        sender = self.user_repo.get_by_id(transaction_data.sender_id)
        receiver = self.user_repo.get_by_id(transaction_data.receiver_id)

        if not sender or not receiver:
            raise ValueError("Отправитель или получатель не найдены")

        # 1. Рассчитываем признаки
        features = calculate_features(
            db=self.transaction_repo.db,  # доступ к сессии
            sender=sender,
            receiver=receiver,
            transaction=transaction_data,
        )

        # 2. Rule Engine
        class FeatureObject:
            pass

        feature_obj = FeatureObject()
        for key, value in features.items():
            setattr(feature_obj, key, value)

        rule_result = calculate_risk(feature_obj)

        # 3. ML модель
        try:
            ml_result = predict_ml_risk(features)
        except Exception as e:
            print(f"ML ошибка: {e}")
            ml_result = {
                "ml_score": 0.0,
                "ml_risk_level": "LOW",
                "ml_fraud_probability": 0.0,
            }

        # 4. Combined score
        RULE_WEIGHT = 0.4
        ML_WEIGHT = 0.6
        total_score = round(
            rule_result["fraud_score"] * RULE_WEIGHT + ml_result["ml_score"] * ML_WEIGHT,
            2,
        )

        if total_score < 40:
            total_risk_level = "LOW"
        elif total_score < 80:
            total_risk_level = "MEDIUM"
        else:
            total_risk_level = "HIGH"

        # 5. Сохраняем транзакцию
        transaction = self.transaction_repo.create(
            sender_id=transaction_data.sender_id,
            receiver_id=transaction_data.receiver_id,
            amount=transaction_data.amount,
            currency=transaction_data.currency,
            transaction_type=transaction_data.transaction_type,
            payment_purpose=transaction_data.payment_purpose,
            transaction_time=transaction_data.transaction_time,
            fraud_score=int(total_score),
            risk_level=total_risk_level,
        )

        # 6. Сохраняем признаки
        self.features_repo.create(transaction.id, features)

        # 7. Сохраняем результат
        self.fraud_result_repo.create(
            transaction_id=transaction.id,
            fraud_score=rule_result["fraud_score"],
            risk_level=rule_result["risk_level"],
            triggered_rules=rule_result["triggered_rules"],
            ml_score=ml_result["ml_score"],
            ml_risk_level=ml_result["ml_risk_level"],
            ml_fraud_probability=ml_result["ml_fraud_probability"],
            total_score=total_score,
        )

        # Возвращаем результат в формате, ожидаемом фронтендом
        return {
            "id": transaction.id,
            "fraud_score": transaction.fraud_score,
            "risk_level": transaction.risk_level,
            "amount": transaction.amount,
            "currency": transaction.currency,
        }
from sqlalchemy.orm import Session
from app.models import FraudResult
from typing import Optional


class FraudResultRepository:
    def __init__(self, db: Session):
        self.db = db

    def create(
        self,
        transaction_id: int,
        fraud_score: int,
        risk_level: str,
        triggered_rules: str,
        ml_score: float,
        ml_risk_level: str,
        ml_fraud_probability: float,
        total_score: float,
    ) -> FraudResult:
        result = FraudResult(
            transaction_id=transaction_id,
            fraud_score=fraud_score,
            risk_level=risk_level,
            triggered_rules=triggered_rules,
            ml_score=ml_score,
            ml_risk_level=ml_risk_level,
            ml_fraud_probability=ml_fraud_probability,
            total_score=total_score,
        )
        self.db.add(result)
        self.db.commit()
        self.db.refresh(result)
        return result

    def get_by_transaction_id(self, transaction_id: int) -> Optional[FraudResult]:
        return self.db.query(FraudResult).filter(FraudResult.transaction_id == transaction_id).first()
from sqlalchemy.orm import Session
from app.models import TransactionFeatures
from typing import Optional


class FeaturesRepository:
    def __init__(self, db: Session):
        self.db = db

    def create(self, transaction_id: int, features: dict) -> TransactionFeatures:
        features_obj = TransactionFeatures(transaction_id=transaction_id, **features)
        self.db.add(features_obj)
        self.db.commit()
        self.db.refresh(features_obj)
        return features_obj

    def get_by_transaction_id(self, transaction_id: int) -> Optional[TransactionFeatures]:
        return self.db.query(TransactionFeatures).filter(TransactionFeatures.transaction_id == transaction_id).first()
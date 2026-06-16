from sqlalchemy.orm import Session
from app.models import Transaction, User
from typing import Optional, List
from datetime import datetime


class TransactionRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, transaction_id: int) -> Optional[Transaction]:
        return self.db.query(Transaction).filter(Transaction.id == transaction_id).first()

    def create(self, sender_id: int, receiver_id: int, amount: float, currency: str,
               transaction_type: str, payment_purpose: str, transaction_time: datetime,
               fraud_score: int, risk_level: str) -> Transaction:
        transaction = Transaction(
            sender_id=sender_id,
            receiver_id=receiver_id,
            amount=amount,
            currency=currency,
            transaction_type=transaction_type,
            payment_purpose=payment_purpose,
            transaction_time=transaction_time,
            fraud_score=fraud_score,
            risk_level=risk_level,
        )
        self.db.add(transaction)
        self.db.commit()
        self.db.refresh(transaction)
        return transaction

    def get_transactions_for_sender(self, sender_id: int, since: datetime, until: datetime) -> List[Transaction]:
        return (
            self.db.query(Transaction)
            .filter(
                Transaction.sender_id == sender_id,
                Transaction.transaction_time >= since,
                Transaction.transaction_time <= until,
            )
            .all()
        )

    def get_transactions_for_sender_receiver(self, sender_id: int, receiver_id: int) -> List[Transaction]:
        return (
            self.db.query(Transaction)
            .filter(
                Transaction.sender_id == sender_id,
                Transaction.receiver_id == receiver_id,
            )
            .all()
        )

    def get_all_with_filters(
        self,
        search: str = "",
        status: str = "",
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[List[Transaction], int]:
        query = self.db.query(Transaction).join(User, User.id == Transaction.sender_id)

        if search:
            query = query.filter(
                (User.company_name.ilike(f"%{search}%")) | (User.inn.ilike(f"%{search}%"))
            )
        if status and status != "ALL":
            query = query.filter(Transaction.risk_level == status)
        if date_from:
            query = query.filter(Transaction.transaction_time >= date_from)
        if date_to:
            query = query.filter(Transaction.transaction_time <= date_to)

        total = query.count()
        transactions = query.order_by(Transaction.transaction_time.desc()).offset(offset).limit(limit).all()
        return transactions, total

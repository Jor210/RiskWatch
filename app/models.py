from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.orm import Mapped
from sqlalchemy.orm import mapped_column
from sqlalchemy.orm import relationship

from sqlalchemy import Integer
from sqlalchemy import String
from sqlalchemy import Float
from sqlalchemy import ForeignKey
from sqlalchemy import DateTime
from sqlalchemy import Text

from datetime import datetime


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    company_name: Mapped[str] = mapped_column(
        String(255)
    )

    inn: Mapped[str] = mapped_column(
        String(12),
        unique=True
    )

    account_number: Mapped[str] = mapped_column(
        String(30),
        unique=True
    )

    country: Mapped[str] = mapped_column(
        String(100)
    )


class Transaction(Base):
    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    sender_id: Mapped[int] = mapped_column(
        ForeignKey("users.id")
    )

    receiver_id: Mapped[int] = mapped_column(
        ForeignKey("users.id")
    )

    amount: Mapped[float] = mapped_column(
        Float
    )

    currency: Mapped[str] = mapped_column(
        String(10)
    )

    transaction_type: Mapped[str] = mapped_column(
        String(50)
    )

    payment_purpose: Mapped[str] = mapped_column(
        Text
    )

    transaction_time: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow
    )

    fraud_score: Mapped[int] = mapped_column(
        Integer,
        default=0
    )

    risk_level: Mapped[str] = mapped_column(
        String(20),
        default="LOW"
    )

    sender = relationship(
        "User",
        foreign_keys=[sender_id]
    )

    receiver = relationship(
        "User",
        foreign_keys=[receiver_id]
    )
class TransactionFeatures(Base):
    __tablename__ = "transaction_features"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    transaction_id: Mapped[int] = mapped_column(
        ForeignKey("transactions.id"),
        unique=True
    )

    transactions_last_10_minutes: Mapped[int] = mapped_column(
        Integer,
        default=0
    )

    transactions_last_hour: Mapped[int] = mapped_column(
        Integer,
        default=0
    )

    transactions_last_day: Mapped[int] = mapped_column(
        Integer,
        default=0
    )

    total_amount_last_hour: Mapped[float] = mapped_column(
        Float,
        default=0
    )

    total_amount_last_day: Mapped[float] = mapped_column(
        Float,
        default=0
    )

    average_amount_last_day: Mapped[float] = mapped_column(
        Float,
        default=0
    )

    unique_receivers_last_day: Mapped[int] = mapped_column(
        Integer,
        default=0
    )

    receiver_is_new: Mapped[bool]

    receiver_transaction_count: Mapped[int] = mapped_column(
        Integer,
        default=0
    )

    transaction_hour: Mapped[int] = mapped_column(
        Integer,
        default=0
    )

    amount_deviation: Mapped[float] = mapped_column(
        Float,
        default=0
    )

    is_night_transaction: Mapped[bool]

    is_international: Mapped[bool]

    same_account: Mapped[bool]




class FraudResult(Base):
    __tablename__ = "fraud_results"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    transaction_id: Mapped[int] = mapped_column(
        ForeignKey("transactions.id"),
        unique=True
    )

    fraud_score: Mapped[int] = mapped_column(
        Integer,
        default=0
    )

    risk_level: Mapped[str] = mapped_column(
        String
    )

    triggered_rules: Mapped[str] = mapped_column(
        String
    )

    # ДОБАВИТЬ ML ПОЛЯ:
    ml_score: Mapped[float] = mapped_column(
        Float,
        default=0.0
    )

    ml_risk_level: Mapped[str] = mapped_column(
        String(20),
        default="LOW"
    )

    ml_fraud_probability: Mapped[float] = mapped_column(
        Float,
        default=0.0
    )

    total_score: Mapped[float] = mapped_column(
        Float,
        default=0.0
    )
from pydantic import BaseModel
from datetime import datetime


class UserCreate(BaseModel):
    company_name: str
    inn: str
    account_number: str
    country: str

class UserResponse(BaseModel):
    id: int
    company_name: str
    inn: str
    account_number: str
    country: str

    class Config:
        from_attributes = True

class TransactionCreate(BaseModel):
    sender_id: int
    receiver_id: int

    amount: float

    currency: str

    transaction_type: str

    payment_purpose: str

    transaction_time: datetime


# В schemas.py, обновите TransactionResponse:

class TransactionResponse(BaseModel):
    id: int
    sender_id: int
    receiver_id: int
    amount: float
    currency: str
    transaction_type: str
    payment_purpose: str
    fraud_score: int
    risk_level: str
    transaction_time: datetime
    ml_score: float = 0.0
    ml_risk_level: str = "LOW"
    total_score: float = 0.0

    class Config:
        from_attributes = True
class CheckDuplicateRequest(BaseModel):
    inn: str
    account_number: str
from sqlalchemy.orm import Session
from app.models import User
from typing import Optional, List


class UserRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, user_id: int) -> Optional[User]:
        return self.db.query(User).filter(User.id == user_id).first()

    def get_by_inn(self, inn: str) -> Optional[User]:
        return self.db.query(User).filter(User.inn == inn).first()

    def get_by_account(self, account_number: str) -> Optional[User]:
        return self.db.query(User).filter(User.account_number == account_number).first()

    def search(self, query: str, limit: int = 10) -> List[User]:
        if not query:
            return []
        return (
            self.db.query(User)
            .filter(
                (User.company_name.ilike(f"%{query}%"))
                | (User.inn.ilike(f"%{query}%"))
            )
            .limit(limit)
            .all()
        )

    def create(self, company_name: str, inn: str, account_number: str, country: str) -> User:
        user = User(
            company_name=company_name,
            inn=inn,
            account_number=account_number,
            country=country,
        )
        self.db.add(user)
        self.db.commit()
        self.db.refresh(user)
        return user

    def check_duplicate(self, inn: Optional[str] = None, account_number: Optional[str] = None) -> dict:
        errors = {}
        if inn:
            existing = self.get_by_inn(inn)
            if existing:
                errors["inn"] = f"ИНН {inn} уже используется компанией {existing.company_name}"
        if account_number:
            existing = self.get_by_account(account_number)
            if existing:
                errors["account_number"] = f"Счёт {account_number} уже используется компанией {existing.company_name}"
        return errors
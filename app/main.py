from fastapi import FastAPI, Depends, HTTPException, Request
from typing import List
from sqlalchemy.orm import Session
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.database import engine, get_db
from app.models import Base, User, Transaction          # <-- добавлены импорты User и Transaction
from app.schemas import UserCreate, TransactionCreate

# Импорты репозиториев и сервисов
from app.repositories import (
    UserRepository,
    TransactionRepository,
    FeaturesRepository,
    FraudResultRepository,
)
from app.services import (
    UserService,
    TransactionService,
    FraudDetectionService,
)

# Создание таблиц (если ещё не созданы)
Base.metadata.create_all(bind=engine)

app = FastAPI()

# Модель для проверки дубликатов (используется в эндпоинте)
class CheckDuplicateRequest(BaseModel):
    inn: str = None
    account_number: str = None


# ========== ЭНДПОИНТЫ ДЛЯ ПОЛЬЗОВАТЕЛЕЙ ==========

@app.post("/users")
def create_user(user: UserCreate, db: Session = Depends(get_db)):
    user_repo = UserRepository(db)
    user_service = UserService(user_repo)
    try:
        new_user = user_service.create_user(user)
        return new_user
    except ValueError as e:
        # Ожидаем, что ошибка содержит словарь с ошибками
        errors = e.args[0] if isinstance(e.args[0], dict) else {"detail": str(e)}
        raise HTTPException(status_code=400, detail=errors)


@app.get("/users")
def get_users(db: Session = Depends(get_db)):
    user_repo = UserRepository(db)
    return user_repo.db.query(User).all()  # теперь User импортирован


@app.get("/users/search")
def search_users(q: str = "", limit: int = 10, db: Session = Depends(get_db)):
    user_repo = UserRepository(db)
    user_service = UserService(user_repo)
    return user_service.search_users(q, limit)


@app.post("/users/check-duplicate")
def check_user_duplicate(data: CheckDuplicateRequest, db: Session = Depends(get_db)):
    user_repo = UserRepository(db)
    user_service = UserService(user_repo)
    errors = user_service.check_duplicate(data.inn, data.account_number)
    return {"errors": errors}


# ========== ЭНДПОИНТЫ ДЛЯ ТРАНЗАКЦИЙ ==========

@app.post("/transactions")
def create_transaction(transaction: TransactionCreate, db: Session = Depends(get_db)):
    # Инициализация репозиториев
    user_repo = UserRepository(db)
    transaction_repo = TransactionRepository(db)
    features_repo = FeaturesRepository(db)
    fraud_result_repo = FraudResultRepository(db)

    # Сервис обнаружения фрода
    fraud_service = FraudDetectionService(
        transaction_repo=transaction_repo,
        user_repo=user_repo,
        features_repo=features_repo,
        fraud_result_repo=fraud_result_repo,
    )

    try:
        result = fraud_service.process_transaction(transaction)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/transactions")
def get_transactions(db: Session = Depends(get_db)):
    # Просто возвращаем все транзакции (для совместимости со старым API)
    transaction_repo = TransactionRepository(db)
    return transaction_repo.db.query(Transaction).all()   # теперь Transaction импортирован


# ========== НОВЫЕ ЭНДПОИНТЫ ДЛЯ СТРАНИЦЫ ТРАНЗАКЦИЙ (API) ==========

@app.get("/api/transactions")
def get_transactions_api(
    db: Session = Depends(get_db),
    limit: int = 100,
    offset: int = 0,
    search: str = "",
    status: str = "",
    date_from: str = "",
    date_to: str = "",
):
    transaction_repo = TransactionRepository(db)
    user_repo = UserRepository(db)
    features_repo = FeaturesRepository(db)
    fraud_result_repo = FraudResultRepository(db)

    transaction_service = TransactionService(
        transaction_repo=transaction_repo,
        user_repo=user_repo,
        features_repo=features_repo,
        fraud_result_repo=fraud_result_repo,
    )

    return transaction_service.get_transactions_with_filters(
        search=search,
        status=status,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
        offset=offset,
    )


@app.get("/api/transactions/{transaction_id}/full")
def get_transaction_full(transaction_id: int, db: Session = Depends(get_db)):
    transaction_repo = TransactionRepository(db)
    user_repo = UserRepository(db)
    features_repo = FeaturesRepository(db)
    fraud_result_repo = FraudResultRepository(db)

    transaction_service = TransactionService(
        transaction_repo=transaction_repo,
        user_repo=user_repo,
        features_repo=features_repo,
        fraud_result_repo=fraud_result_repo,
    )

    result = transaction_service.get_full_transaction_details(transaction_id)
    if not result:
        raise HTTPException(status_code=404, detail="Транзакция не найдена")
    return result


# ========== HTML СТРАНИЦЫ ==========

templates = Jinja2Templates(directory="templates")

@app.get("/transaction-form", response_class=HTMLResponse)
async def get_transaction_form():
    with open("templates/transaction_form.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/transactions-page", response_class=HTMLResponse)
async def get_transactions_page():
    with open("templates/transactions.html", "r", encoding="utf-8") as f:
        return f.read()
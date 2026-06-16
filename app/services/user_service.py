from app.repositories.user_repository import UserRepository
from app.schemas import UserCreate


class UserService:
    def __init__(self, user_repo: UserRepository):
        self.user_repo = user_repo

    def create_user(self, user_data: UserCreate):
        # Проверка дубликатов
        errors = self.user_repo.check_duplicate(
            inn=user_data.inn,
            account_number=user_data.account_number,
        )
        if errors:
            # Можно вернуть ошибки или поднять исключение
            # В оригинале возвращаются ошибки в эндпоинте, но там логика в POST /users/check-duplicate
            # Мы будем поднимать HTTPException в эндпоинте, но здесь просто вернём ошибки для гибкости
            raise ValueError(errors)

        user = self.user_repo.create(
            company_name=user_data.company_name,
            inn=user_data.inn,
            account_number=user_data.account_number,
            country=user_data.country,
        )
        return user

    def search_users(self, query: str, limit: int = 10):
        return self.user_repo.search(query, limit)

    def check_duplicate(self, inn: str = None, account_number: str = None) -> dict:
        return self.user_repo.check_duplicate(inn, account_number)
import os
import sys
from logging.config import fileConfig

# Добавляем корень проекта в sys.path, чтобы импорты из app работали
# Путь к этому файлу: .../PythonProject5/app/alembic/env.py
# Корень проекта: .../PythonProject5 (поднимаемся на три уровня)
root_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if root_path not in sys.path:
    sys.path.insert(0, root_path)

from sqlalchemy import engine_from_config
from sqlalchemy import pool
from alembic import context

# Импортируем метаданные и URL из вашего приложения
from app.models import Base
from app.database import DATABASE_URL

# Это объект конфигурации Alembic
config = context.config

# Переопределяем URL, чтобы использовать тот же, что и в приложении
config.set_main_option("sqlalchemy.url", DATABASE_URL)

# Настройка логгирования (если включено в alembic.ini)
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Указываем метаданные моделей – это заставляет autogenerate работать
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Запуск миграций в 'offline' режиме."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Запуск миграций в 'online' режиме."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
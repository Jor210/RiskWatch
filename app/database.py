from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
DATABASE_URL = (
    "postgresql://postgres:258654357@localhost:5432/fraud_db"
)
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
def get_db():
    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()
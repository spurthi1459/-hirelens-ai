from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session

from api.config import get_settings


class Base(DeclarativeBase):
    pass


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    settings = get_settings()

    return create_engine(
        settings.database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
        pool_timeout=15,
        pool_recycle=300,
        connect_args={
            "connect_timeout": 10,
        },
        echo=False,
        hide_parameters=True,
    )


def get_db() -> Generator[Session, None, None]:
    with Session(
        bind=get_engine(),
        autoflush=False,
        expire_on_commit=False,
    ) as session:
        try:
            yield session
        except Exception:
            session.rollback()
            raise


def check_database() -> bool:
    try:
        with get_engine().connect() as connection:
            result = connection.execute(
                text("SELECT 1")
            ).scalar_one()

            return result == 1

    except Exception:
        return False
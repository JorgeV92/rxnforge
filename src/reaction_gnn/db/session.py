"""Database engine and session helpers."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from reaction_gnn.db.models import Base

DEFAULT_DATABASE_URL = "postgresql+psycopg://reaction_gnn:reaction_gnn@localhost:5432/reaction_gnn"


def database_url_from_env(database_url: str | None = None) -> str:
    """Resolve a database URL from explicit input, env, or local default."""
    return database_url or os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)


def get_engine(database_url: str | None = None, echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine."""
    return create_engine(database_url_from_env(database_url), echo=echo, future=True)


def init_db(engine: Engine) -> None:
    """Create database tables if they do not exist."""
    Base.metadata.create_all(engine)


@contextmanager
def session_scope(database_url: str | None = None, echo: bool = False) -> Iterator[Session]:
    """Provide a transactional session scope."""
    engine = get_engine(database_url=database_url, echo=echo)
    init_db(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()

"""SQLite engine helpers. One place that knows where the database lives."""

import os
from pathlib import Path

from sqlalchemy import Engine, inspect
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

# Importing models registers every table on SQLModel.metadata.
from app import models  # noqa: F401

DEFAULT_DB_PATH = Path(os.getenv("DB_PATH", "data/lieferly.db"))


# FastAPI runs ordinary (non-async) endpoints in a pool of worker threads.
# SQLite refuses by default to share a connection between threads, so we turn
# that check off; SQLAlchemy still hands each request its own session.
THREADS_OK = {"check_same_thread": False}


def get_engine(path: Path | str | None = None) -> Engine:
    """Return an engine for a SQLite file, or an in-memory DB if path == ":memory:"."""
    if path == ":memory:":
        # StaticPool = one shared connection. Without it every thread would open
        # its own, *empty* in-memory database (tests call the API from threads).
        return create_engine("sqlite://", connect_args=THREADS_OK, poolclass=StaticPool)
    db_path = Path(path) if path else DEFAULT_DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{db_path}", connect_args=THREADS_OK)


def schema_is_current(engine: Engine) -> bool:
    """False if the database was built before the newest columns were added."""
    columns = {c["name"] for c in inspect(engine).get_columns("audit_log")}
    queue = {c["name"] for c in inspect(engine).get_columns("review_queue")}
    return "routed_to_human" in columns and "reason" in queue


def create_tables(engine: Engine, drop_first: bool = False) -> None:
    if drop_first:
        SQLModel.metadata.drop_all(engine)
    SQLModel.metadata.create_all(engine)

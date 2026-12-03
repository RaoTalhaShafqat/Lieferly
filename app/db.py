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
    """False if the database was built by an older version of the code."""
    db = inspect(engine)
    if not {"audit_log", "review_queue", "complaints"} <= set(db.get_table_names()):
        return False
    columns = {c["name"] for c in db.get_columns("audit_log")}
    queue = {c["name"] for c in db.get_columns("review_queue")}
    # SQLite reports a UNIQUE column as a unique index or constraint, depending on how
    # the table was created, so check both.
    unique_sets = [i["column_names"] for i in db.get_indexes("complaints") if i["unique"]]
    unique_sets += [u["column_names"] for u in db.get_unique_constraints("complaints")]
    one_per_order = ["order_id"] in unique_sets
    return "outcome" in columns and "reason" in queue and one_per_order


def create_tables(engine: Engine, drop_first: bool = False) -> None:
    if drop_first:
        SQLModel.metadata.drop_all(engine)
    SQLModel.metadata.create_all(engine)

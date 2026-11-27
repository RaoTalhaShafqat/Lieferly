"""SQLite engine helpers. One place that knows where the database lives."""

import os
from pathlib import Path

from sqlalchemy import Engine
from sqlmodel import SQLModel, create_engine

# Importing models registers every table on SQLModel.metadata.
from app import models  # noqa: F401

DEFAULT_DB_PATH = Path(os.getenv("DB_PATH", "data/lieferly.db"))


def get_engine(path: Path | str | None = None) -> Engine:
    """Return an engine for a SQLite file, or an in-memory DB if path == ":memory:"."""
    if path == ":memory:":
        return create_engine("sqlite://")
    db_path = Path(path) if path else DEFAULT_DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{db_path}")


def create_tables(engine: Engine, drop_first: bool = False) -> None:
    if drop_first:
        SQLModel.metadata.drop_all(engine)
    SQLModel.metadata.create_all(engine)

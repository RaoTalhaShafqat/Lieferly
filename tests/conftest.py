"""Shared fixtures. Tests always run in mock mode with an in-memory database."""

import os
from collections.abc import Iterator

import pytest
from sqlmodel import Session

os.environ["LLM_MODE"] = "mock"  # hard rule 6: tests never call a real LLM

from app.db import get_engine  # noqa: E402
from app.models import EvidenceReport, RiskFeatures  # noqa: E402
from scripts.generate_data import Dataset, generate, write  # noqa: E402


@pytest.fixture(scope="session")
def small_dataset() -> Dataset:
    return generate(seed=7, n_users=80)


@pytest.fixture(scope="session")
def small_engine(small_dataset: Dataset):
    engine = get_engine(":memory:")
    write(small_dataset, engine)
    yield engine
    engine.dispose()  # close the SQLite connection when the test session ends


@pytest.fixture
def session(small_engine) -> Iterator[Session]:
    with Session(small_engine) as s:
        yield s


@pytest.fixture
def clean_features() -> RiskFeatures:
    """A loyal customer's first complaint: nothing suspicious."""
    return RiskFeatures(
        complaints_30d=0,
        complaints_90d=0,
        complaint_rate=0.0,
        credit_to_spend_ratio=0.0,
        same_category_streak=1,
        max_text_similarity=0.0,
        claim_contradicted=False,
        account_age_days=400,
        shared_device_or_payment_with_flagged=False,
        cohort_zscore=0.0,
    )


@pytest.fixture
def late_evidence() -> EvidenceReport:
    return EvidenceReport(
        on_time=False, minutes_late=25, prep_to_pickup_min=4, courier_detour_ratio=1.1
    )


@pytest.fixture
def on_time_evidence() -> EvidenceReport:
    return EvidenceReport(
        on_time=True, minutes_late=-3, prep_to_pickup_min=4, courier_detour_ratio=1.05
    )

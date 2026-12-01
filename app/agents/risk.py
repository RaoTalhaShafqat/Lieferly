"""Risk agent: what does the customer's history say?

No language model here on purpose. Every risk feature is a number computed
in Python (SPEC §3.2), so the same history always gives the same features.
It returns the features plus the recent complaints, which the admin view
shows next to the decision.
"""

from datetime import datetime

from pydantic import BaseModel
from sqlmodel import Session

from app import features as ft
from app.models import EvidenceReport, RiskFeatures
from app.tools import history


class RiskResult(BaseModel):
    features: RiskFeatures
    stats: history.UserStats
    recent_complaints: list[history.ComplaintRecord]  # newest first, at most 5


def run_risk(
    session: Session,
    user_id: int,
    category: str,
    message: str,
    evidence: EvidenceReport,
    as_of: datetime,
) -> RiskResult:
    return RiskResult(
        features=ft.compute_features(session, user_id, category, message, evidence, as_of),
        stats=history.get_user_stats(session, user_id, as_of),
        recent_complaints=history.get_complaint_history(session, user_id, as_of, limit=5),
    )

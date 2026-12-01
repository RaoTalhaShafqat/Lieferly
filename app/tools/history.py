"""History tools: what a customer did before a given moment.

Used by the Risk agent (and later the admin view). Like app/features.py they
only look at rows strictly before `before`, so nothing from the future leaks in.
"""

from datetime import datetime, timedelta

from pydantic import BaseModel
from sqlmodel import Session, select

from app import features as ft
from app.models import Complaint, Credit, Order, User
from app.tools.orders import ToolError


class ComplaintRecord(BaseModel):
    complaint_id: int
    order_id: int
    category: str
    text: str
    created_at: datetime


class UserStats(BaseModel):
    user_id: int
    account_age_days: int
    orders_90d: int
    spend_90d_eur: float
    complaints_90d: int
    credits_90d_eur: float


def get_complaint_history(
    session: Session, user_id: int, before: datetime, limit: int = 20
) -> list[ComplaintRecord]:
    """The user's most recent complaints before `before`, newest first."""
    rows = session.exec(
        select(Complaint)
        .where(Complaint.user_id == user_id, Complaint.created_at < before)
        .order_by(Complaint.created_at.desc(), Complaint.id.desc())
        .limit(limit)
    ).all()
    return [
        ComplaintRecord(
            complaint_id=c.id,
            order_id=c.order_id,
            category=c.category,
            text=c.text,
            created_at=c.created_at,
        )
        for c in rows
    ]


def get_user_stats(session: Session, user_id: int, as_of: datetime) -> UserStats:
    user = session.get(User, user_id)
    if user is None:
        raise ToolError(f"user {user_id} not found")
    start = as_of - timedelta(days=90)
    orders = session.exec(
        select(Order).where(
            Order.user_id == user_id, Order.placed_at >= start, Order.placed_at < as_of
        )
    ).all()
    credits = session.exec(
        select(Credit).where(
            Credit.user_id == user_id, Credit.issued_at >= start, Credit.issued_at < as_of
        )
    ).all()
    complaints = session.exec(
        select(Complaint).where(
            Complaint.user_id == user_id,
            Complaint.created_at >= start,
            Complaint.created_at < as_of,
        )
    ).all()
    return UserStats(
        user_id=user_id,
        account_age_days=ft.account_age_days(user.signup_at, as_of),
        orders_90d=len(orders),
        spend_90d_eur=round(sum(o.total_eur for o in orders), 2),
        complaints_90d=len(complaints),
        credits_90d_eur=round(sum(c.amount_eur for c in credits), 2),
    )


def similarity_to_past_complaints(
    session: Session, user_id: int, text: str, before: datetime
) -> float:
    """Highest TF-IDF similarity between `text` and the user's earlier complaints."""
    past = get_complaint_history(session, user_id, before, limit=1000)
    return ft.max_text_similarity(text, [c.text for c in past])

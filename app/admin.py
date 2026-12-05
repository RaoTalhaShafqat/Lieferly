"""Admin side: the review queue, a human's decision on a case, the audit history.

Hard rule 1 still applies here: the admin picks an *action*, never a euro
figure. "approve" pays what the engine pays for tier 1, "partial" what it pays
for tier 3, both computed by app/rules/engine.py from the order total.

Hard rule 2 / II.2.5: "warn" only records that the customer was notified and
can respond. Nothing in this file blocks or restricts an account.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from sqlmodel import Session, func, select

from app.models import AuditLog, Complaint, Credit, ReviewQueue
from app.rules.config import load_config
from app.rules.engine import credit_for_tier
from app.tools import history
from app.tools.orders import OrderInfo, get_order

Action = Literal["approve", "partial", "reject", "warn"]

# Written by scripts/evaluate.py; /metrics shows its headline numbers if present.
EVAL_SUMMARY = Path(__file__).resolve().parents[1] / "reports" / "eval.json"


class AdminError(ValueError):
    """The case doesn't exist or was already decided."""


class CaseFile(BaseModel):
    """Everything a colleague needs to decide a queued case, on one screen."""

    case_id: int  # = audit_log.id, the same id the customer's /chat reply returned
    reason: str  # score | customer_request | customer_request+score | photo_received
    status: str
    created_at: datetime
    user_id: int
    order_id: int
    message: str
    category: str
    # The engine's view (never shown to the customer).
    score: float
    tier: int
    engine_credit_eur: float  # what the engine would have paid automatically
    routed_to_human: bool
    reasons: list[str]
    clauses: list[dict[str, Any]]
    intake: dict[str, Any]
    evidence: dict[str, Any]
    features: dict[str, Any]
    # The customer, as of the moment they complained.
    order: OrderInfo
    stats: history.UserStats
    history: list[history.ComplaintRecord]  # earlier complaints, newest first
    # What each button would pay, so the admin sees it before clicking.
    approve_eur: float
    partial_eur: float
    # Credits this order already received (automatically or by an earlier admin
    # decision). If above 0, approve/partial are refused: one order, one credit.
    already_paid_eur: float
    # Filled in once decided.
    note: str | None
    user_notified: bool
    resolved_at: datetime | None
    resolved_credit_eur: float


class Resolution(BaseModel):
    action: Action
    note: str = Field(default="", max_length=1000)


def _payout(action: Action, order_total_eur: float) -> float:
    """Euro amount for an admin action. Uses the engine's own credit function."""
    tier = {"approve": 1, "partial": 3}.get(action)
    return credit_for_tier(tier, order_total_eur, load_config()) if tier else 0.0


def colleague_status(session: Session) -> dict[int, str]:
    """order_id -> review-queue status for every order a colleague has seen.

    "open" wins over a resolved status, so an order with a request still waiting
    always shows as open. The chat page uses this to lock the message box.
    """
    rows = session.exec(
        select(AuditLog.order_id, ReviewQueue.status).join(
            ReviewQueue, ReviewQueue.audit_id == AuditLog.id
        )
    ).all()
    result: dict[int, str] = {}
    for order_id, status in rows:
        if result.get(order_id) != "open":
            result[order_id] = status
    return result


def already_paid(session: Session, order_id: int) -> float:
    """Every credit this order has produced so far, from any path."""
    audits = session.exec(select(AuditLog).where(AuditLog.order_id == order_id)).all()
    automatic = sum(a.credit_eur for a in audits)
    ids = [a.id for a in audits]
    by_admin = (
        sum(
            q.resolved_credit_eur
            for q in session.exec(select(ReviewQueue).where(ReviewQueue.audit_id.in_(ids))).all()
        )
        if ids
        else 0.0
    )
    # Credits can also hang off the order's complaint (e.g. history from the generator).
    complaint_credits = session.exec(
        select(func.coalesce(func.sum(Credit.amount_eur), 0.0))
        .join(Complaint, Credit.complaint_id == Complaint.id)
        .where(Complaint.order_id == order_id)
    ).one()
    # Admin credits are linked to the complaint too when there is one, so take the
    # larger of the two views instead of adding them (no double counting).
    return round(max(automatic + by_admin, complaint_credits), 2)


def _case_file(session: Session, row: ReviewQueue) -> CaseFile:
    audit = session.get(AuditLog, row.audit_id)
    assert audit is not None  # foreign key guarantees it
    order = get_order(session, audit.order_id)
    return CaseFile(
        case_id=audit.id,
        reason=row.reason,
        status=row.status,
        created_at=row.created_at,
        user_id=audit.user_id,
        order_id=audit.order_id,
        message=audit.message,
        category=audit.category,
        score=audit.score,
        tier=audit.tier,
        engine_credit_eur=audit.engine_credit_eur,
        routed_to_human=audit.routed_to_human,
        reasons=json.loads(audit.reasons_json),
        clauses=json.loads(audit.clauses_json),
        intake=json.loads(audit.intake_json),
        evidence=json.loads(audit.evidence_json),
        features=json.loads(audit.features_json),
        order=order,
        # History and stats "as of" the complaint, so the admin sees what the
        # engine saw, not what happened afterwards.
        stats=history.get_user_stats(session, audit.user_id, audit.created_at),
        history=history.get_complaint_history(session, audit.user_id, audit.created_at, 10),
        approve_eur=_payout("approve", order.total_eur),
        partial_eur=_payout("partial", order.total_eur),
        already_paid_eur=already_paid(session, audit.order_id),
        note=row.note,
        user_notified=row.user_notified,
        resolved_at=row.resolved_at,
        resolved_credit_eur=row.resolved_credit_eur,
    )


def list_queue(session: Session, status: str = "open") -> list[CaseFile]:
    """Queued cases, oldest first. status="all" includes decided ones."""
    query = select(ReviewQueue).order_by(ReviewQueue.created_at, ReviewQueue.id)
    if status != "all":
        query = query.where(ReviewQueue.status == status)
    return [_case_file(session, row) for row in session.exec(query).all()]


def resolve(session: Session, case_id: int, resolution: Resolution, now: datetime) -> CaseFile:
    """Record a human's decision on a queued case (and pay, if they approved)."""
    row = session.exec(select(ReviewQueue).where(ReviewQueue.audit_id == case_id)).first()
    if row is None:
        raise AdminError(f"case {case_id} is not in the review queue")
    if row.status != "open":
        raise AdminError(f"case {case_id} was already decided ({row.status})")

    audit = session.get(AuditLog, case_id)
    assert audit is not None
    paid_before = already_paid(session, audit.order_id)
    if resolution.action in ("approve", "partial") and paid_before > 0:
        # Safety net: whatever path paid this order before, a second credit for the
        # same order is refused. The admin can still reject or warn.
        raise AdminError(
            f"order {audit.order_id} already received €{paid_before:.2f}; "
            "choose reject or warn instead"
        )
    amount = _payout(resolution.action, get_order(session, audit.order_id).total_eur)
    if amount > 0:
        session.add(
            Credit(
                user_id=audit.user_id,
                complaint_id=audit.complaint_id,  # None for a bare "human please"
                amount_eur=amount,
                issued_at=now,
                expires_at=now + timedelta(days=load_config().credit.expiry_days),
            )
        )
    row.status = resolution.action
    row.note = resolution.note or None
    row.resolved_at = now
    row.resolved_credit_eur = amount
    if resolution.action == "warn":
        row.user_notified = True  # II.2.5: notice + a chance to respond
    session.add(row)
    session.commit()
    session.refresh(row)
    return _case_file(session, row)


class AuditEntry(BaseModel):
    case_id: int
    created_at: datetime
    user_id: int
    order_id: int
    category: str
    message: str
    score: float
    tier: int
    credit_eur: float  # paid automatically at decision time
    engine_credit_eur: float
    routed_to_human: bool
    reasons: list[str]
    reply: str
    llm_mode: str
    sources: dict[str, str]
    # The human's decision, if the case went to the queue.
    queue_reason: str | None
    queue_status: str | None
    resolved_credit_eur: float | None


def audit_history(
    session: Session, user_id: int | None = None, limit: int = 100
) -> list[AuditEntry]:
    """Decisions, newest first, optionally for one customer."""
    query = select(AuditLog).order_by(AuditLog.created_at.desc(), AuditLog.id.desc()).limit(limit)
    if user_id is not None:
        query = query.where(AuditLog.user_id == user_id)
    entries = []
    for a in session.exec(query).all():
        q = session.exec(select(ReviewQueue).where(ReviewQueue.audit_id == a.id)).first()
        entries.append(
            AuditEntry(
                case_id=a.id,
                created_at=a.created_at,
                user_id=a.user_id,
                order_id=a.order_id,
                category=a.category,
                message=a.message,
                score=a.score,
                tier=a.tier,
                credit_eur=a.credit_eur,
                engine_credit_eur=a.engine_credit_eur,
                routed_to_human=a.routed_to_human,
                reasons=json.loads(a.reasons_json),
                reply=a.reply,
                llm_mode=a.llm_mode,
                sources=json.loads(a.sources_json),
                queue_reason=q.reason if q else None,
                queue_status=q.status if q else None,
                resolved_credit_eur=q.resolved_credit_eur if q and q.resolved_at else None,
            )
        )
    return entries


def eval_summary(path: Path = EVAL_SUMMARY) -> dict[str, Any] | None:
    """Headline numbers of the offline evaluation, or None if it hasn't been run."""
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    keys = ("complaints", "precision", "recall", "fpr_honest_complaints", "honest_auto_approved")
    return {**{k: data[k] for k in keys}, "money": data["money"]}


def metrics(session: Session) -> dict[str, Any]:
    """Live counts from the chat decisions (Milestone 4 adds the offline eval)."""
    by_tier = dict(session.exec(select(AuditLog.tier, func.count()).group_by(AuditLog.tier)).all())
    auto = session.exec(select(func.coalesce(func.sum(AuditLog.credit_eur), 0.0))).one()
    by_admin = session.exec(
        select(func.coalesce(func.sum(ReviewQueue.resolved_credit_eur), 0.0))
    ).one()
    open_cases = session.exec(
        select(func.count()).select_from(ReviewQueue).where(ReviewQueue.status == "open")
    ).one()
    handoffs = session.exec(
        select(func.count()).select_from(AuditLog).where(AuditLog.routed_to_human)
    ).one()
    return {
        "decisions": sum(by_tier.values()),
        "by_tier": {str(t): by_tier.get(t, 0) for t in (1, 2, 3, 4)},
        "handoffs_requested": handoffs,
        "open_review_cases": open_cases,
        "credits_auto_eur": round(auto, 2),
        "credits_by_admin_eur": round(by_admin, 2),
        "eval": eval_summary(),  # from reports/eval.json (scripts/evaluate.py)
    }

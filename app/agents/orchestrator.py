"""Orchestrator: runs one complaint through the whole pipeline.

The order of steps is fixed Python code, not decided by a model:

    intake -> evidence -> risk -> policy -> RULES ENGINE -> response -> save

Only the rules engine (app/rules/engine.py) decides tier and credit. The
agents around it classify, collect facts, pick clauses and write text.

Everything is saved in one database transaction at the end: the complaint,
the credit (tier 1 or 3), one audit_log row, and a review_queue row for
tier 4. If any step crashes, nothing is saved.

"I want a person" (Milestone 3): the pipeline still runs in full, so the
admin gets the same case file as for tier 4. Code then routes the case to the
review queue and pays nothing automatically. This can only ever lower an
automatic payout, never raise it. A bare request with no complaint in it
saves no complaint row, so the order's one complaint is not used up.

"Please refund me" (Milestone 4): a message that names no problem (category
`other`) can't be checked against the order data, so it never pays
automatically. The first time we ask what went wrong (no complaint row); if
the next message on that order still names no known problem, a colleague
decides (queue reason `unclear_claim`).

Follow-up after "human please": while that request is open, a complaint on
the same order is scored (so the admin sees the evidence) but joins the open
case instead of paying automatically. Otherwise the customer could be paid
once by the pipeline and once more when the admin approves the request.
"""

import json
from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from app.agents.evidence import EvidenceResult, run_evidence
from app.agents.intake import IntakeResult, asks_for_human, detect_language, run_intake
from app.agents.policy import CitedClause, clauses_for_decision, run_policy
from app.agents.response import (
    ADDED_TO_CASE,
    CLARIFY,
    DUPLICATE,
    HANDOFF,
    PHOTO_RECEIVED,
    ResponseContext,
    run_response,
)
from app.agents.risk import RiskResult, run_risk
from app.llm import LLM, Answer
from app.models import AuditLog, Category, Complaint, Credit, Decision, Order, ReviewQueue, User
from app.rules.config import load_config
from app.rules.engine import decide


class ComplaintError(ValueError):
    """The request can't be processed (unknown user or order, wrong owner)."""


class ComplaintRequest(BaseModel):
    user_id: int
    order_id: int
    message: str = Field(min_length=1, max_length=2000)
    photo_provided: bool = False


class AgentTrace(BaseModel):
    """Which agent ran how: for the explainability panel and the audit log."""

    agent: str
    source: str  # mock | live | fallback | code
    model: str | None = None
    note: str | None = None


class ComplaintCase(BaseModel):
    # decided: the engine's decision stands. handed_off: the customer asked for a
    # person. needs_details: no problem named yet, we asked what went wrong.
    # unclear_claim: still no known problem after asking, so a human decides.
    # duplicate: this order was already handled.
    status: Literal["decided", "handed_off", "needs_details", "unclear_claim", "duplicate"]
    case_id: int | None  # the audit_log id; None for a duplicate
    complaint_id: int | None
    reply: str
    tier: int | None  # the engine's tier (kept for the admin even when handed off)
    credit_paid_eur: float = 0.0  # what was actually paid now
    queue_reason: str | None = None  # set when a review_queue row was created
    joined_open_case: bool = False  # True: added to the customer's open request for a person
    llm_mode: str
    intake: IntakeResult | None = None
    evidence: EvidenceResult | None = None
    risk: RiskResult | None = None
    decision: Decision | None = None
    clauses: list[CitedClause] = []
    trace: list[AgentTrace] = []


def _trace(agent: str, answer: Answer) -> AgentTrace:
    return AgentTrace(agent=agent, source=answer.source, model=answer.model, note=answer.note)


def _check_request(session: Session, req: ComplaintRequest) -> Order:
    if session.get(User, req.user_id) is None:
        raise ComplaintError(f"unknown user {req.user_id}")
    order = session.get(Order, req.order_id)
    if order is None or order.user_id != req.user_id:
        raise ComplaintError(f"order {req.order_id} does not belong to user {req.user_id}")
    return order


def _already_complained(session: Session, order_id: int) -> bool:
    return session.exec(select(Complaint).where(Complaint.order_id == order_id)).first() is not None


def handle_complaint(
    session: Session, llm: LLM, req: ComplaintRequest, now: datetime | None = None
) -> ComplaintCase:
    now = now or datetime.now(UTC)
    order = _check_request(session, req)

    # One complaint per order: a repeat gets a polite "already handled", no new credit.
    if _already_complained(session, order.id):
        return _short_reply(llm, req.message, DUPLICATE, "duplicate")

    # 1-4: the agents gather everything the engine needs.
    intake = run_intake(llm, req.message)
    handoff = intake.value.wants_human or asks_for_human(req.message)  # code check OR model
    # An open queue row on an order that has no complaint yet can only be a bare
    # "human please". Anything sent while it is open belongs to that request.
    pending = _open_queue_row(session, order.id)
    if pending and intake.value.category == Category.OTHER:
        return _short_reply(llm, req.message, DUPLICATE, "duplicate")  # nothing new to add
    if pending:
        handoff = True  # a person was already asked for, so a person decides: no auto-pay
    evidence = run_evidence(llm, session, order.id, req.photo_provided)
    risk = run_risk(
        session, req.user_id, intake.value.category, req.message, evidence.value.report, now
    )
    policy = run_policy(llm, intake.value.category, intake.value.claim_summary)

    # 5: the rules engine decides. No model is involved in this line.
    decision = decide(
        risk.features, evidence.value.report, intake.value.category, order.total_eur, now
    )

    # 5b: routing. Code decides where the case goes; it can only ever lower the
    # automatic payout to €0, never raise it above the engine's amount.
    asked_before = _asked_for_details(session, order.id)
    route = _route(handoff, intake.value.category, decision.tier, asked_before)
    paid = decision.credit_eur if route.pays else 0.0

    # A case going to a person rests on the human-review clause, not the engine's tier.
    basis = 4 if route.queue_reason else decision.tier
    clauses = (
        policy.value
        if route.status == "needs_details"
        else _merge_clauses(policy.value, clauses_for_decision(basis))
    )

    # 6: the reply, written from the decision.
    response = run_response(
        llm,
        ResponseContext(
            language=intake.value.language,
            category=intake.value.category.value,
            claim_summary=intake.value.claim_summary,
            tier=ADDED_TO_CASE if pending else route.reply_kind,
            credit_eur=paid,
            credit_expires_on=decision.credit_expires_on if route.pays else None,
        ),
    )

    trace = [
        _trace("intake", intake),
        _trace("evidence", evidence),
        AgentTrace(agent="risk", source="code"),
        _trace("policy", policy),
        AgentTrace(agent="rules_engine", source="code"),
        _trace("response", response),
    ]
    case = ComplaintCase(
        status=route.status,
        case_id=None,
        complaint_id=None,
        reply=response.value.reply,
        tier=decision.tier,
        credit_paid_eur=paid,
        queue_reason=route.queue_reason,
        joined_open_case=pending is not None,
        llm_mode=llm.mode,
        intake=intake.value,
        evidence=evidence.value,
        risk=risk,
        decision=decision,
        clauses=clauses,
        trace=trace,
    )
    try:
        _save(session, req, case, now, pending)
    except IntegrityError:
        # Another request for this order was saved a moment earlier (double click,
        # retry). The database's one-complaint-per-order rule refused this one, and
        # the rollback drops its credit and audit row too.
        session.rollback()
        return _short_reply(llm, req.message, DUPLICATE, "duplicate")
    return case


def _short_reply(llm: LLM, message: str, kind: int, status: str) -> ComplaintCase:
    """A reply that needs no pipeline run (duplicate complaint)."""
    ctx = ResponseContext(
        language=detect_language(message),  # no model call needed for this
        category="other",
        claim_summary="",
        tier=kind,
        credit_eur=0.0,
        credit_expires_on=None,
    )
    response = run_response(llm, ctx)
    return ComplaintCase(
        status=status,
        case_id=None,
        complaint_id=None,
        reply=response.value.reply,
        tier=None,
        llm_mode=llm.mode,
        trace=[_trace("response", response)],
    )


def _open_queue_row(session: Session, order_id: int) -> ReviewQueue | None:
    """An unresolved review-queue row for this order, if there is one."""
    return session.exec(
        select(ReviewQueue)
        .join(AuditLog, ReviewQueue.audit_id == AuditLog.id)
        .where(AuditLog.order_id == order_id, ReviewQueue.status == "open")
    ).first()


class Route(BaseModel):
    """Where a scored case goes. Decided by code, from the engine's tier and two flags."""

    status: str
    reply_kind: int  # an engine tier 1-4, or HANDOFF / CLARIFY
    queue_reason: str | None  # None = no review_queue row
    pays: bool  # False = nothing is paid automatically


def _route(handoff: bool, category: Category, tier: int, asked_before: bool) -> Route:
    """Checked in order: asked for a person > tier 4 > no problem named > normal."""
    if handoff:
        reason = "customer_request+score" if tier == 4 else "customer_request"
        return Route(status="handed_off", reply_kind=HANDOFF, queue_reason=reason, pays=False)
    if tier == 4:  # hard rule 2
        return Route(status="decided", reply_kind=4, queue_reason="score", pays=False)
    if category == Category.OTHER:
        # Nothing we could check against the order data, so no automatic money.
        if not asked_before:
            return Route(status="needs_details", reply_kind=CLARIFY, queue_reason=None, pays=False)
        return Route(status="unclear_claim", reply_kind=4, queue_reason="unclear_claim", pays=False)
    return Route(status="decided", reply_kind=tier, queue_reason=None, pays=True)


def _asked_for_details(session: Session, order_id: int) -> bool:
    """Did we already ask this order's customer what went wrong?"""
    row = session.exec(
        select(AuditLog).where(AuditLog.order_id == order_id, AuditLog.outcome == "needs_details")
    ).first()
    return row is not None


def _merge_clauses(first: list[CitedClause], second: list[CitedClause]) -> list[CitedClause]:
    merged = list(first)
    for c in second:
        if all(m.id != c.id for m in merged):
            merged.append(c)
    return merged


def _save(
    session: Session,
    req: ComplaintRequest,
    case: ComplaintCase,
    now: datetime,
    pending: ReviewQueue | None = None,
) -> None:
    """Write complaint, credit, audit row and (tier 4) review-queue row in one commit.

    `pending` is the customer's open request for a person on this order, if any:
    the new decision replaces its case file instead of opening a second case.
    """
    d = case.decision
    assert d is not None and case.intake is not None and case.evidence is not None
    assert case.risk is not None

    # A bare "human please" or a message that names no problem is not a
    # complaint yet: no complaint row, so the order's one complaint stays free.
    bare_handoff = case.status == "handed_off" and case.intake.category == Category.OTHER
    complaint = None
    if not bare_handoff and case.status != "needs_details":
        complaint = Complaint(
            user_id=req.user_id,
            order_id=req.order_id,
            category=case.intake.category.value,
            text=req.message,
            photo_provided=req.photo_provided,
            created_at=now,
            is_genuine=None,  # unknown for real chat complaints
        )
        session.add(complaint)
        session.flush()  # sends the INSERT so complaint.id is filled in

    complaint_id = complaint.id if complaint else None
    if case.credit_paid_eur > 0:
        session.add(
            Credit(
                user_id=req.user_id,
                complaint_id=complaint_id,
                amount_eur=case.credit_paid_eur,
                issued_at=now,
                expires_at=now + timedelta(days=load_config().credit.expiry_days),
            )
        )

    audit = AuditLog(
        created_at=now,
        user_id=req.user_id,
        order_id=req.order_id,
        complaint_id=complaint_id,
        category=case.intake.category.value,
        intake_json=case.intake.model_dump_json(),
        evidence_json=case.evidence.model_dump_json(),
        features_json=case.risk.features.model_dump_json(),
        score=d.score,
        tier=d.tier,
        credit_eur=case.credit_paid_eur,
        engine_credit_eur=d.credit_eur,
        routed_to_human=case.status == "handed_off",
        outcome=case.status,
        message=req.message,
        reasons_json=json.dumps(d.reasons),
        clauses_json=json.dumps([c.model_dump() for c in case.clauses]),
        reply=case.reply,
        llm_mode=case.llm_mode,
        sources_json=json.dumps({t.agent: t.source for t in case.trace}),
    )
    session.add(audit)
    session.flush()

    # Hard rule 2: tier 4 (and every "I want a person") goes to a human.
    if case.queue_reason and pending:
        # Point the open case at this richer decision: the admin now sees the real
        # complaint, its evidence and score, and decides once for the whole order.
        pending.audit_id = audit.id
        pending.reason = case.queue_reason
        session.add(pending)
    elif case.queue_reason:
        session.add(
            ReviewQueue(
                audit_id=audit.id,
                user_id=req.user_id,
                created_at=now,
                reason=case.queue_reason,
            )
        )

    session.commit()
    case.case_id = audit.id
    case.complaint_id = complaint_id


class PhotoResult(BaseModel):
    case_id: int
    reply: str
    queued: bool  # False if the photo was already received earlier


def handle_photo(
    session: Session, llm: LLM, case_id: int, now: datetime | None = None
) -> PhotoResult:
    """A tier-2 customer sends the photo they were asked for.

    We don't inspect images (SPEC §2), so code alone never pays because a
    photo arrived: the case goes to a colleague with reason photo_received.
    """
    now = now or datetime.now(UTC)
    audit = session.get(AuditLog, case_id)
    if audit is None or audit.tier != 2 or audit.outcome != "decided" or audit.complaint_id is None:
        raise ComplaintError(f"case {case_id} is not waiting for a photo")

    already = session.exec(select(ReviewQueue).where(ReviewQueue.audit_id == case_id)).first()
    if already is None:
        complaint = session.get(Complaint, audit.complaint_id)
        assert complaint is not None
        complaint.photo_provided = True
        session.add(complaint)
        session.add(
            ReviewQueue(
                audit_id=case_id, user_id=audit.user_id, created_at=now, reason="photo_received"
            )
        )
        session.commit()

    language = json.loads(audit.intake_json).get("language", "en")
    ctx = ResponseContext(
        language=language,
        category=audit.category,
        claim_summary="",
        tier=PHOTO_RECEIVED,
        credit_eur=0.0,
        credit_expires_on=None,
    )
    reply = run_response(llm, ctx).value.reply
    return PhotoResult(case_id=case_id, reply=reply, queued=already is None)

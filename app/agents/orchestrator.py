"""Orchestrator: runs one complaint through the whole pipeline.

The order of steps is fixed Python code, not decided by a model:

    intake -> evidence -> risk -> policy -> RULES ENGINE -> response -> save

Only the rules engine (app/rules/engine.py) decides tier and credit. The
agents around it classify, collect facts, pick clauses and write text.

Everything is saved in one database transaction at the end: the complaint,
the credit (tier 1 or 3), one audit_log row, and a review_queue row for
tier 4. If any step crashes, nothing is saved.
"""

import json
from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field
from sqlmodel import Session, select

from app.agents.evidence import EvidenceResult, run_evidence
from app.agents.intake import IntakeResult, detect_language, run_intake
from app.agents.policy import CitedClause, clauses_for_decision, run_policy
from app.agents.response import ResponseContext, run_response
from app.agents.risk import RiskResult, run_risk
from app.llm import LLM, Answer
from app.models import AuditLog, Complaint, Credit, Decision, Order, ReviewQueue, User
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
    status: Literal["decided", "duplicate"]
    case_id: int | None  # the audit_log id; None for a duplicate
    complaint_id: int | None
    reply: str
    tier: int | None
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
        ctx = ResponseContext(
            language=detect_language(req.message),  # no model call needed for this
            category="other",
            claim_summary="",
            tier=0,
            credit_eur=0.0,
            credit_expires_on=None,
        )
        response = run_response(llm, ctx)
        return ComplaintCase(
            status="duplicate",
            case_id=None,
            complaint_id=None,
            reply=response.value.reply,
            tier=None,
            llm_mode=llm.mode,
            trace=[_trace("response", response)],
        )

    # 1-4: the agents gather everything the engine needs.
    intake = run_intake(llm, req.message)
    evidence = run_evidence(llm, session, order.id, req.photo_provided)
    risk = run_risk(
        session, req.user_id, intake.value.category, req.message, evidence.value.report, now
    )
    policy = run_policy(llm, intake.value.category, intake.value.claim_summary)

    # 5: the rules engine decides. No model is involved in this line.
    decision = decide(
        risk.features, evidence.value.report, intake.value.category, order.total_eur, now
    )

    clauses = _merge_clauses(policy.value, clauses_for_decision(decision.tier))

    # 6: the reply, written from the decision.
    response = run_response(
        llm,
        ResponseContext(
            language=intake.value.language,
            category=intake.value.category.value,
            claim_summary=intake.value.claim_summary,
            tier=decision.tier,
            credit_eur=decision.credit_eur,
            credit_expires_on=decision.credit_expires_on,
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
        status="decided",
        case_id=None,
        complaint_id=None,
        reply=response.value.reply,
        tier=decision.tier,
        llm_mode=llm.mode,
        intake=intake.value,
        evidence=evidence.value,
        risk=risk,
        decision=decision,
        clauses=clauses,
        trace=trace,
    )
    _save(session, req, case, now)
    return case


def _merge_clauses(first: list[CitedClause], second: list[CitedClause]) -> list[CitedClause]:
    merged = list(first)
    for c in second:
        if all(m.id != c.id for m in merged):
            merged.append(c)
    return merged


def _save(session: Session, req: ComplaintRequest, case: ComplaintCase, now: datetime) -> None:
    """Write complaint, credit, audit row and (tier 4) review-queue row in one commit."""
    d = case.decision
    assert d is not None and case.intake is not None and case.evidence is not None
    assert case.risk is not None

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

    if d.credit_eur > 0:
        session.add(
            Credit(
                user_id=req.user_id,
                complaint_id=complaint.id,
                amount_eur=d.credit_eur,
                issued_at=now,
                expires_at=now + timedelta(days=load_config().credit.expiry_days),
            )
        )

    audit = AuditLog(
        created_at=now,
        user_id=req.user_id,
        order_id=req.order_id,
        complaint_id=complaint.id,
        category=case.intake.category.value,
        intake_json=case.intake.model_dump_json(),
        evidence_json=case.evidence.model_dump_json(),
        features_json=case.risk.features.model_dump_json(),
        score=d.score,
        tier=d.tier,
        credit_eur=d.credit_eur,
        reasons_json=json.dumps(d.reasons),
        clauses_json=json.dumps([c.model_dump() for c in case.clauses]),
        reply=case.reply,
        llm_mode=case.llm_mode,
        sources_json=json.dumps({t.agent: t.source for t in case.trace}),
    )
    session.add(audit)
    session.flush()

    if d.tier == 4:  # hard rule 2: tier 4 goes to a human, nothing automatic
        session.add(ReviewQueue(audit_id=audit.id, user_id=req.user_id, created_at=now))

    session.commit()
    case.case_id = audit.id
    case.complaint_id = complaint.id

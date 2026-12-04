"""End-to-end tests of the complaint pipeline on a fresh in-memory database."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError
from sqlmodel import Session, func, select

from app.agents.orchestrator import ComplaintError, ComplaintRequest, handle_complaint
from app.db import get_engine
from app.llm import LiveLLM, MockLLM
from app.models import AuditLog, Complaint, Credit, Order, ReviewQueue, User
from app.settings import Settings
from scripts.generate_data import generate, write

NOW = datetime(2026, 11, 2, 12, 0, tzinfo=UTC)  # the day after the data window ends


@pytest.fixture
def db():
    """A fresh database per test, because these tests write to it."""
    engine = get_engine(":memory:")
    write(generate(seed=7, n_users=40), engine)
    with Session(engine) as s:
        yield s
    engine.dispose()


def count(s: Session, table) -> int:
    return s.exec(select(func.count()).select_from(table)).one()


def fresh_order(s: Session, persona: str, late: bool | None = None) -> Order:
    """An order of a user with this persona that has no complaint yet.

    late=True picks one delivered >10 min after the estimate, late=False one on time.
    (Tests may read the persona; the app code never does.)
    """
    complained = set(s.exec(select(Complaint.order_id)).all())
    for u in s.exec(select(User).where(User.persona == persona)).all():
        for o in s.exec(select(Order).where(Order.user_id == u.id)).all():
            minutes = (o.delivered_at - o.promised_at).total_seconds() / 60
            if o.id in complained:
                continue
            if late is None or (late and minutes > 10) or (late is False and minutes < 0):
                return o
    raise LookupError(persona)


def complain(s: Session, order: Order, text: str, llm=None, now=NOW):
    req = ComplaintRequest(user_id=order.user_id, order_id=order.id, message=text)
    return handle_complaint(s, llm or MockLLM(), req, now)


def test_late_order_from_a_quiet_customer_is_auto_approved(db):
    order = fresh_order(db, "honest_rare", late=True)
    before = (count(db, Complaint), count(db, Credit), count(db, AuditLog))

    case = complain(db, order, "The courier arrived very late, food was fine otherwise.")

    assert case.status == "decided" and case.tier == 1
    assert case.decision.credit_eur == round(min(order.total_eur * 0.3, 10), 2)
    assert (count(db, Complaint), count(db, Credit), count(db, AuditLog)) == (
        before[0] + 1,
        before[1] + 1,
        before[2] + 1,
    )
    credit = db.exec(select(Credit).where(Credit.complaint_id == case.complaint_id)).one()
    assert credit.amount_eur == case.decision.credit_eur
    assert credit.expires_at == NOW + timedelta(days=182)
    assert "€" in case.reply


def test_audit_row_holds_the_whole_explanation(db):
    order = fresh_order(db, "honest_rare", late=True)
    case = complain(db, order, "Delivery was way too late.")
    row = db.get(AuditLog, case.case_id)

    assert row.complaint_id == case.complaint_id
    assert (row.score, row.tier, row.credit_eur) == (
        case.decision.score,
        case.decision.tier,
        case.decision.credit_eur,
    )
    assert json.loads(row.reasons_json) == case.decision.reasons
    assert json.loads(row.features_json) == case.risk.features.model_dump()
    assert json.loads(row.intake_json)["category"] == "late"
    assert "report" in json.loads(row.evidence_json)
    assert {c["id"] for c in json.loads(row.clauses_json)} >= {"IV.9", "III.3.4.1", "III.3.4.2"}
    assert row.reply == case.reply
    assert row.llm_mode == "mock"
    assert json.loads(row.sources_json) == {
        "intake": "mock",
        "evidence": "mock",
        "risk": "code",
        "policy": "mock",
        "rules_engine": "code",
        "response": "mock",
    }


def test_repeated_copy_paste_claim_goes_to_human_review(db):
    order = fresh_order(db, "serial_abuser", late=False)
    # Re-use the user's own most recent complaint text, the way the persona does.
    last = db.exec(
        select(Complaint)
        .where(Complaint.user_id == order.user_id)
        .order_by(Complaint.created_at.desc())
    ).first()

    case = complain(db, order, last.text)

    assert case.tier == 4 and case.decision.credit_eur == 0
    queue = db.exec(select(ReviewQueue).where(ReviewQueue.audit_id == case.case_id)).one()
    assert queue.status == "open" and queue.user_notified is False
    assert db.exec(select(Credit).where(Credit.complaint_id == case.complaint_id)).first() is None
    assert "fraud" not in case.reply.lower() and "abuse" not in case.reply.lower()
    assert "II.2.5" in [c.id for c in case.clauses]


def test_second_complaint_on_same_order_is_refused(db):
    order = fresh_order(db, "honest_rare", late=True)
    complain(db, order, "It was late.")
    before = (count(db, Complaint), count(db, Credit), count(db, AuditLog))

    again = complain(db, order, "It was late!!")

    assert again.status == "duplicate" and again.case_id is None and again.tier is None
    assert "already" in again.reply
    assert (count(db, Complaint), count(db, Credit), count(db, AuditLog)) == before


def test_new_complaint_becomes_part_of_history(db):
    order = fresh_order(db, "honest_rare", late=True)
    first = complain(db, order, "It was late.")
    other = next(
        o
        for o in db.exec(select(Order).where(Order.user_id == order.user_id)).all()
        if o.id != order.id
        and db.exec(select(Complaint).where(Complaint.order_id == o.id)).first() is None
    )
    second = complain(db, other, "It was late.", now=NOW + timedelta(hours=1))
    assert second.risk.features.complaints_30d == first.risk.features.complaints_30d + 1
    assert second.risk.recent_complaints[0].complaint_id == first.complaint_id


@pytest.mark.parametrize(
    ("user_id", "order_id"),
    [(10**6, 1), (1, 10**6)],
)
def test_unknown_user_or_order_is_rejected(db, user_id, order_id):
    with pytest.raises(ComplaintError):
        handle_complaint(
            db, MockLLM(), ComplaintRequest(user_id=user_id, order_id=order_id, message="late"), NOW
        )


def test_order_of_another_user_is_rejected(db):
    order = db.exec(select(Order)).first()
    other_user = order.user_id + 1
    with pytest.raises(ComplaintError, match="does not belong"):
        handle_complaint(
            db, MockLLM(), ComplaintRequest(user_id=other_user, order_id=order.id, message="x"), NOW
        )


@pytest.mark.parametrize("text", ["", "x" * 2001])
def test_message_length_is_validated(text):
    with pytest.raises(ValidationError):
        ComplaintRequest(user_id=1, order_id=1, message=text)


def test_live_mode_still_decides_when_every_model_call_fails(db):
    """No network in tests: every call raises, so every agent falls back."""
    from tests.fakes import FakeClient

    llm = LiveLLM(
        FakeClient(default=ConnectionError("offline")),
        Settings("live", "small-model", "large-model", ":memory:", True),
    )
    order = fresh_order(db, "honest_rare", late=True)
    case = complain(db, order, "The courier arrived very late.", llm=llm)

    assert case.status == "decided" and case.tier == 1  # same decision as mock mode
    sources = {t.agent: t.source for t in case.trace}
    assert sources == {
        "intake": "fallback",
        "evidence": "fallback",
        "risk": "code",
        "policy": "fallback",
        "rules_engine": "code",
        "response": "fallback",
    }
    assert db.get(AuditLog, case.case_id).llm_mode == "live"


# --- "I want a person" (Milestone 3) ------------------------------------------


def test_bare_human_request_goes_to_queue_without_using_up_the_order(db):
    order = fresh_order(db, "honest_rare", late=True)
    before = (count(db, Complaint), count(db, Credit))

    case = complain(db, order, "Can I please talk to a human?")

    assert case.status == "handed_off" and case.credit_paid_eur == 0
    assert case.queue_reason == "customer_request"
    assert "colleague" in case.reply and "€" not in case.reply
    assert "II.2.5" in [c.id for c in case.clauses]  # rests on the human-review clause
    # Nothing paid and no complaint row: the order's one complaint is still free.
    assert (count(db, Complaint), count(db, Credit)) == before
    row = db.get(AuditLog, case.case_id)
    assert row.routed_to_human and row.complaint_id is None and row.credit_eur == 0
    assert row.message == "Can I please talk to a human?"
    queued = db.exec(select(ReviewQueue).where(ReviewQueue.audit_id == case.case_id)).one()
    assert queued.reason == "customer_request" and queued.status == "open"

    # The customer can still describe the real problem on the same order. It joins
    # the open request (one case, decided by a person) instead of paying on its own.
    credits_before, queue_before = count(db, Credit), count(db, ReviewQueue)
    later = complain(db, order, "The delivery was very late.")
    assert later.status == "handed_off" and later.joined_open_case
    assert later.complaint_id is not None and later.credit_paid_eur == 0
    assert later.decision.credit_eur > 0  # what the engine would pay, kept for the admin
    assert count(db, Credit) == credits_before
    assert "added" in later.reply
    db.refresh(queued)
    assert queued.audit_id == later.case_id and queued.status == "open"  # same case, new file
    assert count(db, ReviewQueue) == queue_before  # no second case


def test_complaint_plus_human_request_keeps_the_engine_result_for_the_admin(db):
    order = fresh_order(db, "honest_rare", late=True)
    case = complain(db, order, "My food came really late, I want to speak to a real person.")

    assert case.status == "handed_off" and case.intake.category.value == "late"
    assert case.decision.tier == 1 and case.decision.credit_eur > 0  # what the engine says
    assert case.credit_paid_eur == 0  # ...but nothing is paid automatically
    row = db.get(AuditLog, case.case_id)
    assert row.engine_credit_eur == case.decision.credit_eur and row.credit_eur == 0
    assert json.loads(row.features_json) and json.loads(row.evidence_json)
    assert row.complaint_id is not None  # a real complaint is in the message
    assert db.exec(select(Credit).where(Credit.complaint_id == row.complaint_id)).first() is None


def test_german_human_request_gets_a_german_handoff_reply(db):
    order = fresh_order(db, "honest_rare")
    case = complain(db, order, "Ich möchte bitte mit einem Menschen sprechen.")
    assert case.status == "handed_off" and "Kolleg" in case.reply


def test_repeated_bare_human_request_is_not_queued_twice(db):
    order = fresh_order(db, "honest_rare")
    complain(db, order, "human please")
    queued = count(db, ReviewQueue)
    again = complain(db, order, "HUMAN PLEASE")
    assert again.status == "duplicate" and count(db, ReviewQueue) == queued


def test_high_score_plus_human_request_records_both_reasons(db):
    order = fresh_order(db, "serial_abuser", late=False)
    last = db.exec(
        select(Complaint).where(Complaint.user_id == order.user_id).order_by(Complaint.id.desc())
    ).first()
    case = complain(db, order, f"{last.text} Get me a manager.")
    if case.decision.tier == 4:
        assert case.queue_reason == "customer_request+score"
    else:
        assert case.queue_reason == "customer_request"


def test_model_flag_alone_also_hands_off(db):
    """If the live model sets wants_human, the case is handed off even without keywords."""
    from app.agents.intake import IntakeResult
    from tests.fakes import FakeClient, parsed

    order = fresh_order(db, "honest_rare")
    intake = IntakeResult(category="cold", claim_summary="Cold.", language="en", wants_human=True)
    # Only intake answers "live"; every later call fails and falls back to mock.
    client = FakeClient(parse=[parsed(intake)], default=RuntimeError("offline"))
    llm = LiveLLM(client, Settings("live", "s", "l", ":memory:", True))
    case = complain(db, order, "Food was cold. Please get someone who can actually help.", llm)
    assert case.status == "handed_off" and case.credit_paid_eur == 0


# --- tier-2 photo follow-up ---------------------------------------------------


def _tier2_case(db):
    """Find an order whose complaint lands in tier 2 (score 30-55)."""
    for persona in ("opportunist", "honest_unlucky", "honest_rare", "serial_abuser"):
        for o in db.exec(
            select(Order).join(User).where(User.persona == persona).order_by(Order.id.desc())
        ).all():
            if db.exec(select(Complaint).where(Complaint.order_id == o.id)).first():
                continue
            case = complain(db, o, "The food was cold.")
            if case.tier == 2 and case.status == "decided":
                return case
    pytest.skip("no tier-2 case in this small dataset")


def test_photo_for_tier2_goes_to_a_colleague(db):
    from app.agents.orchestrator import handle_photo

    case = _tier2_case(db)
    result = handle_photo(db, MockLLM(), case.case_id, NOW)

    assert result.queued and "photo" in result.reply.lower()
    queued = db.exec(select(ReviewQueue).where(ReviewQueue.audit_id == case.case_id)).one()
    assert queued.reason == "photo_received"
    assert db.get(Complaint, case.complaint_id).photo_provided
    assert db.exec(select(Credit).where(Credit.complaint_id == case.complaint_id)).first() is None
    # Sending it twice doesn't queue it twice.
    assert handle_photo(db, MockLLM(), case.case_id, NOW).queued is False


def test_photo_for_a_case_that_did_not_ask_for_one_is_refused(db):
    from app.agents.orchestrator import handle_photo

    case = complain(db, fresh_order(db, "honest_rare", late=True), "It was late.")
    assert case.tier == 1
    with pytest.raises(ComplaintError):
        handle_photo(db, MockLLM(), case.case_id, NOW)
    with pytest.raises(ComplaintError):
        handle_photo(db, MockLLM(), 999_999, NOW)


# --- "please refund me": no problem named (Milestone 4) -----------------------


def test_refund_request_without_a_problem_pays_nothing_and_asks_what_went_wrong(db):
    """The gap found in live testing: 'please refund me' on an on-time order paid 30%."""
    order = fresh_order(db, "opportunist", late=False)
    before = (count(db, Complaint), count(db, Credit), count(db, ReviewQueue))

    case = complain(db, order, "Please refund me")

    assert case.status == "needs_details" and case.credit_paid_eur == 0
    assert "what the problem" in case.reply and "€" not in case.reply
    assert (count(db, Complaint), count(db, Credit), count(db, ReviewQueue)) == before
    row = db.get(AuditLog, case.case_id)
    assert row.outcome == "needs_details" and row.complaint_id is None and row.credit_eur == 0


def test_follow_up_naming_a_problem_gets_the_normal_checks(db):
    order = fresh_order(db, "opportunist", late=False)
    complain(db, order, "Please refund me")

    case = complain(db, order, "It came late.")

    assert case.status == "decided" and case.intake.category.value == "late"
    # The order was on time, so the claim is now checked and contradicted.
    assert case.risk.features.claim_contradicted is True
    assert case.decision.contributions["claim_contradicted"] > 0


def test_second_message_still_without_a_known_problem_goes_to_a_person(db):
    order = fresh_order(db, "honest_rare")
    complain(db, order, "Something was off with my order.")

    case = complain(db, order, "I was charged twice for it.")

    assert case.status == "unclear_claim" and case.credit_paid_eur == 0
    assert case.queue_reason == "unclear_claim" and "colleague" in case.reply
    assert case.complaint_id is not None  # now it counts as the order's complaint
    queued = db.exec(select(ReviewQueue).where(ReviewQueue.audit_id == case.case_id)).one()
    assert queued.reason == "unclear_claim"
    assert complain(db, order, "Hello?").status == "duplicate"


def test_route_order_of_checks():
    from app.agents.orchestrator import _route
    from app.models import Category

    assert _route(True, Category.OTHER, 1, False).status == "handed_off"
    assert _route(False, Category.OTHER, 4, False).queue_reason == "score"  # tier 4 wins
    assert _route(False, Category.OTHER, 1, False).pays is False
    assert _route(False, Category.COLD, 1, False).pays is True


def test_database_refuses_a_second_complaint_for_the_same_order(db):
    """Red team R9: even if two requests both pass the 'already complained?' check."""
    from unittest.mock import patch

    order = fresh_order(db, "honest_rare", late=True)
    first = complain(db, order, "Late delivery.")
    credits = count(db, Credit)
    # Pretend the earlier check didn't see the first complaint, like a request that
    # arrived at the same instant.
    with patch("app.agents.orchestrator._already_complained", return_value=False):
        second = complain(db, order, "Late delivery!!")
    assert first.status == "decided" and second.status == "duplicate"
    assert count(db, Credit) == credits
    assert len(db.exec(select(Complaint).where(Complaint.order_id == order.id)).all()) == 1

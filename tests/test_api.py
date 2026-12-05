"""HTTP tests: every endpoint, called the way the browser calls it."""

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app import admin
from app.db import get_engine
from app.llm import MockLLM
from app.main import create_app
from app.models import Complaint, Credit, Order, User
from app.settings import Settings
from scripts.generate_data import generate, write

NOW = datetime(2026, 11, 2, 12, 0, tzinfo=UTC)


def make_settings(demo_mode: bool = True) -> Settings:
    return Settings("mock", "s", "l", ":memory:", False, demo_now=NOW, demo_mode=demo_mode)


@pytest.fixture
def engine():
    e = get_engine(":memory:")
    write(generate(seed=7, n_users=40), e)
    yield e
    e.dispose()


@pytest.fixture
def client(engine):
    # `with` runs the app's startup code (lifespan), like uvicorn does.
    with TestClient(create_app(make_settings(), engine, MockLLM())) as c:
        yield c


def fresh_order(engine, persona: str, late: bool | None = None) -> tuple[int, int]:
    with Session(engine) as s:
        complained = set(s.exec(select(Complaint.order_id)).all())
        for u in s.exec(select(User).where(User.persona == persona)).all():
            for o in s.exec(select(Order).where(Order.user_id == u.id)).all():
                minutes = (o.delivered_at - o.promised_at).total_seconds() / 60
                if o.id in complained:
                    continue
                if late is None or (late and minutes > 10) or (late is False and minutes < 0):
                    return u.id, o.id
    raise LookupError(persona)


def chat(client, user_id, order_id, message, photo=False):
    body = {"user_id": user_id, "order_id": order_id, "message": message, "photo": photo}
    return client.post("/chat", json=body)


def test_index_serves_the_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Lieferly" in r.text


def test_info(client):
    assert client.get("/info").json() == {
        "llm_mode": "mock",
        "demo_mode": True,
        "demo_now": NOW.isoformat(),
    }


def test_chat_returns_reply_tier_case_and_explanation(client, engine):
    user_id, order_id = fresh_order(engine, "honest_rare", late=True)
    r = chat(client, user_id, order_id, "The delivery was really late.")
    assert r.status_code == 200
    body = r.json()
    assert body["tier"] == 1 and body["status"] == "decided" and body["case_id"]
    assert "€" in body["reply"]
    ex = body["explain"]
    assert ex["decision"]["score"] < 30 and ex["intake"]["category"] == "late"
    assert ex["evidence"]["report"]["on_time"] is False
    assert {"intake", "evidence", "risk", "policy", "rules_engine", "response"} == {
        t["agent"] for t in ex["trace"]
    }


def test_explanation_is_hidden_when_demo_mode_is_off(engine):
    with TestClient(create_app(make_settings(demo_mode=False), engine, MockLLM())) as c:
        user_id, order_id = fresh_order(engine, "honest_rare")
        assert chat(c, user_id, order_id, "Food was cold").json()["explain"] is None


def test_chat_rejects_bad_input(client, engine):
    user_id, order_id = fresh_order(engine, "honest_rare")
    assert chat(client, user_id, order_id, "").status_code == 422  # empty message
    assert chat(client, user_id + 1, order_id, "cold").status_code == 404  # not their order
    assert chat(client, 99999, order_id, "cold").status_code == 404


def test_duplicate_complaint(client, engine):
    user_id, order_id = fresh_order(engine, "honest_rare")
    chat(client, user_id, order_id, "Food was cold")
    r = chat(client, user_id, order_id, "Still cold!").json()
    assert r["status"] == "duplicate" and r["case_id"] is None


def test_human_request_reaches_the_admin_with_the_full_case_file(client, engine):
    user_id, order_id = fresh_order(engine, "honest_rare", late=True)
    r = chat(client, user_id, order_id, "human please").json()
    assert r["status"] == "handed_off" and "colleague" in r["reply"]

    queue = client.get("/admin/queue").json()
    case = next(c for c in queue if c["case_id"] == r["case_id"])
    assert case["reason"] == "customer_request" and case["message"] == "human please"
    # The same details a tier-4 case has.
    for key in ("score", "tier", "reasons", "evidence", "features", "order", "stats", "history"):
        assert key in case
    assert case["order"]["order_id"] == order_id and case["stats"]["user_id"] == user_id
    assert case["approve_eur"] == round(min(case["order"]["total_eur"] * 0.3, 10), 2)


def test_admin_approve_pays_the_engine_amount(client, engine):
    user_id, order_id = fresh_order(engine, "honest_rare", late=True)
    case_id = chat(client, user_id, order_id, "Late food, can I talk to a manager?").json()[
        "case_id"
    ]
    r = client.post(f"/admin/queue/{case_id}", json={"action": "approve", "note": "fine"})
    assert r.status_code == 200
    decided = r.json()
    assert decided["status"] == "approve" and decided["resolved_credit_eur"] > 0
    assert decided["resolved_credit_eur"] == decided["approve_eur"]
    with Session(engine) as s:
        credit = s.exec(select(Credit).where(Credit.issued_at == NOW)).all()
        assert [c.amount_eur for c in credit] == [decided["approve_eur"]]

    # Decided cases leave the open queue, and can't be decided twice.
    assert all(c["case_id"] != case_id for c in client.get("/admin/queue").json())
    assert client.post(f"/admin/queue/{case_id}", json={"action": "reject"}).status_code == 409


def test_admin_partial_reject_and_warn(client, engine):
    results = {}
    for action in ("partial", "reject", "warn"):
        user_id, order_id = fresh_order(engine, "honest_rare")
        case_id = chat(client, user_id, order_id, "human please").json()["case_id"]
        results[action] = client.post(f"/admin/queue/{case_id}", json={"action": action}).json()

    assert results["partial"]["resolved_credit_eur"] == results["partial"]["partial_eur"]
    assert results["reject"]["resolved_credit_eur"] == 0
    assert results["warn"]["resolved_credit_eur"] == 0
    assert results["warn"]["user_notified"] is True  # II.2.5: notice + chance to respond
    assert results["reject"]["user_notified"] is False


def test_admin_cannot_send_an_amount_or_unknown_action(client, engine):
    user_id, order_id = fresh_order(engine, "honest_rare")
    case_id = chat(client, user_id, order_id, "human please").json()["case_id"]
    assert client.post(f"/admin/queue/{case_id}", json={"action": "refund_50"}).status_code == 422
    r = client.post(f"/admin/queue/{case_id}", json={"action": "approve", "amount_eur": 500})
    assert r.json()["resolved_credit_eur"] <= 10  # extra fields are ignored; cap holds
    assert client.post("/admin/queue/999999", json={"action": "approve"}).status_code == 409


def test_queue_filter(client):
    assert client.get("/admin/queue?status=all").status_code == 200
    assert client.get("/admin/queue?status=bogus").status_code == 422


def test_audit_and_metrics(client, engine):
    user_id, order_id = fresh_order(engine, "honest_rare", late=True)
    chat(client, user_id, order_id, "Very late delivery.")
    other_user, other_order = fresh_order(engine, "opportunist")
    chat(client, other_user, other_order, "human please")

    audit = client.get(f"/admin/audit?user_id={user_id}").json()
    assert len(audit) == 1 and audit[0]["order_id"] == order_id and audit[0]["tier"] == 1
    assert len(client.get("/admin/audit").json()) == 2

    m = client.get("/metrics").json()
    assert m["decisions"] == 2 and m["handoffs_requested"] == 1
    assert m["open_review_cases"] >= 1 and m["credits_auto_eur"] > 0


def test_photo_endpoint(client, engine):
    # A tier-1 case did not ask for a photo, so the endpoint refuses it.
    user_id, order_id = fresh_order(engine, "honest_rare", late=True)
    case_id = chat(client, user_id, order_id, "late").json()["case_id"]
    assert client.post(f"/chat/{case_id}/photo").status_code == 404


def test_demo_users_lists_every_persona(client):
    users = client.get("/demo/users").json()
    assert {u["persona"] for u in users} == {
        "honest_rare",
        "honest_unlucky",
        "opportunist",
        "serial_abuser",
        "ring",
    }
    assert all(u["orders"] for u in users)


def test_startup_refuses_an_outdated_database(tmp_path):
    from sqlalchemy import text

    engine = get_engine(":memory:")
    with engine.begin() as conn:  # an old-style table without the new columns
        conn.execute(text("CREATE TABLE audit_log (id INTEGER PRIMARY KEY)"))
        conn.execute(text("CREATE TABLE review_queue (id INTEGER PRIMARY KEY)"))
    with (
        pytest.raises(RuntimeError, match="generate_data"),
        TestClient(create_app(make_settings(), engine, MockLLM())),
    ):
        pass
    engine.dispose()


def test_metrics_include_the_offline_eval(client, tmp_path):
    from app.admin import eval_summary

    assert eval_summary(tmp_path / "missing.json") is None
    m = client.get("/metrics").json()
    if m["eval"] is not None:  # present once scripts/evaluate.py has been run
        assert {"precision", "recall", "fpr_honest_complaints", "money"} <= m["eval"].keys()


def test_follow_up_after_human_request_is_paid_once(client, engine):
    """Red team R11: 'human please', then a real complaint, then the admin approves."""
    user_id, order_id = fresh_order(engine, "honest_rare", late=True)
    first = chat(client, user_id, order_id, "human please").json()
    follow = chat(client, user_id, order_id, "The delivery was very late.").json()
    assert follow["status"] == "handed_off" and follow["explain"]["credit_paid_eur"] == 0

    queue = [c for c in client.get("/admin/queue").json() if c["order_id"] == order_id]
    assert len(queue) == 1 and queue[0]["case_id"] == follow["case_id"] != first["case_id"]
    assert (
        queue[0]["message"] == "The delivery was very late." and queue[0]["already_paid_eur"] == 0
    )

    r = client.post(f"/admin/queue/{follow['case_id']}", json={"action": "approve"}).json()
    with Session(engine) as s:
        paid = s.exec(
            select(Credit).where(Credit.user_id == user_id, Credit.issued_at == NOW)
        ).all()
    assert [c.amount_eur for c in paid] == [r["resolved_credit_eur"]]  # exactly one credit


def test_admin_cannot_pay_an_order_twice(client, engine):
    """Safety net: whatever path paid an order, approve/partial refuse a second credit."""
    from app.models import AuditLog, ReviewQueue

    user_id, order_id = fresh_order(engine, "honest_rare", late=True)
    case_id = chat(client, user_id, order_id, "Very late.").json()["case_id"]  # tier 1, paid
    with Session(engine) as s:  # pretend some future path also queued this paid case
        s.add(ReviewQueue(audit_id=case_id, user_id=user_id, created_at=NOW, reason="score"))
        s.commit()
        assert s.get(AuditLog, case_id).credit_eur > 0
    file = next(c for c in client.get("/admin/queue").json() if c["case_id"] == case_id)
    assert file["already_paid_eur"] > 0
    assert client.post(f"/admin/queue/{case_id}", json={"action": "approve"}).status_code == 409
    assert client.post(f"/admin/queue/{case_id}", json={"action": "partial"}).status_code == 409
    assert client.post(f"/admin/queue/{case_id}", json={"action": "reject"}).status_code == 200


def picker_order(client, order_id):
    """The order as the chat page's picker sees it (from /demo/users)."""
    for u in client.get("/demo/users").json():
        for o in u["orders"]:
            if o["order_id"] == order_id:
                return o
    raise LookupError(order_id)


def test_picker_marks_orders_a_colleague_has(client):
    # Take a listed customer's order with no complaint, so the picker shows it.
    u = client.get("/demo/users").json()[0]
    o = next(o for o in u["orders"] if not o["has_complaint"])
    assert o["with_colleague"] is None

    r = chat(client, u["user_id"], o["order_id"], "human please").json()
    # The chat page locks the message box for this order now...
    assert picker_order(client, o["order_id"])["with_colleague"] == "open"

    # ...and keeps it locked after the admin decides, showing the decision.
    client.post(f"/admin/queue/{r['case_id']}", json={"action": "reject"})
    assert picker_order(client, o["order_id"])["with_colleague"] == "reject"


def test_tier_1_order_is_not_locked(client, engine):
    user_id, order_id = fresh_order(engine, "honest_rare", late=True)
    assert chat(client, user_id, order_id, "late").json()["status"] == "decided"
    with Session(engine) as s:
        assert order_id not in admin.colleague_status(s)

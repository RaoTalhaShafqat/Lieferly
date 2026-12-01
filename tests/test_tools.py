from datetime import UTC, datetime

import pytest
from sqlmodel import select

from app import features as ft
from app.models import Complaint, Order
from app.tools import history, orders
from app.tools.orders import ToolError
from app.tools.policy import get_clause, load_clauses, parse_clause_file, search_policy

END = datetime(2026, 11, 1, tzinfo=UTC)


# --- order tools --------------------------------------------------------------


def test_get_order_matches_db_and_hides_eval_columns(session):
    o = session.exec(select(Order)).first()
    info = orders.get_order(session, o.id)
    assert info.order_id == o.id and info.total_eur == o.total_eur
    assert "problem" not in info.model_dump()  # eval-only ground truth stays hidden


def test_timeline_is_in_time_order(session):
    o = session.exec(select(Order)).first()
    events = orders.get_delivery_timeline(session, o.id)
    assert [e.event for e in events] == ["placed", "ready", "picked_up", "delivered"]
    assert [e.at for e in events] == sorted(e.at for e in events)


def test_get_weather(session):
    o = session.exec(select(Order)).first()
    assert orders.get_weather(session, o.id).weather == o.weather


@pytest.mark.parametrize(
    "tool", [orders.get_order, orders.get_delivery_timeline, orders.get_weather]
)
def test_order_tools_reject_unknown_order(session, tool):
    with pytest.raises(ToolError):
        tool(session, 10**9)


# --- history tools ------------------------------------------------------------


def test_complaint_history_is_newest_first_and_before_cutoff(session):
    c = session.exec(select(Complaint).order_by(Complaint.created_at.desc())).first()
    past = history.get_complaint_history(session, c.user_id, before=c.created_at)
    assert all(p.created_at < c.created_at for p in past)
    assert [p.created_at for p in past] == sorted((p.created_at for p in past), reverse=True)
    assert len(history.get_complaint_history(session, c.user_id, c.created_at, limit=1)) <= 1


def test_user_stats_counts_last_90_days(session):
    o = session.exec(select(Order)).first()
    stats = history.get_user_stats(session, o.user_id, END)
    assert stats.orders_90d >= 0 and stats.spend_90d_eur >= 0
    assert stats.complaints_90d <= stats.orders_90d or stats.orders_90d == 0
    with pytest.raises(ToolError):
        history.get_user_stats(session, 10**9, END)


def test_similarity_tool_matches_feature_function(session):
    c = session.exec(select(Complaint).order_by(Complaint.created_at.desc())).first()
    past = [p.text for p in history.get_complaint_history(session, c.user_id, c.created_at, 1000)]
    expected = ft.max_text_similarity(c.text, past)
    assert (
        history.similarity_to_past_complaints(session, c.user_id, c.text, c.created_at) == expected
    )


# --- policy tools -------------------------------------------------------------


def test_all_eight_clauses_load():
    ids = [c.id for c in load_clauses()]
    assert ids == sorted(ids)
    assert set(ids) == {
        "II.2.5",
        "II.3.8",
        "III.3.4.1",
        "III.3.4.2",
        "IV.10.1",
        "IV.10.2",
        "IV.4.5",
        "IV.9",
    }


def test_clause_texts_never_use_forbidden_words():
    for c in load_clauses():
        text = f"{c.title} {c.text}".lower()
        assert "fraud" not in text and "abuse" not in text


def test_parse_clause_file():
    c = parse_clause_file("---\nid: X.1\ntitle: Test\n---\nSome   text\nhere.\n")
    assert (c.id, c.title, c.text) == ("X.1", "Test", "Some text here.")


@pytest.mark.parametrize(
    ("query", "expected_top"),
    [
        ("late delivery, longer than the estimated delivery time", "IV.9"),
        ("credits expire after six months", "III.3.4.2"),
        ("photo of the spilled food", "IV.10.2"),
        ("account restricted, chance to respond", "II.2.5"),
    ],
)
def test_search_policy_finds_the_right_clause(query, expected_top):
    hits = search_policy(query, k=3)
    assert hits[0].clause.id == expected_top
    assert len(hits) == 3
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_get_clause():
    assert get_clause("IV.9").title == "Delivery times are estimates"
    assert get_clause("nope") is None

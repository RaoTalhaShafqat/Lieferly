from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import Session, select

from app import features as ft
from app.db import create_tables, get_engine
from app.models import (
    Complaint,
    DeliveryEvent,
    Device,
    EvidenceReport,
    Order,
    RiskFeatures,
    User,
)
from app.rules.config import load_config

RULES = load_config().evidence
FLAG = load_config().linked_account_flag
T0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)


# --- windows and ratios -------------------------------------------------------


def test_count_in_window_excludes_as_of_and_old():
    as_of = T0
    times = [T0 - timedelta(days=d) for d in (0, 1, 29, 30, 31, 89)]
    # d=0 is "now" (not before as_of); d=30 is exactly on the window start (included).
    assert ft.count_in_window(times, as_of, 30) == 3
    assert ft.count_in_window(times, as_of, 90) == 5


def test_count_in_window_ignores_future():
    assert ft.count_in_window([T0 + timedelta(days=1)], T0, 30) == 0


def test_safe_ratio():
    assert ft.safe_ratio(3, 10) == 0.3
    assert ft.safe_ratio(3, 0) == 0.0


# --- streak ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("past", "current", "streak"),
    [
        ([], "cold", 1),
        (["cold"], "cold", 2),
        (["late", "cold", "cold"], "cold", 3),
        (["cold", "cold", "late"], "cold", 1),  # run broken by the latest claim
        (["cold", "cold", "cold"], "late", 1),
    ],
)
def test_same_category_streak(past, current, streak):
    assert ft.same_category_streak(past, current) == streak


# --- text similarity --------------------------------------------------------


def test_identical_text_is_max_similar():
    msg = "Food arrived cold again. I want a refund."
    assert ft.max_text_similarity(msg, [msg]) == pytest.approx(1.0)


def test_different_text_is_low_similarity():
    sim = ft.max_text_similarity(
        "The box was crushed and the pasta was ruined.",
        ["Hi, the courier arrived very late. Thanks."],
    )
    assert sim < 0.3


def test_similarity_takes_the_max():
    msg = "Food arrived cold again. I want a refund."
    sim = ft.max_text_similarity(msg, ["Something unrelated entirely.", msg + " Thanks."])
    assert sim > 0.7


@pytest.mark.parametrize(("text", "past"), [("hello", []), ("", ["hello"]), ("!!", ["??"])])
def test_similarity_edge_cases_return_zero(text, past):
    assert ft.max_text_similarity(text, past) == 0.0


# --- contradiction -----------------------------------------------------------


def ev(**kw) -> EvidenceReport:
    base = dict(on_time=True, minutes_late=-2, prep_to_pickup_min=4, courier_detour_ratio=1.1)
    return EvidenceReport(**(base | kw))


@pytest.mark.parametrize(
    ("category", "evidence", "expected"),
    [
        ("cold", ev(), True),
        ("late", ev(), True),
        ("cold", ev(on_time=False, minutes_late=20), False),
        ("cold", ev(prep_to_pickup_min=25), False),  # food sat waiting -> plausibly cold
        ("cold", ev(courier_detour_ratio=1.8), False),
        ("missing_item", ev(), False),  # timings can't disprove a missing item
        ("damaged", ev(), False),
    ],
)
def test_claim_contradicted(category, evidence, expected):
    assert ft.claim_contradicted(category, evidence, RULES) is expected


# --- account age, cohort, flag -----------------------------------------------


def test_account_age_days():
    assert ft.account_age_days(T0 - timedelta(days=10, hours=5), T0) == 10
    assert ft.account_age_days(T0 + timedelta(days=1), T0) == 0  # never negative


@pytest.mark.parametrize(("n", "bucket"), [(0, 0), (4, 0), (5, 1), (19, 2), (20, 3), (99, 4)])
def test_order_count_bucket(n, bucket):
    assert ft.order_count_bucket(n) == bucket


def test_cohort_zscore():
    cohort = [0.0, 0.1, 0.0, 0.1, 0.0, 0.1]  # mean 0.05, std 0.05
    assert ft.cohort_zscore(0.25, cohort) == pytest.approx(4.0)
    assert ft.cohort_zscore(0.05, cohort) == pytest.approx(0.0)


def test_cohort_zscore_small_or_flat_cohort():
    assert ft.cohort_zscore(0.9, [0.0, 0.0]) == 0.0  # too few peers
    # All peers identical: std floored at 0.05 instead of dividing by zero.
    assert ft.cohort_zscore(0.1, [0.0] * 10) == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("complaints", "orders", "flagged"), [(3, 10, True), (2, 4, False), (3, 20, False)]
)
def test_is_flagged(complaints, orders, flagged):
    assert ft.is_flagged(complaints, orders, FLAG) is flagged


# --- evidence ------------------------------------------------------------------


def make_order(**kw) -> Order:
    base = dict(
        id=1,
        user_id=1,
        restaurant="X",
        total_eur=20.0,
        distance_km=2.0,
        route_km=2.2,
        weather="clear",
        placed_at=T0,
        promised_at=T0 + timedelta(minutes=30),
        delivered_at=T0 + timedelta(minutes=27),
    )
    return Order(**(base | kw))


def test_build_evidence_on_time_order():
    events = [
        DeliveryEvent(order_id=1, event="ready", at=T0 + timedelta(minutes=12)),
        DeliveryEvent(order_id=1, event="picked_up", at=T0 + timedelta(minutes=15)),
    ]
    e = ft.build_evidence(make_order(), events, photo_provided=True, rules=RULES)
    assert e.on_time is True
    assert e.minutes_late == -3.0
    assert e.prep_to_pickup_min == 3.0
    assert e.courier_detour_ratio == 1.1
    assert e.photo_provided is True


def test_build_evidence_late_within_grace_counts_as_on_time():
    order = make_order(delivered_at=T0 + timedelta(minutes=34))
    assert ft.build_evidence(order, [], False, RULES).on_time is True  # 4 min <= 5 grace
    order = make_order(delivered_at=T0 + timedelta(minutes=36))
    assert ft.build_evidence(order, [], False, RULES).on_time is False


def test_build_evidence_missing_events_and_zero_distance():
    e = ft.build_evidence(make_order(distance_km=0.0), [], False, RULES)
    assert e.prep_to_pickup_min == 0.0
    assert e.courier_detour_ratio == 1.0


# --- database-backed -----------------------------------------------------------


def test_load_evidence_matches_db(session):
    order = session.exec(select(Order)).first()
    e = ft.load_evidence(session, order.id, photo_provided=False)
    assert isinstance(e, EvidenceReport)
    with pytest.raises(ValueError):
        ft.load_evidence(session, 10**9, False)


def test_compute_features_only_uses_the_past(session):
    """Features for a user's FIRST complaint must not see their later complaints."""
    first = session.exec(select(Complaint).order_by(Complaint.created_at)).first()
    evidence = ft.load_evidence(session, first.order_id, first.photo_provided)
    f = ft.compute_features(
        session, first.user_id, first.category, first.text, evidence, first.created_at
    )
    assert isinstance(f, RiskFeatures)
    assert f.complaints_90d == 0
    assert f.same_category_streak == 1
    assert f.max_text_similarity == 0.0
    assert f.credit_to_spend_ratio == 0.0


def test_compute_features_sees_earlier_complaints(session):
    """A repeated complaint must see the user's history and the copied wording."""
    complaints = session.exec(select(Complaint).order_by(Complaint.created_at)).all()
    seen: dict[tuple[int, str], Complaint] = {}
    repeat = None
    for c in complaints:
        if (c.user_id, c.text) in seen:
            repeat = c
            break
        seen[(c.user_id, c.text)] = c
    assert repeat is not None, "dataset should contain copy-pasted complaints"

    evidence = ft.load_evidence(session, repeat.order_id, repeat.photo_provided)
    f = ft.compute_features(
        session, repeat.user_id, repeat.category, repeat.text, evidence, repeat.created_at
    )
    earlier = [
        c for c in complaints if c.user_id == repeat.user_id and c.created_at < repeat.created_at
    ]
    expected_90d = ft.count_in_window([c.created_at for c in earlier], repeat.created_at, 90)
    assert f.complaints_90d == expected_90d
    assert f.max_text_similarity == pytest.approx(1.0)


def test_compute_features_unknown_user(session, on_time_evidence):
    with pytest.raises(ValueError):
        ft.compute_features(session, 10**9, "cold", "x", on_time_evidence, T0)


def test_linked_to_flagged_account():
    """User 1 shares a tablet with user 2, who complained on 3 of 5 recent orders."""
    engine = get_engine(":memory:")
    create_tables(engine)
    as_of = T0 + timedelta(days=30)
    with Session(engine) as s:
        for uid in (1, 2, 3):
            s.add(
                User(
                    id=uid,
                    name="x",
                    email=f"u{uid}@example.com",
                    language="en",
                    signup_at=T0 - timedelta(days=400),
                    persona="honest_rare",
                    is_abuser=False,
                )
            )
        s.add(Device(user_id=1, device_id="dev-shared", payment_fingerprint="pm-1"))
        s.add(Device(user_id=2, device_id="dev-shared", payment_fingerprint="pm-2"))
        s.add(Device(user_id=3, device_id="dev-3", payment_fingerprint="pm-3"))
        for i in range(5):
            s.add(make_order(id=i + 1, user_id=2, placed_at=T0 + timedelta(days=i)))
        for i in range(3):
            s.add(
                Complaint(
                    user_id=2,
                    order_id=i + 1,
                    category="cold",
                    text="cold",
                    created_at=T0 + timedelta(days=i, hours=1),
                    is_genuine=False,
                )
            )
        s.commit()

        assert ft._linked_to_flagged(s, 1, as_of) is True  # shares a device with user 2
        assert ft._linked_to_flagged(s, 3, as_of) is False  # no shared device
        assert ft._linked_to_flagged(s, 1, T0) is False  # before user 2 complained
        assert ft._linked_to_flagged(s, 99, as_of) is False  # no devices at all
    engine.dispose()

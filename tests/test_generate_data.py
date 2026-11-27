from collections import Counter
from statistics import mean

import pytest
from sqlalchemy import inspect
from sqlmodel import Session, select

from app import features as ft
from app.db import get_engine
from app.models import Complaint, Order, Persona, User
from app.rules.engine import decide
from scripts.generate_data import END, START, generate, persona_counts, write

EXPECTED_TABLES = {
    "users",
    "orders",
    "delivery_events",
    "complaints",
    "credits",
    "devices",
    "audit_log",
    "review_queue",
}


@pytest.fixture(scope="module")
def full_dataset():
    return generate(seed=42, n_users=500)


def fingerprint(ds) -> tuple:
    """Everything that matters about a dataset, as comparable plain values."""
    return tuple(
        tuple(row.model_dump_json() for row in rows)
        for rows in (ds.users, ds.orders, ds.events, ds.complaints, ds.credits, ds.devices)
    )


def test_same_seed_same_data():
    assert fingerprint(generate(seed=3, n_users=40)) == fingerprint(generate(seed=3, n_users=40))


def test_different_seed_different_data():
    assert fingerprint(generate(seed=3, n_users=40)) != fingerprint(generate(seed=4, n_users=40))


def test_all_tables_created(small_engine):
    assert set(inspect(small_engine).get_table_names()) >= EXPECTED_TABLES


def test_persona_mix_matches_spec(full_dataset):
    counts = Counter(u.persona for u in full_dataset.users)
    assert counts == {
        Persona.HONEST_RARE: 350,
        Persona.HONEST_UNLUCKY: 75,
        Persona.OPPORTUNIST: 40,
        Persona.SERIAL_ABUSER: 25,
        Persona.RING: 10,
    }
    assert sum(u.is_abuser for u in full_dataset.users) == 75


def test_population_size(full_dataset):
    assert 7000 <= len(full_dataset.orders) <= 9500  # SPEC: ~8,000 orders
    assert all(START <= o.placed_at < END for o in full_dataset.orders)


def test_persona_counts_small_population():
    counts = persona_counts(20)
    assert sum(counts.values()) == 20
    assert counts[Persona.RING] >= 2
    with pytest.raises(ValueError):
        persona_counts(4)


def test_timelines_are_consistent(full_dataset):
    events: dict[int, dict[str, object]] = {}
    for e in full_dataset.events:
        events.setdefault(e.order_id, {})[e.event] = e.at
    for o in full_dataset.orders[:500]:
        ev = events[o.id]
        assert ev["placed"] < ev["ready"] <= ev["picked_up"] < ev["delivered"]
        assert ev["delivered"] == o.delivered_at
        assert o.route_km >= o.distance_km


def test_complaints_come_after_delivery(full_dataset):
    orders = {o.id: o for o in full_dataset.orders}
    assert all(c.created_at > orders[c.order_id].delivered_at for c in full_dataset.complaints)
    assert len(full_dataset.credits) == len(full_dataset.complaints)  # baseline: always credit


def test_honest_users_complain_mostly_about_real_problems(full_dataset):
    users = {u.id: u for u in full_dataset.users}
    honest = [c for c in full_dataset.complaints if not users[c.user_id].is_abuser]
    abusive = [c for c in full_dataset.complaints if users[c.user_id].is_abuser]
    assert mean(c.is_genuine for c in honest) > 0.8
    assert mean(c.is_genuine for c in abusive) < 0.5


def test_ring_members_share_a_device(full_dataset):
    ring_ids = {u.id for u in full_dataset.users if u.persona == Persona.RING}
    owners_per_device = Counter(d.device_id for d in full_dataset.devices if d.user_id in ring_ids)
    assert max(owners_per_device.values()) >= 2


def test_emails_are_fictional(full_dataset):
    assert all(u.email.endswith("@example.com") for u in full_dataset.users)


def test_end_to_end_abusers_score_higher(small_engine):
    """Sanity check of the whole Milestone 1 path: data -> features -> engine."""
    with Session(small_engine) as s:
        users = {u.id: u for u in s.exec(select(User)).all()}
        scores: dict[bool, list[float]] = {True: [], False: []}
        for c in s.exec(select(Complaint)).all():
            evidence = ft.load_evidence(s, c.order_id, c.photo_provided)
            f = ft.compute_features(s, c.user_id, c.category, c.text, evidence, c.created_at)
            order = s.get(Order, c.order_id)
            d = decide(f, evidence, c.category, order.total_eur, c.created_at)
            scores[users[c.user_id].is_abuser].append(d.score)
    assert mean(scores[True]) > mean(scores[False]) + 15


def test_write_keeps_dataset_readable():
    """Regression: after write() the in-memory rows must still be usable (no expired objects)."""
    ds = generate(seed=5, n_users=20)
    engine = get_engine(":memory:")
    write(ds, engine)
    assert sum(u.is_abuser for u in ds.users) >= 1
    with Session(engine) as s:
        assert len(s.exec(select(User)).all()) == 20
    engine.dispose()

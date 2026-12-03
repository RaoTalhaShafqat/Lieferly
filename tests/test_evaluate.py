"""Tests for the evaluation maths and the replay (scripts/evaluate.py)."""

import xml.etree.ElementTree as ET

from sqlmodel import Session

from app.models import Category, EvidenceReport, RiskFeatures
from scripts.evaluate import (
    Case,
    Scored,
    confusion,
    rate,
    replay,
    score,
    summarize,
    svg_money,
    svg_tiers,
)

EVIDENCE = EvidenceReport(
    on_time=True, minutes_late=0, prep_to_pickup_min=3, courier_detour_ratio=1.0
)
FEATURES = RiskFeatures(
    complaints_30d=0, complaints_90d=0, complaint_rate=0, credit_to_spend_ratio=0,
    same_category_streak=1, max_text_similarity=0, claim_contradicted=False,
    account_age_days=400, shared_device_or_payment_with_flagged=False, cohort_zscore=0,
)  # fmt: skip


def make(user: int, abuser: bool, flagged: bool, paid: float, persona: str, status="decided"):
    case = Case(
        complaint_id=user * 10, user_id=user, created_at="", text="", order_total=20,
        true_category="cold", intake_category=Category.COLD, handoff=False, evidence=EVIDENCE,
        features=FEATURES, persona=persona, is_abuser=abuser, is_genuine=not abuser,
    )  # fmt: skip
    tier = 4 if flagged else (1 if paid else 2)
    return Scored(case=case, score=80 if flagged else 10, tier=tier, status=status,
                  flagged=flagged, paid=paid, baseline=6.0)  # fmt: skip


def test_confusion_and_rate():
    assert confusion([True, True, False, False], [True, False, True, False]) == {
        "tp": 1, "fn": 1, "fp": 1, "tn": 1,
    }  # fmt: skip
    assert rate(1, 3) == 0.3333 and rate(5, 0) == 0.0


def test_summarize_hand_made_example():
    scored = [
        make(1, abuser=True, flagged=True, paid=0, persona="serial_abuser"),
        make(1, abuser=True, flagged=False, paid=6, persona="serial_abuser"),
        make(2, abuser=False, flagged=False, paid=6, persona="honest_rare"),
        make(3, abuser=False, flagged=False, paid=0, persona="honest_rare", status="needs_details"),
    ]
    s = summarize(scored)
    assert s["confusion"] == {"tp": 1, "fp": 0, "fn": 1, "tn": 2}
    assert s["precision"] == 1.0 and s["recall"] == 0.5 and s["fpr_honest_complaints"] == 0.0
    assert s["honest_auto_approved"] == 0.5 and s["honest_needs_details"] == 0.5
    assert s["users"]["abusers_ever_flagged"] == 1.0 and s["users"]["honest_ever_flagged"] == 0.0
    m = s["money"]
    assert m["baseline_eur"] == 24 and m["paid_eur"] == 12 and m["saved_eur"] == 12
    assert m["saved_on_abusers_eur"] == 6 and m["withheld_from_honest_eur"] == 6
    assert m["abuser_complaints_paid_automatically"] == 0.5


def test_replay_and_score_on_a_small_dataset(session: Session):
    cases = replay(session)
    assert cases and all(c.features.complaints_90d >= 0 for c in cases)
    # Time order, and features never see the complaint itself (no look-ahead).
    assert [c.created_at for c in cases] == sorted(c.created_at for c in cases)
    first_of_user = {}
    for c in cases:
        first_of_user.setdefault(c.user_id, c)
    assert all(c.features.complaints_90d == 0 for c in first_of_user.values())

    scored = score(cases)
    assert len(scored) == len(cases)
    assert all(s.paid <= s.baseline + 1e-9 for s in scored)  # never more than the baseline
    assert all(s.paid == 0 for s in scored if s.status != "decided" or s.tier in (2, 4))


def test_charts_are_valid_svg(session: Session):
    summary = summarize(score(replay(session)))
    for svg in (svg_tiers(summary), svg_money(summary)):
        assert ET.fromstring(svg).tag.endswith("svg")

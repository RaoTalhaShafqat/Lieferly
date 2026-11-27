"""Risk features (SPEC §3.2), computed in Python, never by an LLM.

Structure:
- Small pure functions (plain values in, plain values out), easy to unit test.
- `build_evidence` turns an order + its delivery timeline into an EvidenceReport.
- `compute_features` is the only function that touches the database: it
  queries history and feeds the pure functions.

No look-ahead: every query only sees rows strictly before `as_of`, which is
the moment of the complaint. Without this, the evaluation would score old
complaints using history that did not exist yet.
"""

from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from statistics import mean, pstdev

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import func, or_
from sqlmodel import Session, select

from app.models import (
    Category,
    Complaint,
    Credit,
    DeliveryEvent,
    Device,
    EvidenceReport,
    Order,
    RiskFeatures,
    User,
)
from app.rules.config import EvidenceRules, LinkedAccountFlag, load_config

# Order-count buckets for the cohort comparison: users with 0-4 orders are
# compared with each other, 5-9 with each other, and so on.
COHORT_BUCKET_EDGES = (5, 10, 20, 40)
MIN_COHORT_SIZE = 5
MIN_COHORT_STD = 0.05  # avoids dividing by ~0 when every peer has the same rate


# --------------------------------------------------------------------------
# Pure functions
# --------------------------------------------------------------------------


def count_in_window(timestamps: Iterable[datetime], as_of: datetime, days: int) -> int:
    """How many timestamps fall in [as_of - days, as_of)."""
    start = as_of - timedelta(days=days)
    return sum(1 for t in timestamps if start <= t < as_of)


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def same_category_streak(past_categories: Sequence[str], category: str) -> int:
    """Length of the run of `category` ending with the current claim.

    past_categories is ordered oldest -> newest. Returns 1 for a first claim.
    Example: past ["late", "cold", "cold"], current "cold" -> 3.
    """
    streak = 1
    for past in reversed(past_categories):
        if past != category:
            break
        streak += 1
    return streak


def max_text_similarity(text: str, past_texts: Sequence[str]) -> float:
    """Highest TF-IDF cosine similarity between `text` and any past complaint.

    Copy-pasted complaints score ~1.0; genuinely different wording scores low.
    """
    past = [t for t in past_texts if t.strip()]
    if not past or not text.strip():
        return 0.0
    # Word 1-2 grams; lowercase so "Cold" == "cold". Fitted per user, which is
    # fine because we only compare this user's texts with each other.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    try:
        matrix = vectorizer.fit_transform([text, *past])
    except ValueError:  # only stop-words/punctuation -> empty vocabulary
        return 0.0
    sims = cosine_similarity(matrix[0:1], matrix[1:])[0]
    return round(float(min(1.0, sims.max())), 4)


def claim_contradicted(category: str, evidence: EvidenceReport, rules: EvidenceRules) -> bool:
    """A cold/late claim that the delivery data does not support.

    Contradicted = on time AND normal prep-to-pickup wait AND no courier detour.
    Other categories (missing, wrong, damaged) can't be checked from timings.
    """
    if category not in (Category.COLD, Category.LATE):
        return False
    return (
        evidence.on_time
        and evidence.prep_to_pickup_min <= rules.normal_pickup_wait_min
        and evidence.courier_detour_ratio <= rules.max_normal_detour_ratio
    )


def account_age_days(signup_at: datetime, as_of: datetime) -> int:
    return max(0, (as_of - signup_at).days)


def order_count_bucket(n_orders: int) -> int:
    """Index of the cohort bucket for an order count (0 = fewest orders)."""
    return sum(1 for edge in COHORT_BUCKET_EDGES if n_orders >= edge)


def cohort_zscore(rate: float, cohort_rates: Sequence[float]) -> float:
    """How many standard deviations `rate` sits above its cohort's mean.

    Returns 0.0 when the cohort is too small to say anything.
    """
    if len(cohort_rates) < MIN_COHORT_SIZE:
        return 0.0
    std = max(pstdev(cohort_rates), MIN_COHORT_STD)
    return round((rate - mean(cohort_rates)) / std, 3)


def is_flagged(n_complaints: int, n_orders: int, rule: LinkedAccountFlag) -> bool:
    """Behavioural flag for a *linked* account. Uses history, never ground truth."""
    return (
        n_complaints >= rule.min_complaints_90d
        and safe_ratio(n_complaints, n_orders) >= rule.min_complaint_rate
    )


def build_evidence(
    order: Order,
    events: Sequence[DeliveryEvent],
    photo_provided: bool,
    rules: EvidenceRules,
) -> EvidenceReport:
    """Turn an order and its timeline into the facts the Evidence agent reports."""
    at = {e.event: e.at for e in events}
    minutes_late = (order.delivered_at - order.promised_at).total_seconds() / 60
    if "ready" in at and "picked_up" in at:
        wait = (at["picked_up"] - at["ready"]).total_seconds() / 60
    else:
        wait = 0.0  # missing events: don't invent a long wait
    return EvidenceReport(
        on_time=minutes_late <= rules.on_time_grace_min,
        minutes_late=round(minutes_late, 1),
        prep_to_pickup_min=round(max(0.0, wait), 1),
        courier_detour_ratio=round(safe_ratio(order.route_km, order.distance_km) or 1.0, 3),
        photo_provided=photo_provided,
    )


# --------------------------------------------------------------------------
# Database-backed wrappers
# --------------------------------------------------------------------------


def load_evidence(session: Session, order_id: int, photo_provided: bool) -> EvidenceReport:
    order = session.get(Order, order_id)
    if order is None:
        raise ValueError(f"order {order_id} not found")
    events = session.exec(select(DeliveryEvent).where(DeliveryEvent.order_id == order_id)).all()
    return build_evidence(order, events, photo_provided, load_config().evidence)


def _cohort_rates(session: Session, user_id: int, as_of: datetime) -> list[float]:
    """90-day complaint rates of all *other* users in the same order-count bucket."""
    start = as_of - timedelta(days=90)
    order_counts = dict(
        session.exec(
            select(Order.user_id, func.count())
            .where(Order.placed_at >= start, Order.placed_at < as_of)
            .group_by(Order.user_id)
        ).all()
    )
    complaint_counts = dict(
        session.exec(
            select(Complaint.user_id, func.count())
            .where(Complaint.created_at >= start, Complaint.created_at < as_of)
            .group_by(Complaint.user_id)
        ).all()
    )
    my_bucket = order_count_bucket(order_counts.get(user_id, 0))
    return [
        safe_ratio(complaint_counts.get(uid, 0), n)
        for uid, n in order_counts.items()
        if uid != user_id and order_count_bucket(n) == my_bucket
    ]


def _linked_to_flagged(session: Session, user_id: int, as_of: datetime) -> bool:
    """Does any other account share a device or payment method with a flagged one?"""
    mine = session.exec(select(Device).where(Device.user_id == user_id)).all()
    if not mine:
        return False
    device_ids = {d.device_id for d in mine}
    payments = {d.payment_fingerprint for d in mine}
    linked_ids = set(
        session.exec(
            select(Device.user_id).where(
                Device.user_id != user_id,
                or_(Device.device_id.in_(device_ids), Device.payment_fingerprint.in_(payments)),
            )
        ).all()
    )
    rule = load_config().linked_account_flag
    start = as_of - timedelta(days=90)
    for other in sorted(linked_ids):
        n_orders = session.exec(
            select(func.count())
            .select_from(Order)
            .where(Order.user_id == other, Order.placed_at >= start, Order.placed_at < as_of)
        ).one()
        n_complaints = session.exec(
            select(func.count())
            .select_from(Complaint)
            .where(
                Complaint.user_id == other,
                Complaint.created_at >= start,
                Complaint.created_at < as_of,
            )
        ).one()
        if is_flagged(n_complaints, n_orders, rule):
            return True
    return False


def compute_features(
    session: Session,
    user_id: int,
    category: str,
    text: str,
    evidence: EvidenceReport,
    as_of: datetime,
) -> RiskFeatures:
    """All §3.2 features for one new complaint, using only history before `as_of`."""
    user = session.get(User, user_id)
    if user is None:
        raise ValueError(f"user {user_id} not found")
    start_90 = as_of - timedelta(days=90)

    past = session.exec(
        select(Complaint)
        .where(Complaint.user_id == user_id, Complaint.created_at < as_of)
        .order_by(Complaint.created_at, Complaint.id)
    ).all()
    orders_90 = session.exec(
        select(Order).where(
            Order.user_id == user_id, Order.placed_at >= start_90, Order.placed_at < as_of
        )
    ).all()
    credits_90 = session.exec(
        select(Credit).where(
            Credit.user_id == user_id, Credit.issued_at >= start_90, Credit.issued_at < as_of
        )
    ).all()

    complaint_times = [c.created_at for c in past]
    complaints_90d = count_in_window(complaint_times, as_of, 90)
    rate = safe_ratio(complaints_90d, len(orders_90))

    return RiskFeatures(
        complaints_30d=count_in_window(complaint_times, as_of, 30),
        complaints_90d=complaints_90d,
        complaint_rate=round(rate, 4),
        credit_to_spend_ratio=round(
            safe_ratio(sum(c.amount_eur for c in credits_90), sum(o.total_eur for o in orders_90)),
            4,
        ),
        same_category_streak=same_category_streak([c.category for c in past], category),
        max_text_similarity=max_text_similarity(text, [c.text for c in past]),
        claim_contradicted=claim_contradicted(category, evidence, load_config().evidence),
        account_age_days=account_age_days(user.signup_at, as_of),
        shared_device_or_payment_with_flagged=_linked_to_flagged(session, user_id, as_of),
        cohort_zscore=cohort_zscore(rate, _cohort_rates(session, user_id, as_of)),
    )

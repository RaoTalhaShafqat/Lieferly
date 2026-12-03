"""Deterministic rules engine: features -> score -> tier -> credit (SPEC §3.3, §5).

This is the ONLY module that decides money. It must stay pure Python:
no LLM imports, no network, no randomness, no database access.
(tests/test_engine.py fails if an LLM/agent module is imported here.)
"""

from datetime import datetime, timedelta

from app.models import Category, Decision, EvidenceReport, RiskFeatures
from app.rules.config import RiskConfig, load_config

ACTIONS = {1: "auto_approve", 2: "verify", 3: "partial", 4: "human_review"}


def ramp(value: float, start: float, full: float) -> float:
    """Map value to 0..1 linearly between `start` (0) and `full` (1).

    Works in both directions: if start > full, smaller values score higher.
    """
    fraction = (value - start) / (full - start)
    return min(1.0, max(0.0, fraction))


def feature_points(features: RiskFeatures, config: RiskConfig) -> dict[str, float]:
    """Points each feature contributes, rounded so results are stable to compare."""
    values = features.model_dump()
    points: dict[str, float] = {}
    for name, w in config.features.items():
        value = float(values[name])  # bools become 0.0 / 1.0
        points[name] = round(w.weight * ramp(value, w.start, w.full), 2)
    return points


def tier_for_score(score: float, config: RiskConfig) -> int:
    t = config.tiers
    if score >= t.human_review:
        return 4
    if score >= t.partial:
        return 3
    if score >= t.verify:
        return 2
    return 1


def credit_for_tier(tier: int, order_total_eur: float, config: RiskConfig) -> float:
    """Tier 1: 30% (cap). Tier 3: 10% (cap). Tier 2 waits for a photo, tier 4 for a human."""
    pct = {1: config.credit.auto_approve_pct, 3: config.credit.partial_pct}.get(tier, 0.0)
    return round(min(order_total_eur * pct, config.credit.cap_eur), 2)


def _needs_photo(
    tier: int, score: float, category: str, features: RiskFeatures, config: RiskConfig
) -> bool:
    """Would tier 1 pay for a claim we can't verify, from someone who complained before?

    Delivery timings can contradict a cold/late claim, but not "an item was
    missing". Without this rule a repeat complainer could switch to those
    categories and be paid on history alone (red team R2/R3). A first such
    claim, or one from a customer with no risk signals, is still paid instantly.
    The photo flag is not trusted, because no image is checked (SPEC §2).
    """
    rule = config.unverifiable_claims
    return (
        tier == 1
        and category in rule.categories
        and features.complaints_90d >= rule.photo_if_complaints_90d
        and score >= rule.photo_if_score_at_least
    )


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:  # 11th, 12th, 13th are irregular
        return f"{n}th"
    suffixes = {1: "st", 2: "nd", 3: "rd"}
    return f"{n}{suffixes.get(n % 10, 'th')}"


def _describe_lateness(minutes_late: float) -> str:
    m = round(minutes_late)
    if m < 0:
        return f"order delivered {-m} min early"
    if m == 0:
        return "order delivered on time"
    return f"order delivered {m} min after the estimate"


def _reason(name: str, f: RiskFeatures, e: EvidenceReport, category: str) -> str:
    """Human-readable reason for the admin view. Never uses the words fraud/abuse."""
    match name:
        case "claim_contradicted":
            return (
                f"'{category}' claim, but {_describe_lateness(e.minutes_late)}, "
                f"food waited {round(e.prep_to_pickup_min)} min for pickup, no detour"
            )
        case "same_category_streak":
            return f"{_ordinal(f.same_category_streak)} '{category}' claim in a row"
        case "max_text_similarity":
            return f"message is {f.max_text_similarity:.0%} similar to an earlier complaint"
        case "shared_device_or_payment_with_flagged":
            return "shares a device or payment method with a flagged account"
        case "complaints_30d":
            return f"{f.complaints_30d} earlier complaints in the last 30 days"
        case "complaint_rate":
            return f"complained on {f.complaint_rate:.0%} of orders in the last 90 days"
        case "credit_to_spend_ratio":
            return f"credits equal {f.credit_to_spend_ratio:.0%} of spend in the last 90 days"
        case "cohort_zscore":
            return f"complaint rate is {f.cohort_zscore:.1f} std above similar customers"
        case "account_age_days":
            return f"account is only {f.account_age_days} days old"
    raise ValueError(f"no reason template for feature {name!r}")


def decide(
    features: RiskFeatures,
    evidence: EvidenceReport,
    category: Category | str,
    order_total_eur: float,
    now: datetime,
    config: RiskConfig | None = None,
) -> Decision:
    """Score a complaint and decide tier + credit. Same inputs -> same output."""
    config = config or load_config()
    category = str(category)

    points = feature_points(features, config)
    score = round(min(100.0, max(0.0, sum(points.values()))), 1)
    tier = tier_for_score(score, config)
    photo_needed = _needs_photo(tier, score, category, features, config)
    if photo_needed:
        tier = 2  # an unverifiable claim from a repeat complainer: photo first, then credit
    credit = credit_for_tier(tier, order_total_eur, config)

    # Biggest contributors first, so the admin reads the strongest signal first.
    ranked = sorted(points.items(), key=lambda kv: (-kv[1], kv[0]))
    reasons = [
        _reason(name, features, evidence, category)
        for name, pts in ranked
        if pts >= config.min_reason_points
    ]
    if photo_needed:
        n = features.complaints_90d
        reasons.insert(
            0,
            f"'{category}' can't be checked against delivery data and the customer made "
            f"{n} earlier complaint{'s' if n != 1 else ''} in 90 days with risk signals: "
            "photo needed",
        )
    if not reasons:
        reasons = ["no risk signals found"]

    expires = (now + timedelta(days=config.credit.expiry_days)).date() if credit > 0 else None

    return Decision(
        score=score,
        tier=tier,
        action=ACTIONS[tier],
        credit_eur=credit,
        credit_expires_on=expires,
        reasons=reasons,
        contributions=points,
    )

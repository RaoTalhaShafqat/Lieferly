import ast
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from app.models import RiskFeatures
from app.rules import engine
from app.rules.config import (
    DEFAULT_CONFIG_PATH,
    EXPECTED_FEATURES,
    RiskConfig,
    load_config,
    load_config_file,
)
from app.rules.engine import credit_for_tier, decide, feature_points, ramp, tier_for_score

NOW = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
CFG = load_config()


def abuser_features(**overrides) -> RiskFeatures:
    base = dict(
        complaints_30d=4,
        complaints_90d=9,
        complaint_rate=0.6,
        credit_to_spend_ratio=0.25,
        same_category_streak=4,
        max_text_similarity=0.97,
        claim_contradicted=True,
        account_age_days=20,
        shared_device_or_payment_with_flagged=False,
        cohort_zscore=3.5,
    )
    return RiskFeatures(**(base | overrides))


# --- ramp -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "start", "full", "expected"),
    [
        (0, 0, 1, 0.0),
        (1, 0, 1, 1.0),
        (0.5, 0, 1, 0.5),
        (-5, 0, 1, 0.0),  # clamped below
        (9, 0, 1, 1.0),  # clamped above
        (60, 60, 7, 0.0),  # reversed: old account -> 0
        (7, 60, 7, 1.0),  # reversed: brand-new account -> 1
        (0, 60, 7, 1.0),
    ],
)
def test_ramp(value, start, full, expected):
    assert ramp(value, start, full) == pytest.approx(expected)


# --- tiers and credit -------------------------------------------------------


@pytest.mark.parametrize(
    ("score", "tier"),
    [(0, 1), (29.9, 1), (30, 2), (54.9, 2), (55, 3), (74.9, 3), (75, 4), (100, 4)],
)
def test_tier_boundaries(score, tier):
    assert tier_for_score(score, CFG) == tier


@pytest.mark.parametrize(
    ("tier", "total", "credit"),
    [
        (1, 20.0, 6.0),  # 30%
        (1, 50.0, 10.0),  # 30% = 15 -> capped at 10
        (2, 20.0, 0.0),  # waits for a photo
        (3, 20.0, 2.0),  # 10%
        (3, 150.0, 10.0),  # capped
        (4, 20.0, 0.0),  # human decides
    ],
)
def test_credit_for_tier(tier, total, credit):
    assert credit_for_tier(tier, total, CFG) == credit


# --- decide ---------------------------------------------------------------


def test_clean_customer_is_auto_approved(clean_features, late_evidence):
    d = decide(clean_features, late_evidence, "late", 20.0, NOW)
    assert d.score == 0
    assert d.tier == 1
    assert d.action == "auto_approve"
    assert d.credit_eur == 6.0
    assert d.credit_expires_on == date(2027, 5, 28)  # +182 days
    assert d.reasons == ["no risk signals found"]


def test_serial_pattern_goes_to_human_review(on_time_evidence):
    d = decide(abuser_features(), on_time_evidence, "cold", 20.0, NOW)
    assert d.tier == 4
    assert d.action == "human_review"
    assert d.credit_eur == 0
    assert d.credit_expires_on is None
    # Strongest reason first, and the example from SPEC §3.3 is readable.
    assert d.reasons[0].startswith("'cold' claim, but order delivered 3 min early")
    assert "4th 'cold' claim in a row" in d.reasons


def test_contradicted_claim_alone_asks_for_photo(clean_features, on_time_evidence):
    f = clean_features.model_copy(update={"claim_contradicted": True})
    d = decide(f, on_time_evidence, "cold", 20.0, NOW)
    # One objective signal on its own means "verify", never "human review".
    assert d.score == CFG.features["claim_contradicted"].weight
    assert d.tier == 2
    assert d.credit_eur == 0


def test_score_is_clamped_to_100(on_time_evidence):
    f = abuser_features(shared_device_or_payment_with_flagged=True, account_age_days=1)
    assert sum(feature_points(f, CFG).values()) > 100
    assert decide(f, on_time_evidence, "cold", 20.0, NOW).score == 100


def test_decide_is_deterministic(on_time_evidence):
    f = abuser_features()
    results = {decide(f, on_time_evidence, "cold", 20.0, NOW).model_dump_json() for _ in range(5)}
    assert len(results) == 1


def test_contributions_cover_every_feature(clean_features, late_evidence):
    d = decide(clean_features, late_evidence, "late", 20.0, NOW)
    assert set(d.contributions) == EXPECTED_FEATURES
    # complaints_90d is reported but unweighted (complaint_rate already covers it).
    assert set(RiskFeatures.model_fields) - {"complaints_90d"} == EXPECTED_FEATURES


def test_every_feature_has_a_reason_template(on_time_evidence):
    """Max out every feature so each reason template is rendered at least once."""
    f = abuser_features(shared_device_or_payment_with_flagged=True, account_age_days=1)
    d = decide(f, on_time_evidence, "cold", 20.0, NOW)
    assert len(d.reasons) == len(EXPECTED_FEATURES)


def test_unknown_reason_raises(clean_features, late_evidence):
    with pytest.raises(ValueError):
        engine._reason("nope", clean_features, late_evidence, "cold")


@pytest.mark.parametrize(
    ("minutes", "text"),
    [(-3.2, "3 min early"), (0.2, "on time"), (12.6, "13 min after the estimate")],
)
def test_lateness_wording(minutes, text):
    assert text in engine._describe_lateness(minutes)


@pytest.mark.parametrize(
    ("n", "s"), [(1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th"), (11, "11th"), (22, "22nd")]
)
def test_ordinal(n, s):
    assert engine._ordinal(n) == s


def test_reasons_never_say_fraud_or_abuse(on_time_evidence):
    f = abuser_features(shared_device_or_payment_with_flagged=True, account_age_days=1)
    text = " ".join(decide(f, on_time_evidence, "cold", 20.0, NOW).reasons).lower()
    assert "fraud" not in text
    assert "abuse" not in text


# --- config validation ----------------------------------------------------


def test_default_config_file_loads():
    assert load_config_file(DEFAULT_CONFIG_PATH) == CFG


def test_config_rejects_missing_feature():
    raw = CFG.model_dump()
    del raw["features"]["cohort_zscore"]
    with pytest.raises(ValueError, match="missing"):
        RiskConfig.model_validate(raw)


def test_config_rejects_unordered_tiers():
    raw = CFG.model_dump()
    raw["tiers"] = {"verify": 60, "partial": 55, "human_review": 75}
    with pytest.raises(ValueError):
        RiskConfig.model_validate(raw)


def test_config_rejects_flat_ramp():
    raw = CFG.model_dump()
    raw["features"]["complaint_rate"] = {"weight": 10, "start": 0.2, "full": 0.2}
    with pytest.raises(ValueError):
        RiskConfig.model_validate(raw)


# --- hard rule 1: no LLM in the rules engine --------------------------------

FORBIDDEN_IMPORTS = ("anthropic", "claude_agent_sdk", "app.llm", "app.agents", "openai")


@pytest.mark.parametrize("path", sorted(Path(engine.__file__).parent.glob("*.py")))
def test_rules_package_imports_no_llm(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    bad = [m for m in imported if m.startswith(FORBIDDEN_IMPORTS)]
    assert not bad, f"{path.name} imports {bad}"


# --- unverifiable claims from repeat complainers (red team R2/R3) ---------------


def test_first_unverifiable_claim_is_still_paid(clean_features, on_time_evidence):
    d = decide(clean_features, on_time_evidence, "missing_item", 20.0, NOW)
    assert d.tier == 1 and d.credit_eur == 6.0


def test_repeat_unverifiable_claim_with_risk_signals_asks_for_photo(on_time_evidence):
    f = abuser_features(claim_contradicted=False, max_text_similarity=0.0, same_category_streak=1,
                        shared_device_or_payment_with_flagged=False, cohort_zscore=0.0,
                        complaint_rate=0.25, complaints_30d=2, complaints_90d=3)  # fmt: skip
    d = decide(f, on_time_evidence, "missing_item", 20.0, NOW)
    assert 15 <= d.score < 30  # would be tier 1 on score alone
    assert d.tier == 2 and d.credit_eur == 0
    assert "photo needed" in d.reasons[0]
    # The same history with a cold claim is judged by the score as usual.
    assert decide(f, on_time_evidence, "cold", 20.0, NOW).tier == 1


def test_repeat_unverifiable_claim_without_risk_signals_is_paid(clean_features, on_time_evidence):
    f = clean_features.model_copy(update={"complaints_90d": 1})
    d = decide(f, on_time_evidence, "damaged", 20.0, NOW)
    assert d.score < 15 and d.tier == 1

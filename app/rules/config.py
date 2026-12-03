"""Load and validate config/risk_weights.yaml into typed pydantic models.

Validating up front means a typo in the YAML fails loudly at startup instead of
silently giving everyone zero points.
"""

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, model_validator

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "risk_weights.yaml"

# Every RiskFeatures field the engine expects a weight for.
EXPECTED_FEATURES = {
    "claim_contradicted",
    "same_category_streak",
    "max_text_similarity",
    "shared_device_or_payment_with_flagged",
    "complaints_30d",
    "complaint_rate",
    "credit_to_spend_ratio",
    "cohort_zscore",
    "account_age_days",
}


class FeatureWeight(BaseModel):
    weight: float
    start: float
    full: float

    @model_validator(mode="after")
    def _start_differs_from_full(self) -> "FeatureWeight":
        if self.start == self.full:
            raise ValueError("start and full must differ")
        return self


class TierThresholds(BaseModel):
    verify: float
    partial: float
    human_review: float

    @model_validator(mode="after")
    def _increasing(self) -> "TierThresholds":
        if not (0 < self.verify < self.partial < self.human_review <= 100):
            raise ValueError("tier thresholds must satisfy 0 < verify < partial < human_review")
        return self


class CreditRules(BaseModel):
    auto_approve_pct: float
    partial_pct: float
    cap_eur: float
    expiry_days: int


class EvidenceRules(BaseModel):
    on_time_grace_min: float
    normal_pickup_wait_min: float
    max_normal_detour_ratio: float


class LinkedAccountFlag(BaseModel):
    min_complaints_90d: int
    min_complaint_rate: float


class UnverifiableClaims(BaseModel):
    """Claims delivery data can't check (missing, wrong, damaged): when to ask for a photo."""

    categories: list[str] = ["missing_item", "wrong_item", "damaged"]
    # An unverifiable claim from someone with at least this many earlier complaints
    # in 90 days gets a photo request (tier 2) instead of an automatic credit.
    photo_if_complaints_90d: int = 1
    # ...and whose score shows at least some risk. Without this second condition the
    # rule withheld instant credits from too many honest-unlucky customers (eval).
    photo_if_score_at_least: float = 15.0


class RiskConfig(BaseModel):
    features: dict[str, FeatureWeight]
    min_reason_points: float = 1.0
    tiers: TierThresholds
    credit: CreditRules
    evidence: EvidenceRules
    linked_account_flag: LinkedAccountFlag
    unverifiable_claims: UnverifiableClaims = UnverifiableClaims()

    @model_validator(mode="after")
    def _all_features_present(self) -> "RiskConfig":
        missing = EXPECTED_FEATURES - self.features.keys()
        unknown = self.features.keys() - EXPECTED_FEATURES
        if missing or unknown:
            raise ValueError(f"feature weights mismatch: missing={missing}, unknown={unknown}")
        return self


def load_config_file(path: Path | str) -> RiskConfig:
    with open(path, encoding="utf-8") as f:
        return RiskConfig.model_validate(yaml.safe_load(f))


@lru_cache(maxsize=1)
def load_config() -> RiskConfig:
    """The default config, read once per process."""
    return load_config_file(DEFAULT_CONFIG_PATH)

"""Database tables (SQLModel) and agent/engine schemas (pydantic v2).

Two kinds of models live here:
- `table=True` classes are SQLite tables (see SPEC §4).
- plain pydantic classes are the structured inputs/outputs passed between
  features, the rules engine and (from Milestone 2) the agents.

Columns marked "EVAL ONLY" are ground truth from the data generator. Nothing in
the decision path (features, rules engine, agents) may read them.
"""

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel
from pydantic import Field as PydField
from sqlmodel import Field, SQLModel


class Category(StrEnum):
    COLD = "cold"
    LATE = "late"
    MISSING_ITEM = "missing_item"
    WRONG_ITEM = "wrong_item"
    DAMAGED = "damaged"
    OTHER = "other"


class Persona(StrEnum):
    HONEST_RARE = "honest_rare"
    HONEST_UNLUCKY = "honest_unlucky"
    OPPORTUNIST = "opportunist"
    SERIAL_ABUSER = "serial_abuser"
    RING = "ring"


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


class User(SQLModel, table=True):
    __tablename__ = "users"

    id: int | None = Field(default=None, primary_key=True)
    name: str
    email: str
    language: str  # "de" or "en"; the Response agent replies in this language
    signup_at: datetime
    persona: str  # EVAL ONLY
    is_abuser: bool  # EVAL ONLY


class Order(SQLModel, table=True):
    __tablename__ = "orders"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    restaurant: str
    total_eur: float
    distance_km: float  # straight-line restaurant -> customer
    route_km: float  # what the courier actually drove (detour = route / distance)
    weather: str  # "clear" | "rain" | "snow"
    placed_at: datetime = Field(index=True)
    promised_at: datetime  # ETA shown to the customer (an estimate, IV.9)
    delivered_at: datetime
    problem: str | None = None  # EVAL ONLY: what really went wrong, if anything


class DeliveryEvent(SQLModel, table=True):
    __tablename__ = "delivery_events"

    id: int | None = Field(default=None, primary_key=True)
    order_id: int = Field(foreign_key="orders.id", index=True)
    event: str  # "placed" | "ready" | "picked_up" | "delivered"
    at: datetime


class Complaint(SQLModel, table=True):
    __tablename__ = "complaints"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    # unique: one complaint per order, enforced by the database itself so two
    # requests arriving at the same moment can't both get through (red team R9).
    order_id: int = Field(foreign_key="orders.id", unique=True)
    category: str
    text: str
    photo_provided: bool = False
    created_at: datetime = Field(index=True)
    # EVAL ONLY: was the order really bad? None for complaints that come in
    # through the chat, where nobody knows the truth.
    is_genuine: bool | None = None


class Credit(SQLModel, table=True):
    __tablename__ = "credits"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    complaint_id: int | None = Field(default=None, foreign_key="complaints.id")
    amount_eur: float
    issued_at: datetime
    expires_at: datetime  # credits expire after 6 months (III.3.4.2)


class Device(SQLModel, table=True):
    """One row per (user, device, payment method) link.

    Two users sharing a `device_id` or `payment_fingerprint` is the synthetic
    "graph signal" used to spot rings.
    """

    __tablename__ = "devices"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    device_id: str = Field(index=True)
    payment_fingerprint: str = Field(index=True)


class AuditLog(SQLModel, table=True):
    """One row per complaint decision, written by the orchestrator.

    Everything needed to explain the decision later is stored as JSON text:
    what the customer wrote, what intake understood, the evidence, the
    features, the score/tier/credit, the reasons and the cited clauses.
    """

    __tablename__ = "audit_log"

    id: int | None = Field(default=None, primary_key=True)
    created_at: datetime
    user_id: int = Field(foreign_key="users.id", index=True)
    order_id: int = Field(foreign_key="orders.id")
    complaint_id: int | None = Field(default=None, foreign_key="complaints.id")
    category: str
    intake_json: str = "{}"
    evidence_json: str = "{}"
    features_json: str
    score: float
    tier: int
    credit_eur: float
    reasons_json: str
    clauses_json: str = "[]"
    reply: str = ""  # what the customer was told
    llm_mode: str = "mock"  # mock | live
    sources_json: str = "{}"  # per agent: mock / live / fallback
    message: str = ""  # the customer's own words (also kept when no complaint row is saved)
    # True when the customer asked for a person: nothing is paid automatically
    # and the case goes to the review queue, whatever the engine's tier.
    routed_to_human: bool = False
    # What happened: decided | handed_off | needs_details | unclear_claim
    outcome: str = "decided"
    # What the engine would have paid. Differs from credit_eur only when
    # the case was routed to a human instead.
    engine_credit_eur: float = 0.0


class ReviewQueue(SQLModel, table=True):
    """Cases waiting for a human: tier 4, "I want a person", or a tier-2 photo."""

    __tablename__ = "review_queue"

    id: int | None = Field(default=None, primary_key=True)
    audit_id: int = Field(foreign_key="audit_log.id")
    user_id: int = Field(foreign_key="users.id", index=True)
    created_at: datetime
    # Why a human has to look: score | customer_request | customer_request+score | photo_received
    reason: str = "score"
    status: str = "open"  # open | approve | partial | reject | warn
    note: str | None = None
    # II.2.5: a restriction requires notice + a chance to respond.
    user_notified: bool = False
    resolved_at: datetime | None = None
    resolved_credit_eur: float = 0.0  # what the admin's decision paid (set by app/admin.py)


# --------------------------------------------------------------------------
# Structured inputs/outputs (not tables)
# --------------------------------------------------------------------------


class EvidenceReport(BaseModel):
    """What the order data says about the delivery (SPEC §3.1)."""

    on_time: bool
    minutes_late: float  # negative = early
    prep_to_pickup_min: float  # how long ready food waited for the courier
    courier_detour_ratio: float  # route_km / distance_km, 1.0 = direct
    photo_provided: bool = False


class RiskFeatures(BaseModel):
    """Risk features computed in Python (SPEC §3.2). Never produced by an LLM."""

    complaints_30d: int = PydField(ge=0)
    complaints_90d: int = PydField(ge=0)
    complaint_rate: float = PydField(ge=0)
    credit_to_spend_ratio: float = PydField(ge=0)
    same_category_streak: int = PydField(ge=1)  # includes the current claim
    max_text_similarity: float = PydField(ge=0, le=1)
    claim_contradicted: bool
    account_age_days: int = PydField(ge=0)
    shared_device_or_payment_with_flagged: bool
    cohort_zscore: float


class Decision(BaseModel):
    """Output of the rules engine: the only place money is decided."""

    score: float = PydField(ge=0, le=100)
    tier: int = PydField(ge=1, le=4)
    action: str  # auto_approve | verify | partial | human_review
    credit_eur: float = PydField(ge=0)
    credit_expires_on: date | None
    reasons: list[str]
    contributions: dict[str, float]  # points per feature, for the explainability panel

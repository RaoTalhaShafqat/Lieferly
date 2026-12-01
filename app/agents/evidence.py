"""Evidence agent: what does the order data say about this delivery?

Two outputs with different jobs:
- `report` (EvidenceReport): the numbers the rules engine uses. ALWAYS computed
  by code (app/features.build_evidence), never typed by the model, so a
  misread minute can never change a customer's credit.
- `summary`: two or three sentences for the admin panel. In live mode Claude
  writes it after calling the order tools itself (a real tool-use loop); in
  mock mode a template writes it.
"""

import json

from pydantic import BaseModel
from sqlmodel import Session

from app import features as ft
from app.llm import LLM, Answer, Tool, ToolRun
from app.models import EvidenceReport
from app.tools import orders

SYSTEM = """You are the evidence step of Lieferly's food-delivery support system.
Use the tools to look up the order, its delivery timeline and the weather.
Then write a neutral summary of at most three sentences for the support team:
was the delivery on time compared with the promised time, how long did the
ready food wait for the courier, and anything unusual. Only state facts that
the tools returned. Do not judge the customer and do not suggest compensation."""

ORDER_ID_SCHEMA = {
    "type": "object",
    "properties": {"order_id": {"type": "integer", "description": "The order to look up"}},
    "required": ["order_id"],
    "additionalProperties": False,
}


class EvidenceResult(BaseModel):
    report: EvidenceReport
    summary: str
    tool_calls: list[str]


def make_tools(session: Session) -> list[Tool]:
    """Wrap the order tools so the model can call them. Results go back as JSON text."""

    def as_json(data: object) -> str:
        if isinstance(data, list):
            return json.dumps([d.model_dump(mode="json") for d in data])
        return data.model_dump_json()

    return [
        Tool(
            "get_order",
            "Order details: restaurant, total, distance, promised and actual delivery time.",
            ORDER_ID_SCHEMA,
            lambda args: as_json(orders.get_order(session, args["order_id"])),
        ),
        Tool(
            "get_delivery_timeline",
            "Timestamps of the delivery steps: placed, ready, picked_up, delivered.",
            ORDER_ID_SCHEMA,
            lambda args: as_json(orders.get_delivery_timeline(session, args["order_id"])),
        ),
        Tool(
            "get_weather",
            "Weather at the time of the order: clear, rain or snow.",
            ORDER_ID_SCHEMA,
            lambda args: as_json(orders.get_weather(session, args["order_id"])),
        ),
    ]


def template_summary(report: EvidenceReport, weather: str) -> str:
    """The mock/fallback summary, built from the computed numbers."""
    m = round(report.minutes_late)
    if m < 0:
        timing = f"Delivered {-m} min before the promised time"
    elif m == 0:
        timing = "Delivered at the promised time"
    else:
        timing = f"Delivered {m} min after the promised time"
    return (
        f"{timing}. The food waited {round(report.prep_to_pickup_min)} min for the courier; "
        f"route was {report.courier_detour_ratio:.2f}x the direct distance. Weather: {weather}."
    )


def run_evidence(
    llm: LLM, session: Session, order_id: int, photo_provided: bool
) -> Answer[EvidenceResult]:
    # 1. The numbers: computed by code, whatever the model does.
    report = ft.load_evidence(session, order_id, photo_provided)
    weather = orders.get_weather(session, order_id).weather
    tools = make_tools(session)

    def mock() -> ToolRun:
        # Same steps a model would take: call every tool once, then summarise.
        for t in tools:
            t.run({"order_id": order_id})
        return ToolRun(
            text=template_summary(report, weather),
            calls=[f"{t.name}(order_id={order_id})" for t in tools],
        )

    # 2. The summary: written by Claude after it called the tools itself.
    answer = llm.run_tools(
        system=SYSTEM,
        prompt=f"Summarise the delivery evidence for order {order_id}.",
        tools=tools,
        mock=mock,
    )
    result = EvidenceResult(
        report=report,
        # An empty final text is useless to the admin: use the template instead.
        summary=answer.value.text or template_summary(report, weather),
        tool_calls=answer.value.calls,
    )
    # Same source/model/note as the loop, but carrying the full result.
    return Answer(value=result, source=answer.source, model=answer.model, note=answer.note)

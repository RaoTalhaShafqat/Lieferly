"""Order tools: facts about one delivery, read straight from the database.

These are the functions the Evidence agent can call. They are pure reads,
return typed pydantic objects, and never change anything.
"""

from datetime import datetime

from pydantic import BaseModel
from sqlmodel import Session, select

from app.models import DeliveryEvent, Order


class ToolError(Exception):
    """A tool was asked for something that does not exist."""


class OrderInfo(BaseModel):
    order_id: int
    user_id: int
    restaurant: str
    total_eur: float
    distance_km: float
    route_km: float
    placed_at: datetime
    promised_at: datetime
    delivered_at: datetime


class TimelineEvent(BaseModel):
    event: str  # placed | ready | picked_up | delivered
    at: datetime


class WeatherInfo(BaseModel):
    order_id: int
    weather: str  # clear | rain | snow


def _load_order(session: Session, order_id: int) -> Order:
    order = session.get(Order, order_id)
    if order is None:
        raise ToolError(f"order {order_id} not found")
    return order


def get_order(session: Session, order_id: int) -> OrderInfo:
    o = _load_order(session, order_id)
    # Fields are listed one by one on purpose: the eval-only `problem` column
    # must never reach an agent.
    return OrderInfo(
        order_id=o.id,
        user_id=o.user_id,
        restaurant=o.restaurant,
        total_eur=o.total_eur,
        distance_km=o.distance_km,
        route_km=o.route_km,
        placed_at=o.placed_at,
        promised_at=o.promised_at,
        delivered_at=o.delivered_at,
    )


def get_delivery_timeline(session: Session, order_id: int) -> list[TimelineEvent]:
    _load_order(session, order_id)  # raises if the order does not exist
    events = session.exec(
        select(DeliveryEvent).where(DeliveryEvent.order_id == order_id).order_by(DeliveryEvent.at)
    ).all()
    return [TimelineEvent(event=e.event, at=e.at) for e in events]


def get_weather(session: Session, order_id: int) -> WeatherInfo:
    return WeatherInfo(order_id=order_id, weather=_load_order(session, order_id).weather)

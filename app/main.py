"""FastAPI app: the HTTP layer around the pipeline.

    uvicorn app.main:app --reload        # then open http://localhost:8000

This file only translates HTTP to function calls and back. All decisions
happen in app/agents/orchestrator.py (customer side) and app/admin.py (admin
side). Endpoints are plain `def` functions: FastAPI runs them in worker
threads, which suits the synchronous SQLite + Anthropic calls underneath.

No login: this is a local demo. A real deployment would need authentication
on everything under /admin (listed as a limitation in SPEC.md).
"""

from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import Engine
from sqlmodel import Session, select

from app import admin
from app.agents.orchestrator import (
    ComplaintError,
    ComplaintRequest,
    PhotoResult,
    handle_complaint,
    handle_photo,
)
from app.db import get_engine, schema_is_current
from app.llm import LLM, get_llm
from app.models import Complaint, Order, Persona, User
from app.settings import Settings, get_settings

FRONTEND = Path(__file__).resolve().parents[1] / "frontend" / "index.html"


# --- request / response shapes (SPEC §6) -------------------------------------


class ChatIn(BaseModel):
    user_id: int
    order_id: int
    message: str = Field(min_length=1, max_length=2000)
    photo: bool = False  # "photo attached"; we store the flag, not an image (SPEC §2)


class ChatOut(BaseModel):
    reply: str
    tier: int | None
    case_id: int | None
    status: str  # decided | handed_off | duplicate
    # Demo mode only: the whole case for the explainability panel.
    explain: dict[str, Any] | None = None


# --- app setup ---------------------------------------------------------------


def create_app(
    settings: Settings | None = None, engine: Engine | None = None, llm: LLM | None = None
) -> FastAPI:
    """Build the app. Tests pass their own in-memory engine and MockLLM."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs once when the server starts, not at import time, so importing
        # this module never touches the database or needs an API key.
        s = settings or get_settings()
        if engine is None and not Path(s.db_path).exists():
            raise RuntimeError(f"{s.db_path} not found: run scripts/generate_data.py first")
        e = engine or get_engine(s.db_path)
        if not schema_is_current(e):
            raise RuntimeError(
                "The database was built by an older version. Rebuild it with:\n"
                "    python scripts/generate_data.py --seed 42"
            )
        app.state.settings = s
        app.state.engine = e
        app.state.llm = llm or get_llm(s)
        yield
        if engine is None:
            e.dispose()

    app = FastAPI(title="Lieferly support triage (demo)", lifespan=lifespan)
    _add_routes(app)
    return app


def get_session(request: Request) -> Iterator[Session]:
    """One database session per request, closed afterwards."""
    with Session(request.app.state.engine) as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]


def _now(request: Request) -> datetime:
    """The demo clock (DEMO_NOW) if set, otherwise the real time."""
    return request.app.state.settings.demo_now or datetime.now(UTC)


# --- routes ------------------------------------------------------------------


def _add_routes(app: FastAPI) -> None:
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(FRONTEND)

    @app.get("/info")
    def info(request: Request) -> dict[str, Any]:
        """What the page needs to know: live or mock, demo panel on or off."""
        s: Settings = request.app.state.settings
        return {
            "llm_mode": request.app.state.llm.mode,
            "demo_mode": s.demo_mode,
            "demo_now": s.demo_now.isoformat() if s.demo_now else None,
        }

    @app.post("/chat")
    def chat(body: ChatIn, request: Request, session: SessionDep) -> ChatOut:
        req = ComplaintRequest(
            user_id=body.user_id,
            order_id=body.order_id,
            message=body.message,
            photo_provided=body.photo,
        )
        try:
            case = handle_complaint(session, request.app.state.llm, req, _now(request))
        except ComplaintError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        explain = None
        if request.app.state.settings.demo_mode:
            explain = case.model_dump(mode="json", exclude={"reply"})
        return ChatOut(
            reply=case.reply,
            tier=case.tier,
            case_id=case.case_id,
            status=case.status,
            explain=explain,
        )

    @app.post("/chat/{case_id}/photo")
    def chat_photo(case_id: int, request: Request, session: SessionDep) -> PhotoResult:
        """The customer sends the photo a tier-2 reply asked for."""
        try:
            return handle_photo(session, request.app.state.llm, case_id, _now(request))
        except ComplaintError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err

    @app.get("/admin/queue")
    def admin_queue(
        session: SessionDep,
        status: Annotated[str, Query(pattern="^(open|approve|partial|reject|warn|all)$")] = "open",
    ) -> list[admin.CaseFile]:
        return admin.list_queue(session, status)

    @app.post("/admin/queue/{case_id}")
    def admin_resolve(
        case_id: int, body: admin.Resolution, request: Request, session: SessionDep
    ) -> admin.CaseFile:
        try:
            return admin.resolve(session, case_id, body, _now(request))
        except admin.AdminError as err:
            raise HTTPException(status_code=409, detail=str(err)) from err

    @app.get("/admin/audit")
    def admin_audit(session: SessionDep, user_id: int | None = None) -> list[admin.AuditEntry]:
        return admin.audit_history(session, user_id)

    @app.get("/metrics")
    def get_metrics(session: SessionDep) -> dict[str, Any]:
        return admin.metrics(session)

    @app.get("/demo/users")
    def demo_users(session: SessionDep, per_persona: int = 3) -> list[dict[str, Any]]:
        """A few customers per persona, with their newest orders, for the picker.

        Demo only: this reads the eval-only `persona` label so you can pick
        "a serial abuser" to try. No decision code ever reads it.
        """
        complained = set(session.exec(select(Complaint.order_id)).all())
        # Orders with a review-queue row: the chat page locks their message box.
        with_colleague = admin.colleague_status(session)
        result = []
        for persona in Persona:
            users = session.exec(
                select(User)
                .where(User.persona == persona.value)
                .order_by(User.id)
                .limit(per_persona)
            ).all()
            for u in users:
                orders = session.exec(
                    select(Order)
                    .where(Order.user_id == u.id)
                    .order_by(Order.placed_at.desc())
                    .limit(8)
                ).all()
                result.append(
                    {
                        "user_id": u.id,
                        "name": u.name,
                        "language": u.language,
                        "persona": persona.value,
                        "orders": [
                            {
                                "order_id": o.id,
                                "restaurant": o.restaurant,
                                "total_eur": o.total_eur,
                                "placed_at": o.placed_at.isoformat(),
                                "has_complaint": o.id in complained,
                                # None, "open", or the admin's decision (approve, ...)
                                "with_colleague": with_colleague.get(o.id),
                            }
                            for o in orders
                        ],
                    }
                )
        return result


app = create_app()

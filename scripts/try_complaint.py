"""Send one complaint through the full pipeline and print what happened.

    python scripts/try_complaint.py                                   # mock mode, defaults
    python scripts/try_complaint.py --persona serial_abuser
    python scripts/try_complaint.py --message "Das Essen war kalt" --persona honest_rare
    LLM_MODE=live python scripts/try_complaint.py                     # real Claude calls

It works on a temporary COPY of data/lieferly.db, so your database is never
changed. Live mode needs ANTHROPIC_API_KEY in .env and costs a small amount per
run (5 small-model calls; check the usage page in the Claude Console).

The script picks a demo customer by persona. Reading the persona is fine
here (it's a demo tool); the app itself never reads it.
"""

import argparse
import json
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlmodel import Session, select  # noqa: E402

from app.agents.orchestrator import ComplaintRequest, handle_complaint  # noqa: E402
from app.db import get_engine  # noqa: E402
from app.llm import get_llm  # noqa: E402
from app.models import Complaint, Order, Persona, User  # noqa: E402
from app.settings import get_settings  # noqa: E402


def pick_order(session: Session, persona: str, user_id: int | None) -> Order:
    """The newest order of a matching customer that has no complaint yet."""
    complained = set(session.exec(select(Complaint.order_id)).all())
    query = select(User).where(User.id == user_id) if user_id else select(User)
    if not user_id:
        query = query.where(User.persona == persona)
    for user in session.exec(query.order_by(User.id)).all():
        orders = session.exec(
            select(Order).where(Order.user_id == user.id).order_by(Order.placed_at.desc())
        ).all()
        for order in orders:
            if order.id not in complained:
                return order
    raise SystemExit(f"no order without a complaint found for persona={persona} user={user_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one complaint through the pipeline.")
    parser.add_argument("--persona", default="honest_rare", choices=[p.value for p in Persona])
    parser.add_argument("--user", type=int, help="use this user id instead of a persona")
    parser.add_argument("--message", help="complaint text (default depends on persona)")
    parser.add_argument("--photo", action="store_true", help="pretend a photo was attached")
    # The synthetic data ends on 1 Nov 2026. Using the real clock would let the
    # 90-day history window slide away from the data, so results would change
    # from day to day. A fixed demo clock keeps every run reproducible.
    parser.add_argument(
        "--now",
        default="2026-11-02T12:00:00+00:00",
        type=datetime.fromisoformat,
        help="the time the complaint is made (default: the day after the data ends)",
    )
    args = parser.parse_args()

    settings = get_settings()
    source_db = Path(settings.db_path)
    if not source_db.exists():
        raise SystemExit(f"{source_db} not found: run scripts/generate_data.py first")

    with tempfile.TemporaryDirectory() as tmp:
        db_copy = Path(tmp) / "copy.db"
        shutil.copy(source_db, db_copy)  # never touch the real database
        engine = get_engine(db_copy)
        with Session(engine) as session:
            order = pick_order(session, args.persona, args.user)
            # Plain ints: the commit inside handle_complaint expires ORM objects.
            user_id, order_id = order.user_id, order.id
            message = args.message
            if message is None:
                last = session.exec(
                    select(Complaint)
                    .where(Complaint.user_id == user_id)
                    .order_by(Complaint.created_at.desc())
                ).first()
                message = last.text if last else "My food arrived cold."

            llm = get_llm(settings)
            request = ComplaintRequest(
                user_id=user_id, order_id=order_id, message=message,
                photo_provided=args.photo,
            )  # fmt: skip
            case = handle_complaint(session, llm, request, args.now)
        engine.dispose()

    print(f"mode: {case.llm_mode}   user {user_id}   order {order_id}   status: {case.status}")
    print(f"message: {message}\n")
    for t in case.trace:
        extra = f" ({t.model})" if t.model else ""
        note = f"  <- {t.note}" if t.note else ""
        print(f"  {t.agent:<13} {t.source}{extra}{note}")
    if case.decision:
        d = case.decision
        print(f"\nintake:   {case.intake.category.value} / {case.intake.language}: "
              f"{case.intake.claim_summary}")  # fmt: skip
        print(f"evidence: {case.evidence.summary}")
        print(f"tools:    {', '.join(case.evidence.tool_calls)}")
        print(f"decision: score {d.score}, tier {d.tier} ({d.action}), engine credit "
              f"€{d.credit_eur:.2f}, paid now €{case.credit_paid_eur:.2f}")  # fmt: skip
        if case.queue_reason:
            print(f"queued:   {case.queue_reason}")
        for r in d.reasons:
            print(f"  - {r}")
        print(f"clauses:  {json.dumps([c.id for c in case.clauses])}")
    print(f"\nreply to customer:\n  {case.reply}")


if __name__ == "__main__":
    main()

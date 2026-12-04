"""Replay every synthetic complaint through the decision path and measure it (SPEC §8).

    python scripts/evaluate.py                     # data/lieferly.db -> reports/
    python scripts/evaluate.py --seed 7            # a fresh in-memory dataset (held out)
    python scripts/evaluate.py --config my.yaml    # try other weights
    LLM_MODE=live python scripts/evaluate.py --live-sample 60   # + live intake check

What is replayed: for each complaint, in time order, exactly what the chat
pipeline does with that message, using the same functions: mock intake (the
category), the evidence from the order timeline, the risk features "as of"
the moment of the complaint (no look-ahead), the rules engine and the
routing. No database writes and no model calls, so a full run is free and
deterministic.

This script is the ONLY place that reads the ground-truth labels
(users.persona, users.is_abuser, complaints.is_genuine). They are used to
grade the decisions, never to make them.

Expensive part (features) runs once; scoring is cheap, so `score()` can be
called again with other weights for tuning.
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import Engine  # noqa: E402
from sqlmodel import Session, select  # noqa: E402

from app import features as ft  # noqa: E402
from app.agents.intake import asks_for_human, mock_intake  # noqa: E402
from app.agents.orchestrator import _route  # noqa: E402
from app.db import get_engine  # noqa: E402
from app.models import Category, Complaint, EvidenceReport, Order, RiskFeatures, User  # noqa: E402
from app.rules.config import RiskConfig, load_config, load_config_file  # noqa: E402
from app.rules.engine import credit_for_tier, decide  # noqa: E402

PERSONAS = ["honest_rare", "honest_unlucky", "opportunist", "serial_abuser", "ring"]
TIER_COLORS = {1: "#2f8f5b", 2: "#d4a017", 3: "#d0621b", 4: "#b8323a", 0: "#8a8f98"}


# --- replay -------------------------------------------------------------------


@dataclass
class Case:
    """One replayed complaint: what the pipeline saw, plus the truth for grading."""

    complaint_id: int
    user_id: int
    created_at: str
    text: str
    order_total: float
    true_category: str  # what the generator meant (eval only)
    intake_category: Category  # what mock intake understood
    handoff: bool
    evidence: EvidenceReport
    features: RiskFeatures
    persona: str  # eval only
    is_abuser: bool  # eval only
    is_genuine: bool | None  # eval only: was the order really bad?


def replay(session: Session) -> list[Case]:
    """Compute evidence and features for every complaint, oldest first."""
    users = {u.id: u for u in session.exec(select(User)).all()}
    # Only synthetic complaints have ground truth. Complaints typed into the chat
    # (is_genuine IS NULL) can't be graded, so they are skipped here; they still
    # count as history for the complaints that come after them.
    complaints = session.exec(
        select(Complaint)
        .where(Complaint.is_genuine.is_not(None))
        .order_by(Complaint.created_at, Complaint.id)
    ).all()
    cases = []
    for c in complaints:
        intake = mock_intake(c.text)
        evidence = ft.load_evidence(session, c.order_id, c.photo_provided)
        features = ft.compute_features(
            session, c.user_id, intake.category, c.text, evidence, as_of=c.created_at
        )
        order = session.get(Order, c.order_id)
        user = users[c.user_id]
        cases.append(
            Case(
                complaint_id=c.id,
                user_id=c.user_id,
                created_at=c.created_at.isoformat(),
                text=c.text,
                order_total=order.total_eur,
                true_category=c.category,
                intake_category=intake.category,
                handoff=intake.wants_human or asks_for_human(c.text),
                evidence=evidence,
                features=features,
                persona=user.persona,
                is_abuser=user.is_abuser,
                is_genuine=c.is_genuine,
            )
        )
    return cases


# --- scoring ------------------------------------------------------------------


@dataclass
class Scored:
    case: Case
    score: float
    tier: int
    status: str  # decided | handed_off | needs_details | unclear_claim
    flagged: bool  # sent to a human because of the score (tier 4)
    paid: float  # paid automatically at decision time
    baseline: float  # what "always credit 30%, cap €10" pays
    reasons: list[str] = field(default_factory=list)


def score(cases: list[Case], config: RiskConfig | None = None) -> list[Scored]:
    """Run the rules engine + routing on precomputed features (cheap)."""
    config = config or load_config()
    out = []
    for c in cases:
        d = decide(c.features, c.evidence, c.intake_category, c.order_total, _NOW, config)
        route = _route(c.handoff, c.intake_category, d.tier, asked_before=False)
        out.append(
            Scored(
                case=c,
                score=d.score,
                tier=d.tier,
                status=route.status,
                flagged=d.tier == 4,
                paid=d.credit_eur if route.pays else 0.0,
                baseline=credit_for_tier(1, c.order_total, config),
                reasons=d.reasons,
            )
        )
    return out


# decide() only uses `now` for the credit's expiry date, which we don't grade.
_NOW = datetime(2026, 11, 2, 12, 0, tzinfo=UTC)


# --- metrics (pure functions, unit-tested) -------------------------------------


def confusion(actual: list[bool], predicted: list[bool]) -> dict[str, int]:
    """Counts of true/false positives/negatives. 'Positive' = abuser / flagged."""
    pairs = Counter(zip(actual, predicted, strict=True))
    return {
        "tp": pairs[(True, True)],
        "fp": pairs[(False, True)],
        "fn": pairs[(True, False)],
        "tn": pairs[(False, False)],
    }


def rate(part: int | float, whole: int | float) -> float:
    return round(part / whole, 4) if whole else 0.0


def summarize(scored: list[Scored]) -> dict:
    honest = [s for s in scored if not s.case.is_abuser]
    abusers = [s for s in scored if s.case.is_abuser]
    cm = confusion([s.case.is_abuser for s in scored], [s.flagged for s in scored])

    # Per customer: flagged if ANY of their complaints reached tier 4.
    by_user: dict[int, list[Scored]] = defaultdict(list)
    for s in scored:
        by_user[s.case.user_id].append(s)
    users_flagged = {u: any(x.flagged for x in xs) for u, xs in by_user.items()}
    user_is_abuser = {u: xs[0].case.is_abuser for u, xs in by_user.items()}
    honest_users = [u for u in by_user if not user_is_abuser[u]]
    abuser_users = [u for u in by_user if user_is_abuser[u]]

    per_persona = {}
    for p in PERSONAS:
        group = [s for s in scored if s.case.persona == p]
        tiers = Counter(s.tier for s in group if s.status in ("decided",))
        per_persona[p] = {
            "complaints": len(group),
            "tiers": {str(t): rate(tiers[t], len(group)) for t in (1, 2, 3, 4)},
            "needs_details": rate(sum(s.status == "needs_details" for s in group), len(group)),
            "paid_eur": round(sum(s.paid for s in group), 2),
            "baseline_eur": round(sum(s.baseline for s in group), 2),
        }

    paid = sum(s.paid for s in scored)
    baseline = sum(s.baseline for s in scored)
    return {
        "complaints": len(scored),
        "confusion": cm,
        "precision": rate(cm["tp"], cm["tp"] + cm["fp"]),
        "recall": rate(cm["tp"], cm["tp"] + cm["fn"]),
        "fpr_honest_complaints": rate(cm["fp"], cm["fp"] + cm["tn"]),
        "honest_auto_approved": rate(
            sum(s.tier == 1 and s.status == "decided" for s in honest), len(honest)
        ),
        "honest_needs_details": rate(sum(s.status == "needs_details" for s in honest), len(honest)),
        "users": {
            "honest": len(honest_users),
            "honest_ever_flagged": rate(
                sum(users_flagged[u] for u in honest_users), len(honest_users)
            ),
            "abusers": len(abuser_users),
            "abusers_ever_flagged": rate(
                sum(users_flagged[u] for u in abuser_users), len(abuser_users)
            ),
        },
        "money": {
            "baseline_eur": round(baseline, 2),
            "paid_eur": round(paid, 2),
            "saved_eur": round(baseline - paid, 2),
            "saved_on_abusers_eur": round(sum(s.baseline - s.paid for s in abusers), 2),
            "withheld_from_honest_eur": round(sum(s.baseline - s.paid for s in honest), 2),
            "abuser_complaints_paid_automatically": rate(
                sum(s.paid > 0 for s in abusers), len(abusers)
            ),
        },
        "intake_accuracy_mock": rate(
            sum(s.case.intake_category.value == s.case.true_category for s in scored), len(scored)
        ),
        "per_persona": per_persona,
    }


# --- live intake sample -------------------------------------------------------


def live_intake_sample(cases: list[Case], n: int, seed: int = 1) -> dict:
    """Ask the real model to classify n random complaints; compare with mock and truth."""
    from app.agents.intake import run_intake
    from app.llm import get_llm
    from app.settings import get_settings

    settings = get_settings()
    if settings.llm_mode != "live":
        raise SystemExit("--live-sample needs LLM_MODE=live")
    llm = get_llm(settings)
    sample = random.Random(seed).sample(cases, min(n, len(cases)))
    live_ok = mock_ok = fallbacks = 0
    misses = []
    for c in sample:
        answer = run_intake(llm, c.text)
        fallbacks += answer.source != "live"
        live_ok += answer.value.category.value == c.true_category
        mock_ok += c.intake_category.value == c.true_category
        if answer.value.category.value != c.true_category:
            misses.append({"text": c.text, "truth": c.true_category, "live": answer.value.category})
    return {
        "n": len(sample),
        "live_accuracy": rate(live_ok, len(sample)),
        "mock_accuracy": rate(mock_ok, len(sample)),
        "fallbacks": fallbacks,
        "live_misses": misses[:10],
    }


# --- charts (plain SVG, no plotting library) -----------------------------------


def svg_tiers(summary: dict) -> str:
    """Stacked bars: share of each persona's complaints per tier."""
    w, row, left, top = 640, 38, 130, 40
    h = top + row * len(PERSONAS) + 50
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
        f'font-family="system-ui, sans-serif" font-size="12">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{left}" y="22" font-size="14" font-weight="600" fill="#1d1d1b">'
        "Where each persona's complaints end up</text>",
    ]
    bar_w = w - left - 30
    for i, p in enumerate(PERSONAS):
        y = top + i * row
        parts.append(
            f'<text x="{left - 8}" y="{y + 17}" text-anchor="end" fill="#1d1d1b">{p}</text>'
        )
        x = left
        shares = summary["per_persona"][p]["tiers"]
        segments = [(t, shares[str(t)]) for t in (1, 2, 3, 4)]
        segments.append((0, summary["per_persona"][p]["needs_details"]))
        for t, share in segments:
            width = share * bar_w
            if width <= 0:
                continue
            parts.append(
                f'<rect x="{x:.1f}" y="{y}" width="{width:.1f}" height="24" '
                f'fill="{TIER_COLORS[t]}"/>'
            )
            if width > 30:
                parts.append(
                    f'<text x="{x + width / 2:.1f}" y="{y + 16}" text-anchor="middle" '
                    f'fill="#ffffff">{share:.0%}</text>'
                )
            x += width
    ly = top + row * len(PERSONAS) + 18
    labels = [(1, "tier 1 auto"), (2, "tier 2 photo"), (3, "tier 3 partial"),
              (4, "tier 4 human"), (0, "asked for details")]  # fmt: skip
    for j, (t, label) in enumerate(labels):
        lx = left + j * 100
        parts.append(f'<rect x="{lx}" y="{ly}" width="12" height="12" fill="{TIER_COLORS[t]}"/>')
        parts.append(f'<text x="{lx + 16}" y="{ly + 10}" fill="#1d1d1b">{label}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_money(summary: dict) -> str:
    """Paired bars per persona: baseline credits vs what the system paid."""
    w, h, left, bottom, top = 640, 300, 60, 250, 40
    peak = max(v["baseline_eur"] for v in summary["per_persona"].values()) or 1
    step = 10 ** (len(str(int(peak))) - 1)  # a round tick size: 10, 100, 1000…
    top_tick = ((int(peak) // step) + 1) * step
    scale = (bottom - top) / top_tick
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
        f'font-family="system-ui, sans-serif" font-size="12">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{left}" y="22" font-size="14" font-weight="600" fill="#1d1d1b">'
        "Credits: always-30% baseline vs this system (€)</text>",
    ]
    for tick in range(0, top_tick + 1, step):
        y = bottom - tick * scale
        parts.append(
            f'<line x1="{left}" x2="{w - 20}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e3e1db"/>'
        )
        parts.append(
            f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" fill="#6b6a66">{tick}</text>'
        )
    group_w = (w - left - 20) / len(PERSONAS)
    for i, p in enumerate(PERSONAS):
        v = summary["per_persona"][p]
        gx = left + i * group_w + group_w * 0.15
        for j, (value, color) in enumerate(
            [(v["baseline_eur"], "#b9b6ad"), (v["paid_eur"], "#1f7a5a")]
        ):
            bh = value * scale
            x = gx + j * group_w * 0.36
            parts.append(
                f'<rect x="{x:.1f}" y="{bottom - bh:.1f}" width="{group_w * 0.34:.1f}" '
                f'height="{bh:.1f}" fill="{color}"/>'
            )
        parts.append(
            f'<text x="{gx + group_w * 0.35:.1f}" y="{bottom + 16}" text-anchor="middle" '
            f'fill="#1d1d1b">{p}</text>'
        )
    parts.append(f'<rect x="{left}" y="{h - 22}" width="12" height="12" fill="#b9b6ad"/>')
    parts.append(f'<text x="{left + 16}" y="{h - 12}" fill="#1d1d1b">baseline (always 30%)</text>')
    parts.append(f'<rect x="{left + 180}" y="{h - 22}" width="12" height="12" fill="#1f7a5a"/>')
    parts.append(f'<text x="{left + 196}" y="{h - 12}" fill="#1d1d1b">paid by this system</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# --- report -------------------------------------------------------------------


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def report_markdown(summary: dict, title: str, live: dict | None) -> str:
    cm, m, u = summary["confusion"], summary["money"], summary["users"]
    paid_abusers = pct(m["abuser_complaints_paid_automatically"])
    ok = lambda good: "✅" if good else "❌"  # noqa: E731
    lines = [
        f"# {title}",
        "",
        f"{summary['complaints']} synthetic complaints replayed through the decision path "
        "(mock intake → evidence → features as of the complaint time → rules engine → routing). "
        '"Flagged" means tier 4 (sent to a human because of the score).',
        "",
        "## Targets (SPEC §8)",
        "",
        "| Metric | Result | Target | |",
        "|---|---|---|---|",
        f"| False-positive rate on honest complaints | {pct(summary['fpr_honest_complaints'])} "
        f"| < 3% | {ok(summary['fpr_honest_complaints'] < 0.03)} |",
        f"| Honest complaints auto-approved (tier 1) | {pct(summary['honest_auto_approved'])} "
        f"| > 85% | {ok(summary['honest_auto_approved'] > 0.85)} |",
        "",
        "## Confusion matrix (per complaint)",
        "",
        "| | flagged (tier 4) | not flagged |",
        "|---|---|---|",
        f"| abuser's complaint | {cm['tp']} (TP) | {cm['fn']} (FN) |",
        f"| honest complaint | {cm['fp']} (FP) | {cm['tn']} (TN) |",
        "",
        f"- Precision: **{pct(summary['precision'])}** "
        "(of flagged complaints, how many were abusers')",
        f"- Recall: **{pct(summary['recall'])}** (of abusers' complaints, how many were flagged)",
        f"- Abusers' complaints still paid automatically: {paid_abusers}",
        "",
        "## Per customer",
        "",
        f"- Honest customers flagged at least once: "
        f"{pct(u['honest_ever_flagged'])} of {u['honest']}",
        f"- Abusers flagged at least once: {pct(u['abusers_ever_flagged'])} of {u['abusers']}",
        "",
        "## Per persona",
        "",
        "![tiers per persona](tiers_by_persona.svg)",
        "",
        "| Persona | Complaints | Tier 1 | Tier 2 | Tier 3 | Tier 4 | Asked for details |",
        "|---|---|---|---|---|---|---|",
    ]
    for p, v in summary["per_persona"].items():
        t = v["tiers"]
        lines.append(
            f"| {p} | {v['complaints']} | {pct(t['1'])} | {pct(t['2'])} | {pct(t['3'])} "
            f"| {pct(t['4'])} | {pct(v['needs_details'])} |"
        )
    lines += [
        "",
        "## Money",
        "",
        "![credits vs baseline](credits_vs_baseline.svg)",
        "",
        "| | € |",
        "|---|---|",
        f"| Baseline: always credit 30% (cap €10) | {m['baseline_eur']:.2f} |",
        f"| Paid automatically by this system | {m['paid_eur']:.2f} |",
        f"| Saved | {m['saved_eur']:.2f} |",
        f"| … of which on abusers' complaints | {m['saved_on_abusers_eur']:.2f} |",
        "| … withheld from honest complaints at decision time "
        f"| {m['withheld_from_honest_eur']:.2f} |",
        "",
        '"Withheld" is not all lost: tier-2 customers get paid after a photo and tier-4 '
        "cases after a human approves. This replay can't simulate those follow-ups, so it "
        "shows the worst case for honest customers.",
        "",
        "## Intake",
        "",
        f"- Mock (keyword) intake picks the generator's category for "
        f"{pct(summary['intake_accuracy_mock'])} of complaints; "
        f'{pct(summary["honest_needs_details"])} of honest complaints got "what went wrong?" '
        "because no keyword matched.",
    ]
    if live:
        lines += [
            f"- Live intake sample: {live['n']} random complaints, live model "
            f"{pct(live['live_accuracy'])} vs mock {pct(live['mock_accuracy'])} on the same "
            f"messages ({live['fallbacks']} fallbacks).",
        ]
    lines += [
        "",
        "## How to read this",
        "",
        "- Ground-truth labels are read only by `scripts/evaluate.py`, never by the pipeline.",
        "- Each complaint is scored with history strictly before it. Historical credits in the "
        "features come from the generator's always-30% baseline, not from this system's "
        "decisions (a counterfactual replay would need a simulation).",
        "- Complaints early in the 6-month window have little history, so they look cleaner "
        "than they would in a longer-running system.",
        "",
        "Generated by `python scripts/evaluate.py`.",
    ]
    return "\n".join(lines) + "\n"


def write_reports(summary: dict, out: Path, title: str, live: dict | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.md").write_text(report_markdown(summary, title, live), encoding="utf-8")
    (out / "eval.json").write_text(
        json.dumps({**summary, "live_intake": live}, indent=2, default=str), encoding="utf-8"
    )
    (out / "tiers_by_persona.svg").write_text(svg_tiers(summary), encoding="utf-8")
    (out / "credits_vs_baseline.svg").write_text(svg_money(summary), encoding="utf-8")


def load_cases(db: str | None, seed: int | None) -> list[Case]:
    if seed is not None:
        from scripts.generate_data import generate, write

        engine: Engine = get_engine(":memory:")
        write(generate(seed=seed), engine)
    else:
        if not Path(db).exists():
            raise SystemExit(f"{db} not found: run scripts/generate_data.py first")
        engine = get_engine(db)
    with Session(engine) as session:
        cases = replay(session)
    engine.dispose()
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the triage decisions (SPEC §8).")
    parser.add_argument("--db", default="data/lieferly.db")
    parser.add_argument("--seed", type=int, help="evaluate a fresh in-memory dataset instead")
    parser.add_argument("--config", help="weights YAML to use instead of config/risk_weights.yaml")
    parser.add_argument("--out", default="reports")
    parser.add_argument("--live-sample", type=int, default=0, help="also run N live intake calls")
    args = parser.parse_args()

    cases = load_cases(args.db, args.seed)
    config = load_config_file(args.config) if args.config else load_config()
    summary = summarize(score(cases, config))
    live = live_intake_sample(cases, args.live_sample) if args.live_sample else None
    source = f"held-out seed {args.seed}" if args.seed is not None else args.db
    write_reports(summary, Path(args.out), f"Lieferly evaluation: {source}", live)

    print(f"{summary['complaints']} complaints | FPR honest {pct(summary['fpr_honest_complaints'])}"
          f" | honest auto-approved {pct(summary['honest_auto_approved'])}"
          f" | precision {pct(summary['precision'])} | recall {pct(summary['recall'])}"
          f" | saved €{summary['money']['saved_eur']:.2f}")  # fmt: skip
    print(f"wrote {args.out}/eval.md")


if __name__ == "__main__":
    main()

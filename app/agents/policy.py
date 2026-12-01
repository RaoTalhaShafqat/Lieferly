"""Policy agent: which Lieferly policy clauses apply to this complaint?

Two steps:
1. Retrieval (code): `search_policy` finds the most similar clauses.
2. Selection (model): Claude picks the relevant ones from those candidates and
   says why in one line. Code then drops any id that was not a candidate, so
   the model can never cite a clause that doesn't exist.

The clauses that follow from the *decision* (credit, expiry, photo request,
human review) are added by `clauses_for_decision`, in code, after the engine
has decided.
"""

from pydantic import BaseModel

from app.llm import LLM, Answer
from app.models import Category
from app.tools.policy import PolicyHit, get_clause, search_policy


class CitedClause(BaseModel):
    id: str
    title: str
    why: str  # one line: why this clause applies


class ClauseChoice(BaseModel):
    id: str
    why: str


class PolicySelection(BaseModel):
    """What the model returns: chosen clause ids, each with a reason."""

    clauses: list[ClauseChoice]


SYSTEM = """You are the policy step of Lieferly's food-delivery support system.
You get a complaint and a list of candidate policy clauses. Choose the one to
three clauses that are relevant to handling this complaint, and give each a
reason of at most 15 words. Only use clause ids from the candidate list."""

# Mock mode: a fixed, sensible choice per category.
MOCK_CLAUSES: dict[Category, list[str]] = {
    Category.COLD: ["IV.9", "IV.10.2"],
    Category.LATE: ["IV.9", "IV.4.5"],
    Category.MISSING_ITEM: ["IV.10.1", "IV.4.5"],
    Category.WRONG_ITEM: ["IV.10.1", "IV.4.5"],
    Category.DAMAGED: ["IV.10.1", "IV.10.2"],
    Category.OTHER: ["IV.4.5"],
}

# Clauses that every decision of a given tier rests on.
DECISION_CLAUSES: dict[int, list[tuple[str, str]]] = {
    1: [("III.3.4.1", "credit is paid as Lieferly credit"),
        ("III.3.4.2", "credit expires after six months")],
    2: [("IV.10.2", "a photo is requested before any credit")],
    3: [("III.3.4.1", "credit is paid as Lieferly credit"),
        ("III.3.4.2", "credit expires after six months")],
    4: [("II.2.5", "a person reviews the case; no automatic restriction")],
}  # fmt: skip


def build_query(category: str, claim_summary: str) -> str:
    return f"{category.replace('_', ' ')} order complaint. {claim_summary}"


def mock_selection(category: Category) -> PolicySelection:
    return PolicySelection(
        clauses=[
            ClauseChoice(id=cid, why=f"relevant to a '{category.value}' complaint")
            for cid in MOCK_CLAUSES[category]
        ]
    )


def to_cited(selection: PolicySelection, candidates: list[PolicyHit]) -> list[CitedClause]:
    """Keep only real candidate ids (no duplicates), in the model's order."""
    allowed = {h.clause.id: h.clause for h in candidates}
    cited: list[CitedClause] = []
    for choice in selection.clauses:
        clause = allowed.get(choice.id)
        if clause and all(c.id != clause.id for c in cited):
            cited.append(CitedClause(id=clause.id, title=clause.title, why=choice.why))
    return cited


def run_policy(llm: LLM, category: Category, claim_summary: str) -> Answer[list[CitedClause]]:
    candidates = search_policy(build_query(category, claim_summary), k=4)
    # Mock mode may name a clause that retrieval ranked lower, so add those too.
    for cid in MOCK_CLAUSES[category]:
        clause = get_clause(cid)
        if clause and all(h.clause.id != cid for h in candidates):
            candidates.append(PolicyHit(clause=clause, score=0.0))

    listing = "\n".join(f"- {h.clause.id} {h.clause.title}: {h.clause.text}" for h in candidates)
    answer = llm.parse(
        system=SYSTEM,
        prompt=(
            f"Complaint category: {category.value}\nSummary: {claim_summary}\n\n"
            f"Candidate clauses:\n{listing}"
        ),
        output=PolicySelection,
        mock=lambda: mock_selection(category),
        effort="low",
    )
    cited = to_cited(answer.value, candidates)
    if not cited:  # the model chose nothing valid: fall back to the fixed choice
        cited = to_cited(mock_selection(category), candidates)
    return Answer(value=cited, source=answer.source, model=answer.model, note=answer.note)


def clauses_for_decision(tier: int) -> list[CitedClause]:
    """The clauses the decision itself relies on (added in code, never by the model)."""
    cited = []
    for cid, why in DECISION_CLAUSES[tier]:
        clause = get_clause(cid)
        if clause:
            cited.append(CitedClause(id=cid, title=clause.title, why=why))
    return cited

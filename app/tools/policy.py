"""Policy search: a small retrieval step ("RAG") over data/policy/*.md.

Each file holds one clause with a YAML header (id, title) and the clause text.
`search_policy` ranks clauses by TF-IDF cosine similarity to a query, the
same technique features.py uses for complaint texts. No embeddings model or
extra dependency is needed for 8 short clauses.
"""

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

POLICY_DIR = Path(__file__).resolve().parents[2] / "data" / "policy"


class PolicyClause(BaseModel):
    id: str  # e.g. "IV.9"
    title: str
    text: str


class PolicyHit(BaseModel):
    clause: PolicyClause
    score: float  # 0..1 similarity to the query


def parse_clause_file(content: str) -> PolicyClause:
    """Split '---\\n<yaml>\\n---\\n<text>' into a PolicyClause."""
    _, header, body = content.split("---", 2)
    meta = yaml.safe_load(header)
    return PolicyClause(id=str(meta["id"]), title=meta["title"], text=" ".join(body.split()))


@lru_cache(maxsize=4)
def load_clauses(policy_dir: Path = POLICY_DIR) -> tuple[PolicyClause, ...]:
    """All clauses, sorted by id. Cached: the files never change while running."""
    clauses = [parse_clause_file(p.read_text(encoding="utf-8")) for p in policy_dir.glob("*.md")]
    if not clauses:
        raise FileNotFoundError(f"no policy clauses in {policy_dir}")
    return tuple(sorted(clauses, key=lambda c: c.id))


def get_clause(clause_id: str) -> PolicyClause | None:
    return next((c for c in load_clauses() if c.id == clause_id), None)


def search_policy(query: str, k: int = 4) -> list[PolicyHit]:
    """The k clauses most similar to `query`, best first."""
    clauses = load_clauses()
    docs = [f"{c.title}. {c.text}" for c in clauses]
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
    matrix = vectorizer.fit_transform(docs)  # fit on clauses only
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, matrix)[0]
    # Sort by score (best first), then by id so ties are deterministic.
    ranked = sorted(zip(clauses, scores, strict=True), key=lambda cs: (-cs[1], cs[0].id))
    return [PolicyHit(clause=c, score=round(float(s), 4)) for c, s in ranked[:k]]

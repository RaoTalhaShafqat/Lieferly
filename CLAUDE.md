# CLAUDE.md

Guidance for Claude Code in this repo. Read `SPEC.md` first; it's the source of truth.

## Project
Refund-abuse triage for a fictional food-delivery app ("Lieferly"). A multi-agent support pipeline checks complaints against order data and history. A deterministic rules engine decides compensation. Portfolio project by a student learning agentic orchestration and Python, so **explain non-obvious code in short comments** and keep things readable over clever.

## Hard rules
1. **LLMs never decide money.** Agents classify, gather evidence and write replies. Only `app/rules/engine.py` sets tier and credit amount.
2. **No auto-punishment.** Tier 4 goes to the human review queue. Account restrictions are admin-only actions.
3. **Customer-facing text never says "fraud" or "abuse".**
4. **Synthetic data only.** No scraping, no real Wolt data, no Wolt branding in the UI.
5. **Secrets:** `ANTHROPIC_API_KEY` only from `.env`. Never hardcode or commit it. Keep `.env.example` updated.
6. **Mock first:** every agent must work with `LLM_MODE=mock` (deterministic, no network). Tests always run in mock mode.

## Layout
```
app/
  main.py            # FastAPI app + routes
  admin.py           # review queue, admin actions, audit history, metrics
  agents/            # orchestrator.py, intake.py, evidence.py, risk.py, policy.py, response.py
  tools/             # orders.py, history.py, policy.py: functions agents can call; pure + typed
  rules/engine.py    # scoring + tiers (no LLM imports allowed here)
  rules/config.py    # loads + validates config/risk_weights.yaml
  features.py        # risk feature computation + evidence from order timeline
  db.py              # SQLite engine + table creation
  models.py          # pydantic/SQLModel schemas
  llm.py             # single wrapper: live Anthropic client OR mock
  settings.py        # env vars + tiny .env loader
config/risk_weights.yaml
data/policy/*.md     # policy clauses for RAG
frontend/index.html  # single page, plain JS, no build step
scripts/generate_data.py, scripts/try_complaint.py, scripts/evaluate.py, scripts/red_team.py
tests/
reports/            # eval.md (+ heldout/), tuning.md, red_team.md, SVG charts
Dockerfile, docker-compose.yml
```

## Commands
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/generate_data.py --seed 42     # builds data/lieferly.db
uvicorn app.main:app --reload                 # http://localhost:8000
pytest -q                                     # must pass before any commit
ruff check . && ruff format .
python scripts/evaluate.py                    # writes reports/eval.md
```

## Conventions
- Python 3.12, type hints everywhere, pydantic v2 models for all agent inputs and outputs.
- Agents return structured output (JSON → pydantic), never free text parsed with regex.
- All LLM calls go through `app/llm.py`. Model names come from env vars (`MODEL_SMALL`, `MODEL_LARGE`).
- Every `/chat` decision writes one `audit_log` row: features, score, tier, reasons, cited clauses.
- Keep functions small; tests next to each feature/rule change.
- Prefer the standard library and listed deps. Ask before adding a new dependency.

## Workflow
- Work milestone by milestone (SPEC §10). At the start of a task, state a short plan. At the end, summarize what changed and how to verify it.
- Make small commits with clear messages.
- If the spec is ambiguous, ask instead of guessing. If you change the design, update `SPEC.md` too.
- Keep token usage lean: don't re-read large generated files (DB, reports) unless needed.

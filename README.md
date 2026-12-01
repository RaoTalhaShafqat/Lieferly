# Lieferly: refund-abuse triage (portfolio project)

A multi-agent support pipeline for a **fictional** food-delivery app. Complaints are
checked against order data and history, and a deterministic rules engine decides
compensation. Not affiliated with any real company; all data is synthetic.

See [SPEC.md](SPEC.md) for the design. Full README (problem → policy → architecture →
results → limitations) comes in Milestone 4.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/generate_data.py --seed 42     # builds data/lieferly.db
pytest -q
python scripts/try_complaint.py --persona serial_abuser   # one complaint, end to end (mock)
```

Live mode (real Claude calls, needs API credits): copy `.env.example` to `.env`, set
`LLM_MODE=live` and `ANTHROPIC_API_KEY`, then run `scripts/try_complaint.py` again.

## Status
- [x] Milestone 1: skeleton, synthetic data, SQLite schema, risk features, rules engine + tests
- [x] Milestone 2: agents (mock + live), tools, policy search, orchestrator, audit log
- [ ] Milestone 3: API + chat UI
- [ ] Milestone 4: evaluation, Docker, write-up

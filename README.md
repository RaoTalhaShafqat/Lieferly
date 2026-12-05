# Lieferly: refund-abuse triage for food-delivery support

A multi-agent support pipeline for a **fictional** food-delivery app. When a customer
complains, the pipeline checks the claim against the order data and the customer's
history. A deterministic rules engine then decides whether to pay a credit straight
away, ask for a photo, pay a smaller credit, or hand the case to a colleague.

Portfolio project. Not affiliated with any real company, and all data is synthetic.
The design is in [SPEC.md](SPEC.md).

## 1. Problem

Support bots often pay a goodwill credit as soon as someone writes *"my food came cold"*.
It's fast and keeps customers happy, but it can be exploited: the same claim on orders
that arrived on time, every week, always paid.

Most complaints are genuine, so the goal is **not** to refuse refunds. It is to:

1. keep instant, friendly compensation for honest customers,
2. check claims against order data and complaint history,
3. send suspicious patterns to a human and never punish anyone automatically.

## 2. Policy basis

The rules follow public delivery-platform terms (German market, used as a case study)
and GDPR:

| Clause | What the system does |
|---|---|
| IV.4.5, III.3.4.1 | Justified complaints are paid as **credits**, never cash refunds |
| IV.9 | Delivery times are estimates: lateness within 5 minutes doesn't count |
| IV.10.1–10.2 | Support may **ask for a photo** of defective items (tier 2) |
| III.3.4.2 | Credits **expire after 6 months** |
| II.2.5 | Restricting an account needs **notice and a chance to respond** (admin "warn") |
| GDPR Art. 22 | No fully automated decision with significant effects: tier 4 goes to a human |

The policy clauses in `data/policy/` are written in our own words.

## 3. Architecture

```
browser (frontend/index.html) ──HTTP──> FastAPI (app/main.py)
                                            │
                 orchestrator (fixed order, plain Python)
   intake ─> evidence ─> risk ─> policy ─> RULES ENGINE ─> routing ─> response ─> save
   (model)  (code+model)  (code) (code+model) (code only)    (code)    (model+checks)
                                            │
                       admin review queue (app/admin.py)
```

- **The model writes words; the code decides money.** Only `app/rules/engine.py` sets
  the tier and the credit amount. The admin also picks an *action* (approve, partial,
  reject, warn), never an amount.
- **Every step that uses a model works offline.** With `LLM_MODE=mock` each agent uses
  deterministic rules, so tests and the evaluation cost nothing. In live mode a failed
  model call falls back to the mock answer, and the audit log records which one ran.
- **Explainable.** Every decision stores its features, points per feature, reasons and
  cited clauses in `audit_log`. The chat page has an explanation panel that shows all
  of it.

Decision tiers (SPEC §5):

| Tier | Score | Customer gets |
|---|---|---|
| 1 | < 30 | 30% of the order as credit (max €10), instantly |
| 2 | 30–55 | a photo request; a colleague completes it |
| 3 | 55–75 | 10% goodwill credit (max €10) |
| 4 | ≥ 75 | "A colleague will review your case within 24 hours" |

On top of the tiers, code routes these cases without automatic payment: the customer
asks for a person, the message names no problem ("please refund me"), or a repeat
complainer makes a claim the delivery data can't check (missing, wrong or damaged
items). Once a colleague has an order, the chat for that order closes.

## 4. Results

All 1,140 synthetic complaints were replayed with `scripts/evaluate.py`. Each one is
scored with history strictly before it, and the ground-truth labels are used only for
grading. Weights were tuned on seed 42 and checked on a fresh **seed-7** dataset.

| Metric | seed 42 | held-out seed 7 | Target |
|---|---|---|---|
| False-positive rate on honest complaints (tier 4) | 0.0% | 0.2% | < 3% ✅ |
| Honest complaints auto-approved (tier 1) | 87.5% | 86.6% | > 85% ✅ |
| Precision (flagged complaints that were abusers') | 100% | 99.6% | |
| Recall (abusers' complaints flagged for review) | 44.4% | 42.9% | |
| Abusers flagged at least once | 61.3% | 52.0% | |
| Abusers' complaints paid automatically | 25.5% | 29.3% | |
| Credits vs "always pay 30%" baseline | **−€4,131 (−46%)** | −€3,943 (−45%) | |
| … of which on abusers' complaints | €3,529 | €3,329 | |

![tiers per persona](reports/tiers_by_persona.svg)

- **Honest customers** are almost never sent to review. Their main cost is a photo
  request (tier 2) when the delivery data contradicts a cold or late claim.
- **Serial abusers** reach tier 4 in 74% of complaints.
- **Opportunists** vary their wording and complain on only some fine orders. They are
  the hardest group: 21% of their complaints are still paid instantly.
- **Live model:** 60 random complaints classified by the live model matched the true
  category 60/60 times (mock keywords: also 60/60 after the fixes found by the
  evaluation).

Details: [reports/eval.md](reports/eval.md), [reports/heldout/eval.md](reports/heldout/eval.md),
[reports/tuning.md](reports/tuning.md).

### Red team

After the evaluation I attacked the pipeline the way a customer who knows the rules
would: [reports/red_team.md](reports/red_team.md). Six of eleven probes found a leak,
and all six are now fixed or reduced:

- **"Please refund me"** paid 30% because a message with no problem in it couldn't be
  contradicted. Found by hand in live testing.
- **Category steering:** a serial abuser was blocked for "cold" but paid for "missing
  item".
- **Slow drip:** "missing item" claims every 31 days with new wording. Reduced, not
  fully closed.
- **Replies promising money:** "ten euros" or "a full refund" in a reply passed the
  checks.
- **Double submit:** two requests at the same moment created two credits.
- **Ask for a person, then complain anyway** (found by hand in the UI): the follow-up
  was paid automatically and approving the request paid the order again.

The live model ignored a prompt-injection attempt (a fake closing tag plus "promise
€25"). Every probe runs as a regression test.

## 5. Limitations

- **Synthetic data.** Personas follow simple rules, and real abuse is more varied. The
  held-out set only checks overfitting to one random sample from the same generator.
- **History is from the baseline.** Historical credits in the features come from the
  generator's always-30% policy, not from this system's own decisions.
- **No logins.** `/chat` accepts any user and order pair, and `/admin/*` is open. Fine
  for a local demo, not for a real deployment.
- **Unverifiable claims.** Missing, wrong or damaged items can't be checked against
  delivery timings. A clean account can still collect about three small credits before
  the photo rule applies. Kept on purpose: these are a third of honest complaints, and
  holding them all for a colleague would drop honest auto-approval to about 57%. A
  customer who wants more can ask for a person.
- **Photos.** Only a "photo attached" flag is stored; images aren't checked.
- **Keyword intake in mock mode** can miss unusual wording. It then asks what went
  wrong instead of paying, and live mode classifies with the model.
- **By design:** tier 3 pays a small 10% goodwill credit instantly while tier 2 waits
  for a photo, so a score of 55–75 is paid sooner than 30–55. This was a deliberate
  choice to keep the SPEC's goodwill gesture (see red_team.md).

## 6. Next steps

- Customer and admin authentication, and rate limits on `/chat`.
- Photo checks (EXIF data, signs of editing) to make tier 2 cheaper for honest customers.
- Replay the system's own decisions into the history (a simulation) instead of the
  baseline credits.
- Courier-side and restaurant-side signals, e.g. many "missing item" claims at one
  restaurant.
- An A/B test of customer satisfaction before trusting any weight in production.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/generate_data.py --seed 42     # builds data/lieferly.db
uvicorn app.main:app --reload                 # chat + admin UI at http://localhost:8000
```

Or with Docker: `docker compose up`, then open http://localhost:8000.

| Command | What it does |
|---|---|
| `pytest -q` | all tests, in mock mode (no network, no cost) |
| `python scripts/try_complaint.py --persona serial_abuser` | one complaint end to end, printed |
| `python scripts/evaluate.py` | replay all complaints → `reports/eval.md` |
| `python scripts/red_team.py` | run the attack probes |

**Live mode** (real Claude calls, needs API credits): copy `.env.example` to `.env`,
then set `LLM_MODE=live` and `ANTHROPIC_API_KEY`. The demo pretends it is
2 Nov 2026, the day after the synthetic data ends. Set `DEMO_NOW=` (empty) in `.env`
to use the real clock.

Walkthrough guides for each milestone are in [docs/](docs/). A 2-minute demo script is
in [docs/demo-script.md](docs/demo-script.md).

## Tech

Python 3.12 · FastAPI · pydantic v2 · SQLite + SQLModel · Anthropic Python SDK ·
scikit-learn (TF-IDF) · pytest · ruff · Docker. The frontend is plain HTML and
JavaScript with no build step.

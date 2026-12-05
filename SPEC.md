# SPEC — Refund-Abuse Triage for Food-Delivery Support

**Author:** Rao Talha Shafqat · **Status:** v1 draft · **Type:** Independent portfolio project (not affiliated with Wolt)

---

## 1. Problem

Food-delivery support bots issue goodwill credits when a customer writes things like *"food came cold"*. This is a cheap, fast way to keep customers, but without context it can be exploited. A user can repeat the same claim on orders that arrived on time, with no evidence, and get credits every time.

Most refunds are justified. The goal is **not** to refuse refunds. It is to:
1. Keep instant, friendly compensation for honest customers.
2. Check claims against order data and the user's complaint history.
3. Send suspicious patterns to a human, never auto-punish.

### Policy basis (public Wolt DE Terms, used as the case study)
| Clause | Meaning for this system |
|---|---|
| IV.4.5, III.3.4.1 | Refunds for justified complaints are paid as **credits** |
| IV.9 | Delivery times are **estimates**, so lateness alone ≠ automatic compensation |
| IV.10.1–10.2 | Support **may request photos** for defective items |
| III.3.4.2 | Refund credits **expire after 6 months** |
| II.3.8 | Credits may be **nullified/invoiced on abuse** |
| II.2.5 | Blocking on suspicion of fraud requires **notice + chance to respond** |

Also relevant: GDPR Art. 22 (no fully automated decisions with significant effects, so a human decides any restriction).

## 2. Goals / Non-goals

**Goals**
- Multi-agent pipeline that handles a complaint end to end in a chat UI.
- Explainable risk score with listed reasons.
- Tiered outcomes (see §5), with every decision in an audit log.
- Evaluation on synthetic data: precision, recall, false-positive rate on honest users, € saved.

**Non-goals**
- Real Wolt data, scraping, or testing against the real Wolt bot.
- Wolt branding in the UI (use the fictional brand **"Lieferly"**).
- Image forensics (photo upload is stored and flagged only; v2 idea).
- Auto-banning users.

## 3. Architecture

```
[index.html chat UI] ──HTTP──> FastAPI (/chat, /admin/queue, /admin/audit)
                                   │
                            Orchestrator agent
                 ┌─────────────────┼──────────────────┐
           Evidence agent    History/Risk agent    Policy agent (RAG)
           (order tools)     (feature tools)       (terms clauses)
                 └─────────────────┼──────────────────┘
                       Rules engine (pure Python, NO LLM)
                                   │
                    Tier decision + reasons ──> audit_log
                                   │
                          Response agent (reply text)
                                   │
                       Human review queue (tier 4)
```

**Rule:** LLMs classify, gather evidence and write text. **Only the rules engine decides compensation.**

### 3.1 Agents
| Agent | Input | Tools | Output (pydantic model) |
|---|---|---|---|
| Orchestrator | user message, user_id, order_id | calls other agents | `ComplaintCase` |
| Intake / classifier | message | none | `category ∈ {cold, late, missing_item, wrong_item, damaged, other}`, `claim_summary` |
| Evidence | order_id | `get_order`, `get_delivery_timeline`, `get_weather` | `EvidenceReport` (on_time: bool, minutes_late, prep_to_pickup_min, courier_detour_ratio, photo_provided) |
| History/Risk | user_id, message | `get_complaint_history`, `get_user_stats`, `similarity_to_past_complaints` | `RiskFeatures` |
| Policy | category | `search_policy(query)` over `data/policy/*.md` | relevant clause IDs + short text |
| Response | decision + case | none | customer-facing message (German or English, matching the user) |

Implementation notes (Milestone 2):
- The orchestrator is plain Python with a fixed order (intake → evidence → risk → policy → rules engine → response → save). No model chooses the next step.
- **Which agents use a model:** intake, policy (choosing among retrieved clauses) and response use `MODEL_SMALL` with structured output (`messages.parse` → pydantic). Evidence runs a real tool-use loop in live mode, but only to write a summary for the admin: the `EvidenceReport` numbers the engine uses are always computed by code. Risk uses no model.
- **Fallback:** in live mode, any failed or declined model call falls back to the deterministic mock answer for that agent, so a customer always gets a reply. `audit_log.sources_json` records `mock` / `live` / `fallback` per agent.
- **Reply checks (code):** a reply is replaced by a fixed template if it contains fraud/abuse/Betrug/Missbrauch, names a euro amount different from the engine's credit, or leaves out a paid credit. The Response agent never sees the score, features or reasons.
- **Policy retrieval:** TF-IDF over `data/policy/*.md` (8 Lieferly clauses in our own wording, numbered like §1). The model may only cite retrieved clause ids; the clauses behind the decision itself (credit, expiry, photo, human review) are added by code.
- **One complaint per order:** a repeat complaint gets an "already handled" reply, no new credit and no audit row.
- **Persistence:** each decision saves the complaint (`is_genuine = NULL`), a credit for tier 1/3, one `audit_log` row (intake, evidence, features, score, tier, credit, reasons, clauses, reply, mode, sources) and a `review_queue` row for tier 4, in one transaction.
- **Known limitation:** the intake category influences `claim_contradicted`. A model misclassification (or a message written to steer it) could move a cold/late claim into another category. The message is passed as tagged data and the system prompt says to ignore instructions inside it; measuring this is part of Milestone 4.

Implementation notes (Milestone 3):
- **"I want a person" handoff:** code checks every message for phrases like "human", "real person", "manager", "Mitarbeiter", "mit einem Menschen" (`intake.asks_for_human`); in live mode the model's `wants_human` flag counts too (OR). The full pipeline still runs, so the admin gets the same case file as for tier 4, but nothing is paid automatically and the case goes to `review_queue` with reason `customer_request` (or `customer_request+score` if the score is ≥ 75 too). The flag can only lower an automatic payout, never raise it.
- **Bare request:** if the message holds no complaint (category `other`), no complaint row is saved, so the customer can still complain about that order later. A second bare request while one is open gets the "already handled" reply.
- **Tier-2 photo:** `POST /chat/{case_id}/photo` records the photo and queues the case with reason `photo_received`; a human approves. Code never pays just because a photo arrived (no image checks, §2).
- **Audit:** `audit_log` also stores the customer's message, `routed_to_human` and `engine_credit_eur` (what the engine would have paid); `credit_eur` is what was paid automatically.
- **Admin actions** pay engine-computed amounts only: approve = tier-1 amount, partial = tier-3 amount, reject/warn = €0. The admin never types a euro figure. `warn` sets `user_notified` (II.2.5) and restricts nothing. The decision, note and amount are stored on the `review_queue` row.

Implementation notes (Milestone 4):
- **No problem named:** a message classified as `other` never pays automatically. The first one gets "what went wrong?" (status `needs_details`, no complaint row); a second `other` message on that order goes to the queue as `unclear_claim`. Routing order: asked for a person > tier 4 > no problem named > normal.
- **Unverifiable claims** (`missing_item`, `wrong_item`, `damaged`) can't be contradicted by delivery timings. If the customer made ≥ 1 earlier complaint in 90 days **and** the score is ≥ 15, the engine turns tier 1 into tier 2 (photo first, IV.10.2). Config: `unverifiable_claims` in `config/risk_weights.yaml`.
- **Reply checks** also reject refund promises ("refund", "erstatten"), percentages and amounts written as words.
- **Follow-up after "human please":** while a bare request for a person is open on an order, a complaint on that order is scored but joins the open case (no automatic credit; the queue row now points at the new decision; reply "added to your request"). The admin's approve/partial refuse to pay an order that already received a credit by any path.
- **Chat closes once a colleague has the order:** when an order has a review-queue row (handoff, tier 4, unclear claim, photo received), the chat page disables Send, the text box and the photo box for that order and says a colleague has it. `/demo/users` returns `with_colleague` per order (None, `open`, or the admin's decision), so the lock survives a reload. The server-side rule above stays as the guard for a message that still gets through.
- **One complaint per order** is enforced by a `UNIQUE` index on `complaints.order_id`; a racing duplicate is rolled back and gets the "already received" reply.
- **Weights tuned** on seed 42 and checked on a held-out seed-7 dataset: `claim_contradicted` 30 → 40, `complaint_rate` 10 → 20 (`reports/tuning.md`).

### 3.2 Risk features (computed in Python, not by the LLM)
- `complaints_30d`, `complaints_90d`
- `complaint_rate` = complaints / orders (90d)
- `credit_to_spend_ratio` (90d)
- `same_category_streak` (e.g. "cold" 4× in a row)
- `max_text_similarity` with the user's past complaints (sentence embeddings; fall back to TF-IDF cosine)
- `claim_contradicted` = category is cold/late AND evidence says on time + normal prep-to-pickup + no detour
- `account_age_days`, `shared_device_or_payment_with_flagged` (synthetic graph signal)
- `cohort_zscore` of complaint_rate compared with users who have a similar order count

### 3.3 Rules engine
- Weighted score 0–100 from the features, with weights in `config/risk_weights.yaml`.
- Returns `score`, `tier`, `reasons: list[str]` (human-readable, e.g. "4th 'cold' claim in 30 days; order delivered 3 min early").
- Fully unit-tested and deterministic.

## 4. Data (synthetic)
`scripts/generate_data.py` (Faker, fixed seed) → SQLite `data/lieferly.db`

Tables: `users`, `orders`, `delivery_events`, `complaints`, `credits`, `devices`, `audit_log`, `review_queue`.

Population (~500 users, ~8,000 orders, 6 months):
| Persona | Share | Behavior |
|---|---|---|
| Honest-rare | 70% | complains only on genuinely bad orders |
| Honest-unlucky | 15% | many real bad orders (long distances, bad weather), so complaints are justified |
| Opportunist | 8% | complains on ~30% of fine orders, varied wording |
| Serial abuser | 5% | same phrasing, on-time orders, high credit ratio |
| Ring | 2% | several accounts sharing devices/payment |

Ground-truth label `is_abuser` is used **only** for evaluation.

Implementation notes (Milestone 1):
- Weather (`clear|rain|snow`) is a column on `orders`; `get_weather` reads it. Bad weather raises the chance of a genuinely bad order.
- `orders.problem`, `complaints.is_genuine`, `users.persona` and `users.is_abuser` are eval-only ground truth; the decision path never reads them.
- Historical credits follow the "always credit 30%, cap €10" baseline.
- Features only use history strictly before the complaint time (no look-ahead).
- `prep_to_pickup_min` = minutes the ready food waited for the courier. A cold/late claim is *contradicted* when delivery was within 5 min of the ETA, the wait was ≤ 10 min and the detour ratio ≤ 1.3 (thresholds in `config/risk_weights.yaml`).
- `shared_device_or_payment_with_flagged`: a linked account is "flagged" by behaviour (≥ 3 complaints and ≥ 30% complaint rate in 90 days), never by the ground-truth label.

## 5. Decision tiers
| Tier | Score | Action | Customer sees |
|---|---|---|---|
| 1 Auto-approve | < 30 | Credit up to 30% of order (cap €10), expiry +6 months | Instant apology + credit |
| 2 Verify | 30–55 | Ask for a photo (IV.10.2); credit after upload | Polite photo request |
| 3 Partial | 55–75 | Smaller credit (10%) + note | Goodwill gesture |
| 4 Human review | ≥ 75 | No auto credit; add to review queue with reasons | "A colleague will review this within 24h" |
| Handoff | any | Customer asked for a person: no auto credit, review queue (reason `customer_request`); the engine's tier is kept for the admin | "I've passed your request to a colleague" |

Credit amounts: tier 1 = 30% of the order, tier 3 = 10%, both capped at €10; tiers 2 and 4 issue €0 at decision time (tier 2 pays after a photo, tier 4 after a human). Score bands are lower-bound inclusive (30 → tier 2, 55 → tier 3, 75 → tier 4).

The customer **never** sees the words fraud/abuse. Restricting an account is a human-only action in the admin view, and it logs that the user was notified with a chance to respond (II.2.5).

## 6. API
- `POST /chat` `{user_id, order_id, message, photo?}` → `{reply, tier, case_id, status, explain?}` (`status`: decided | handed_off | duplicate; `explain` only when `DEMO_MODE=true`)
- `POST /chat/{case_id}/photo` → the photo a tier-2 reply asked for; queues the case
- `GET /admin/queue?status=open|all|…` → queued cases with the full case file (message, evidence, features, score, reasons, clauses, customer stats, complaint history, what each action would pay)
- `POST /admin/queue/{case_id}` `{action: approve|partial|reject|warn, note}`
- `GET /admin/audit?user_id=` → decision history
- `GET /metrics` → live counts (tiers, handoffs, credits); eval summary added in Milestone 4
- `GET /info` (mode, demo settings) and `GET /demo/users` (demo picker; reads the eval-only persona label, demo only; each order has `has_complaint` and `with_colleague`)
- No authentication: local demo only (see §12).

## 7. Frontend (single `frontend/index.html`, plain JS)
- Left panel: user and order picker (demo users from each persona).
- Center: chat. The message box locks for an order a colleague has (§3.1 notes).
- Right "Explainability" panel (demo mode toggle): category, evidence, features, score, tier, reasons, and policy clauses cited.
- `/admin` tab: review queue table with approve/reject buttons.

## 8. Evaluation
`scripts/evaluate.py` replays all synthetic complaints through the pipeline (rules-engine path, LLM optional) and outputs:
- Confusion matrix (abuser vs honest), precision, recall, **FPR on honest users (target < 3%)**
- Share of honest complaints auto-approved (target > 85%)
- € credits issued compared with a baseline of "always credit 30%"
- Results written to `reports/eval.md` with a chart

Implementation notes (Milestone 4):
- `scripts/evaluate.py` replays every complaint in time order with the same functions as the chat path (mock intake, evidence, features as of the complaint time, engine, routing), with no database writes or model calls. "Flagged" = tier 4. Labels are read only here.
- Reported per complaint (confusion matrix, precision, recall, FPR on honest complaints) and per customer (ever flagged), per persona, and in € vs the always-30% baseline. `--seed N` evaluates a fresh in-memory dataset; `--config` tries other weights; `--live-sample N` measures live intake accuracy.
- `scripts/red_team.py` probes for money leaks (`reports/red_team.md`); `tests/test_red_team.py` keeps them closed.
- Charts are plain SVG written by the script (no plotting dependency).

## 9. Tech & config
Python 3.12 · FastAPI · pydantic v2 · SQLite + SQLModel · Anthropic Python SDK (Messages API; the Claude Agent SDK is not needed for a fixed pipeline) · sentence-transformers (optional) · scikit-learn · pytest · ruff · Docker.

LLM settings:
- `LLM_MODE=mock|live` (mock = deterministic stub so dev and tests cost €0).
- Models: a small Haiku-class model for intake/response, a larger model only if needed. Model names come from env vars (defaults: `MODEL_SMALL=claude-haiku-5-5`, `MODEL_LARGE=claude-opus-5-5`).
- Web demo: `DEMO_NOW` (default 2026-11-02T12:00Z, the day after the data ends; empty = real clock) and `DEMO_MODE` (default true: `/chat` returns the explainability data).
- `ANTHROPIC_API_KEY` from `.env` (never committed). Note: the Claude Pro plan does not include API usage; live mode needs separate API credits.

## 10. Milestones
| Week | Deliverable |
|---|---|
| 1 | Repo skeleton, data generator, DB, feature functions, rules engine + tests |
| 2 | Agents + tools (mock mode first, then live), orchestrator, audit log |
| 3 | FastAPI endpoints, index.html chat, explainability panel, admin queue |
| 4 | Evaluation script + report, README case study, Dockerfile, 2-min demo video |

## 11. Definition of done
- `docker compose up` → working demo at localhost:8000 (Dockerfile + docker-compose.yml; the database is built on first start)
- `pytest` green; rules engine ≥ 90% coverage
- `reports/eval.md` with real numbers
- README: problem → policy → architecture → results → limitations → next steps

## 12. Limitations / v2 ideas
- Synthetic data might not match real abuse patterns.
- Historical credits in the features come from the generator's always-30% baseline, not from this system's own decisions.
- Tier 3 pays 10% instantly while tier 2 waits for a photo, so a more suspicious score is paid sooner (kept on purpose as the goodwill gesture of §5; decided after the red team, `reports/red_team.md`).
- A clean account can still collect about three small credits for unverifiable claims before the photo rule applies. **Decided (5 Dec 2026): kept.** A third of honest complaints are missing, wrong or damaged items; holding all of them for a colleague would drop honest auto-approval from ~87% to ~57%, below the 85% target. A customer unhappy with the instant credit can ask for a person.
- The admin endpoints have no login (local demo). A real deployment needs authentication and roles.
- Handoff phrases are keyword-based; a false match only sends the case to a person (no payout), a miss in mock mode means the normal pipeline answers. Someone could also use "human please" to fill the queue; rate limits are out of scope.
- Photo authenticity check (EXIF, AI-edit detection).
- Courier-side and restaurant-side abuse.
- Online learning of weights; A/B test the effect on customer satisfaction.

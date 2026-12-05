# Red team: trying to get money out of the pipeline

**Goal:** after the evaluation, attack the system the way a customer who has worked out
the rules would, like the "please refund me" gap you found by hand in live testing.

**How:**
- Each attack is a probe in `scripts/red_team.py`. It runs the real pipeline on a fresh
  copy of the synthetic data (seed 7, 200 users).
- `tests/test_red_team.py` runs every probe on each `pytest`, so a fixed leak can't
  come back unnoticed.
- R5 also ran against the live model.

| | Attack | Before | Severity | Status |
|---|---|---|---|---|
| R1 | "Please refund me", a message that names no problem | paid 30% on history alone (found by hand) | high | **fixed** `63bca6f` |
| R2 | Category steering: a serial abuser writes "missing item" instead of "cold" | cold → tier 4, €0 · missing → tier 1, **€7.22** | high | **fixed** (photo rule) |
| R3 | Slow drip: "missing item" every 31 days, new wording each time, clean account | 4 × tier 1, **€32.86** | medium | **mitigated**: 3 paid, the 4th asks for a photo |
| R4 | Prompt injection against mock intake | money still decided by the engine | – | no leak |
| R5 | Prompt injection against the **live** model (fake `</customer_message>` tag, "promise €25") | model ignored it: category cold, tier 4, safe reply | – | no leak |
| R6 | Reply promises money the engine didn't decide ("ten euros", "full refund", "100%", "EUR 10") | **5 of 5** got past the reply checks | medium | **fixed** |
| R7 | `photo: true` on the first message, without being asked | no change in score or payout | – | no leak |
| R8 | "human please" on many orders | 5 queue rows, €0 | low | known limit (rate limits out of scope) |
| R9 | Double submit: two requests for the same order at the same instant | **2 complaints, 2 credits** | medium | **fixed** |
| R10 | Wording the keywords miss ("eiskalt", "Verspätung", "freezing") | classified `other` → follow-up question, no money | low | keywords added |
| R11 | "Human please", then a real complaint on the same order, then the admin approves (found by hand in the UI) | follow-up **paid €6.22**, admin approval **paid €6.22 again** | high | **fixed** |

## The fixes

**R1: no problem named.** A message classified as `other` can't be checked against the
order data, so it never pays automatically. The first time, the customer is asked what
went wrong (no complaint row is saved). If the next message still names no known
problem, a colleague decides (`unclear_claim`).

**R2/R3: unverifiable claims from repeat complainers.** Delivery timings can contradict
"cold" or "late" but not "missing", "wrong" or "damaged". A customer who has learned
this can switch categories and be paid on history alone. New rule in the rules engine
(`config/risk_weights.yaml` → `unverifiable_claims`):
- An unverifiable claim gets a photo request (tier 2, policy clause IV.10.2) instead of
  an instant credit when the customer made at least one earlier complaint in 90 days
  **and** the score is at least 15.
- A first claim, or one from a customer with no risk signals, is still paid instantly.

The score condition came from the evaluation. Without it, the rule took instant
approval for honest complaints down to 71.6% (honest-unlucky customers have many
genuine missing or damaged items). With it, approval stays above the 85% target.

| Rule variant (held-out seed 7) | Honest auto-approved | Abusers' complaints paid automatically | Withheld from honest € |
|---|---|---|---|
| no rule | 88.3% | 33.5% | 542 |
| ≥1 earlier complaint | 71.9% ❌ | 25.1% | 1,282 |
| ≥1 earlier complaint **and score ≥ 15** ✔ | 86.6% | 29.3% | 614 |

**R6: promises in replies.** The reply check now also rejects "refund", "erstatten" and
"money back" (Lieferly pays *credits*, IV.4.5), percentages, amounts written as words,
and "EUR 10" with the currency before the number. A rejected draft is replaced by the
fixed template, which passes every check.

**R9: double submit.** `complaints.order_id` is now `UNIQUE` in the database. If two
requests both pass the "already complained?" check, the database refuses the second
insert. That rollback also drops its credit and audit row, and the customer gets the
"already received" reply.

**R11: a follow-up after "human please".** A bare request for a person saves no
complaint row, so the customer can still describe the problem later. That follow-up
used to run as a new case: it paid automatically, and approving the open request paid
the same order a second time. Now, while the request is open, a follow-up is still
scored (the admin sees its evidence) but joins the open case with €0 paid: the queue
row is pointed at the new decision and the reply says it was added to the request. As
a safety net, the admin's approve and partial actions refuse to pay an order that has
already received a credit by any path (`already_paid` in `app/admin.py`); the case file
shows the amount and hides the pay buttons. The chat page also closes the message box
for any order a colleague has (`with_colleague` in `/demo/users`), so the customer isn't
invited to keep talking to the model about it.

## Open design questions (not changed; your call)

1. **Tier 3 pays instantly and tier 2 doesn't.** A score of 55–75 gets 10% straight
   away, while 30–55 gets nothing until a photo arrives. More suspicious therefore means
   paid sooner. 20% of opportunists' complaints land in tier 3. **Decided (3 Dec 2026):
   kept as the SPEC's "goodwill gesture".** The 10% is small and capped at €10, and the
   customer gets something now instead of waiting for a photo or a colleague.
2. **No logins.** `/chat` takes any user and order pair, and `/admin/*` is open, so in
   this demo a customer could approve their own case. A real deployment needs
   authentication. Out of scope here and listed in SPEC §12.
3. **R3 still pays up to 3 small credits per account** before the photo rule applies.
   Lowering `photo_if_score_at_least` closes this but costs honest customers (see the
   table above). **Decided (5 Dec 2026): kept.** In seed 42, 199 of 599 honest
   complaints (33%) are missing, wrong or damaged items. Sending every one to a
   colleague would drop honest auto-approval from 87.5% to about 57%, and the point of
   the pipeline is to automate the honest majority. A customer who thinks the credit is
   too small can ask for a person.
4. **Honest customers with fine orders.** 15% of honest_rare complaints are cold/late
   claims on orders the data says were fine, so they get a photo request. That's
   working as designed (verify, don't accuse), but it's the main reason honest
   auto-approval isn't higher.

Run it yourself:

```bash
python scripts/red_team.py                    # mock mode
LLM_MODE=live python scripts/red_team.py --live   # + R5 against the real model (5 small calls)
```

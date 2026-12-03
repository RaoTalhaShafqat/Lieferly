# Weight tuning (Milestone 4)

**Goal:** catch more abusers' complaints (recall) while keeping the honest targets:
false-positive rate < 3%, honest auto-approval > 85%, almost no honest customer
ever flagged.

**Method:**
- Features don't depend on weights. They are computed once per complaint, and only
  the rules engine is re-run for each weight set.
- Weights were explored on the **seed-42** data (the "train" set).
- Every candidate was then scored on a **fresh seed-7 dataset** that the exploration
  never looked at (the "test" set). The decision is based on the test column.
- Tier thresholds (30 / 55 / 75) and credit rules stay as in SPEC §5.

A grid search over five weights simply chose the highest value for every weight. Raising
all weights is the same as lowering the thresholds, which fits this synthetic data
and nothing else. So I compared a few small, explainable changes instead:

| Weights changed | Set | FPR honest | Honest auto-approved | Recall | Precision | Honest customers ever flagged | Abusers ever flagged | Saved € |
|---|---|---|---|---|---|---|---|---|
| none (v1) | train | 0.0% | 90.6% | 27.0% | 100% | 0.0% | 40.0% | 3,566.74 |
| | **test** | 0.0% | 88.6% | 29.3% | 100% | 0.0% | 40.0% | 3,575.02 |
| A: contradicted 30→40 | train | 0.0% | 90.6% | 36.6% | 100% | 0.0% | 50.7% | 3,594.05 |
| | **test** | 0.0% | 88.6% | 37.2% | 100% | 0.0% | 49.3% | 3,538.62 |
| **B: A + complaint_rate 10→20** ✔ | train | 0.0% | 89.8% | 44.4% | 100% | 0.0% | 61.3% | 3,881.93 |
| | **test** | 0.2% | 88.3% | 42.9% | 99.6% | 0.4% | 52.0% | 3,702.59 |
| C: B + streak 15→20 + similarity 15→20 | train | 0.0% | 89.1% | 46.6% | 100% | 0.0% | 62.7% | 3,957.77 |
| | **test** | 0.2% | 87.9% | 47.7% | 99.6% | 0.4% | 53.3% | 3,785.10 |

**Chosen: B.**
- **`claim_contradicted` 30 → 40.** This is the strongest signal we have, because it
  comes from order data, not from the customer's history. On its own it still only
  reaches tier 2 (a photo request), never human review.
- **`complaint_rate` 10 → 20.** Complaining on a large share of orders is the main
  sign of an opportunist. Honest-unlucky customers complain often too, but their
  claims are *not* contradicted, so they stay in tier 1 (88–89% of them).

C gains about 5 more points of recall on the test set but withholds more money from
honest customers at decision time. Its extra changes also reward repeated wording,
which a careful abuser can easily vary (see `red_team.md`). B is the more cautious step.

**Caveat:** both sets come from the same generator, so "test" checks overfitting to
one random sample, not to real-world behaviour. Real data would need its own
evaluation before any weight is trusted.

Reproduce with:

```bash
python scripts/evaluate.py                       # seed-42 data -> reports/
python scripts/evaluate.py --seed 7 --out reports/heldout
git show 97bf503:config/risk_weights.yaml > /tmp/v1.yaml
python scripts/evaluate.py --seed 7 --config /tmp/v1.yaml --out /tmp/v1   # old weights
```

## After the red team

The red-team fixes (`red_team.md`) added a rule for unverifiable claims. That rule moved
the final numbers (held-out seed 7):

| | FPR honest | Honest auto-approved | Recall | Abusers' complaints paid automatically | Saved € |
|---|---|---|---|---|---|
| weights B only | 0.2% | 88.3% | 42.9% | 33.5% | 3,702.59 |
| weights B + photo rule (final) | 0.2% | 86.6% | 42.9% | 29.3% | 3,943.42 |

Recall doesn't change because the rule only turns tier 1 into tier 2 (a photo request).
It never flags anyone for human review. The current numbers are in `eval.md` and
`heldout/eval.md`.

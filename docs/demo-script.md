# 2-minute demo video: shot list

**Setup before recording:**

```bash
python scripts/generate_data.py --seed 42     # a clean database
uvicorn app.main:app                          # mock mode is fine; live mode looks the same
```

Then:
- Open http://localhost:8000 in a browser window about 1400 px wide.
- Turn on the explanation panel (top right).
- Have `reports/eval.md` open in a second tab (on GitHub it shows the charts).
- In mock mode replies arrive instantly; in live mode the typing dots show for a few
  seconds. Both work.

| Time | Screen | Say (roughly) |
|---|---|---|
| 0:00–0:12 | Chat page, nothing selected | "Delivery support bots often pay a credit for every 'my food was cold'. Lieferly checks the claim against the order data and history first. The model writes the words; a rules engine decides the money." |
| 0:12–0:32 | Persona **honest_unlucky** → first customer (user 3) → order **#48** → chip "My food arrived cold." → Send | "An honest customer whose order really was 9 minutes late. Tier 1: instant credit, 30% of the order (capped at €10). On the right you see why: score 9, far below 30." Point at the score bar and reasons. |
| 0:32–0:55 | Persona **serial_abuser** → first customer (user 31) → order **#561** → type "Order was very late again! Refund please." → Send | "Same kind of message from a serial complainer. The order was actually on time, it's their 8th late claim in a row, and the wording matches earlier complaints. Score 100, tier 4. The customer only hears that a colleague will review it, and nobody is accused." |
| 0:55–1:10 | Persona **opportunist** → third customer (user 52) → order **#884** → "Please refund me" → Send | "This was a real hole I found in live testing: a refund request that names no problem used to pay 30%. Now it asks what went wrong." |
| 1:10–1:20 | Another honest_rare order → chip "Can I talk to a human, please?" | "Asking for a person always works: the case goes to a colleague with the full file, and nothing is paid automatically." |
| 1:20–1:40 | **Admin** tab → click the serial abuser's row → show the case file → back to the "human please" row → **Approve** | "The admin sees everything: evidence, history, reasons, policy clauses. The buttons show the amount, but it's computed by the engine, so the admin can't type a wrong number." |
| 1:40–1:55 | `reports/eval.md` tab: targets table and the persona chart | "Replaying all 1,140 synthetic complaints: 0% of honest complaints flagged, 87% paid instantly, credits down 46% compared with always paying, and the weights were checked on a held-out dataset." |
| 1:55–2:00 | `reports/red_team.md` table | "Then I attacked it myself. Six leaks found, all fixed or reduced, and every attack is now a test." |

**Tips:**
- Record at 1080p and zoom the browser to 110%.
- If you run in live mode, record the chat parts twice and keep the faster take.
- Don't show `.env` or any terminal with the API key.

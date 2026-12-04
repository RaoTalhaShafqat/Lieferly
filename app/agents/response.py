"""Response agent: write the reply the customer sees.

It only gets what the customer may know: the category, the action, the credit
amount and expiry. It never sees the risk score, features or reasons, so it
can't leak them.

Two checks in code run on every reply, live or mock (CLAUDE.md hard rules 1+3):
- no "fraud"/"abuse" (or German equivalents) anywhere in the text;
- every euro amount in the text equals the credit the engine decided, and a
  paid credit is actually mentioned.
If a reply fails a check it is thrown away and a safe template is used.
"""

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel

from app.llm import LLM, Answer

Language = Literal["de", "en"]

# Reply kinds besides the engine's tiers 1-4. They share the `tier` field so
# one template table covers every reply the customer can get.
DUPLICATE = 0  # this order already has a complaint
HANDOFF = 5  # the customer asked for a person
PHOTO_RECEIVED = 6  # a tier-2 customer sent the requested photo
CLARIFY = 7  # the message names no problem: ask what went wrong
ADDED_TO_CASE = 8  # a follow-up joined the customer's open request for a person


class ResponseContext(BaseModel):
    language: Language
    category: str
    claim_summary: str
    tier: int  # 1..4 from the engine, or DUPLICATE / HANDOFF / PHOTO_RECEIVED
    credit_eur: float
    credit_expires_on: date | None


class ReplyDraft(BaseModel):
    reply: str


class ResponseResult(BaseModel):
    reply: str
    guard: str | None = None  # which check rejected the model's draft, if any


SYSTEM = """You write replies for Lieferly's food-delivery customer support chat.
Write a short, warm reply (2-4 sentences) in the customer's language.
In German, address the customer informally with "du", as Lieferly always does.
Follow the decision you are given exactly:
- tier 1: apologise and confirm the credit amount and its expiry date
- tier 2: apologise and ask for a photo of the order so the complaint can be completed
- tier 3: apologise and offer the stated goodwill credit and its expiry date
- tier 4: apologise and say a colleague will review the case within 24 hours
- tier 0: say the complaint about this order was already received and is being handled
- tier 5: the customer asked for a person: say their request was passed to a colleague
  who will get back to them within 24 hours (do not try to solve the issue yourself)
- tier 6: thank them for the photo and say a colleague will check it within 24 hours
- tier 7: the message does not say what went wrong: ask them politely to describe the
  problem with the order (for example cold, late, missing, wrong or damaged items);
  do not promise any refund or credit
- tier 8: the customer already asked for a person: thank them and say this message was
  added to their request and a colleague will get back to them within 24 hours
Mention no money amount other than the one given. Never promise anything not
listed. Never accuse the customer and never use the words fraud or abuse."""

MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August",
             "September", "October", "November", "December"]  # fmt: skip

# Words a customer must never see. Prefix match, so "abusive"/"Betrugsfall" count too.
FORBIDDEN = re.compile(r"\b(fraud|abus|betrug|betrüg|missbrauch)", re.IGNORECASE)
# Euro amounts like "€6.00", "€ 6", "6,00 €", "6 EUR", "6 Euro", "EUR 6".
AMOUNT = re.compile(
    r"€\s*(\d+(?:[.,]\d{1,2})?)|(\d+(?:[.,]\d{1,2})?)\s*(?:€|eur\b|euro)"
    r"|\beur(?:o|os)?\s*(\d+(?:[.,]\d{1,2})?)",
    re.IGNORECASE,
)
# Promises of money that the amount check can't compare (red team R6): refunds
# (Lieferly pays credits, IV.4.5), percentages, and amounts written as words.
NUMBER_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|"
    "ein|eins|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn|elf|zwölf|fünfzehn|zwanzig"
)
PROMISE = re.compile(
    r"refund|reimburs|money back|erstatt|geld zurück|\d+\s*%|percent|prozent"
    rf"|\b(?:{NUMBER_WORDS})\s+(?:euro|eur)s?\b",  # s?: "ten euros"
    re.IGNORECASE,
)


def money(amount: float, lang: Language) -> str:
    return f"{amount:.2f} €".replace(".", ",") if lang == "de" else f"€{amount:.2f}"


def day(d: date, lang: Language) -> str:
    return d.strftime("%d.%m.%Y") if lang == "de" else f"{d.day} {MONTHS_EN[d.month - 1]} {d.year}"


# Safe, fixed replies (mock mode and fallback). Tier 0 = complaint already handled.
TEMPLATES: dict[str, dict[int, str]] = {
    "en": {
        0: "We've already received your complaint about this order and are working on it.",
        1: "We're sorry about this. We've added {amount} in credit to your account, "
        "valid until {until}.",
        2: "We're sorry about this. Could you send us a photo of the order? "
        "We'll complete your complaint as soon as we have it.",
        3: "We're sorry about this. As a goodwill gesture we've added {amount} in credit, "
        "valid until {until}.",
        4: "We're sorry about this. A colleague will review your case within 24 hours "
        "and get back to you.",
        5: "Of course. I've passed your request to a colleague, who will get back to you "
        "within 24 hours.",
        6: "Thank you for the photo. A colleague will check it and complete your complaint "
        "within 24 hours.",
        7: "We're sorry something went wrong. Could you tell us what the problem with your "
        "order was, for example cold, late, missing, wrong or damaged items?",
        8: "Thanks for the details. I've added them to your request, and a colleague will "
        "get back to you within 24 hours.",
    },
    "de": {
        0: "Wir haben deine Reklamation zu dieser Bestellung bereits erhalten "
        "und kümmern uns darum.",
        1: "Das tut uns leid. Wir haben dir {amount} Guthaben gutgeschrieben, gültig bis {until}.",
        2: "Das tut uns leid. Kannst du uns bitte ein Foto der Bestellung schicken? "
        "Dann schließen wir deine Reklamation ab.",
        3: "Das tut uns leid. Als Geste des guten Willens schreiben wir dir {amount} "
        "Guthaben gut, gültig bis {until}.",
        4: "Das tut uns leid. Eine Kollegin oder ein Kollege prüft deinen Fall innerhalb "
        "von 24 Stunden und meldet sich bei dir.",
        5: "Natürlich. Ich habe deine Anfrage an eine Kollegin oder einen Kollegen "
        "weitergegeben, die oder der sich innerhalb von 24 Stunden bei dir meldet.",
        6: "Danke für das Foto. Eine Kollegin oder ein Kollege prüft es und schließt deine "
        "Reklamation innerhalb von 24 Stunden ab.",
        7: "Das tut uns leid. Kannst du uns sagen, was mit deiner Bestellung nicht gestimmt "
        "hat, zum Beispiel kalt, zu spät, etwas fehlte, falsch oder beschädigt?",
        8: "Danke für die Details. Ich habe sie zu deiner Anfrage hinzugefügt, und eine "
        "Kollegin oder ein Kollege meldet sich innerhalb von 24 Stunden bei dir.",
    },
}


def template_reply(ctx: ResponseContext) -> str:
    until = day(ctx.credit_expires_on, ctx.language) if ctx.credit_expires_on else ""
    return TEMPLATES[ctx.language][ctx.tier].format(
        amount=money(ctx.credit_eur, ctx.language), until=until
    )


def amounts_in(text: str) -> list[float]:
    """All euro amounts written in the text, as numbers."""
    found = []
    for m in AMOUNT.finditer(text):
        raw = m.group(1) or m.group(2) or m.group(3)
        found.append(float(raw.replace(",", ".")))
    return found


def check_reply(reply: str, ctx: ResponseContext) -> str | None:
    """None if the reply is safe, otherwise the name of the failed check.

    This is a safety check on the model's text, not data extraction: the
    numbers we compare against come from the rules engine.
    """
    if not reply.strip():
        return "empty_reply"
    if FORBIDDEN.search(reply):
        return "forbidden_word"
    if PROMISE.search(reply):
        return "money_promise"
    amounts = amounts_in(reply)
    if any(abs(a - ctx.credit_eur) > 0.005 for a in amounts):
        return "wrong_amount"
    if ctx.credit_eur > 0 and not amounts:
        return "missing_amount"
    return None


def run_response(llm: LLM, ctx: ResponseContext) -> Answer[ResponseResult]:
    credit = money(ctx.credit_eur, ctx.language) if ctx.credit_eur else "none"
    until = day(ctx.credit_expires_on, ctx.language) if ctx.credit_expires_on else "-"
    decision = (
        f"tier: {ctx.tier}\ncredit: {credit}\ncredit valid until: {until}\n"
        f"language: {ctx.language}\ncategory: {ctx.category}\ncomplaint: {ctx.claim_summary}"
    )
    answer = llm.parse(
        system=SYSTEM,
        prompt=f"Decision:\n{decision}",
        output=ReplyDraft,
        mock=lambda: ReplyDraft(reply=template_reply(ctx)),
        effort="low",
    )
    reply = answer.value.reply.strip()
    guard = check_reply(reply, ctx)
    if guard:
        reply = template_reply(ctx)  # the template always passes the checks
    return Answer(
        value=ResponseResult(reply=reply, guard=guard),
        source=answer.source,
        model=answer.model,
        note=answer.note,
    )

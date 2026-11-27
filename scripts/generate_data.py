"""Generate the synthetic Lieferly dataset (SPEC §4) into SQLite.

    python scripts/generate_data.py --seed 42            # -> data/lieferly.db
    python scripts/generate_data.py --seed 1 --users 100 --db /tmp/small.db

How it works:
1. Create users with a persona (honest_rare, honest_unlucky, opportunist,
   serial_abuser, ring).
2. For each order, first decide whether something *really* went wrong
   (late, food waited for pickup, courier detour, missing/wrong/damaged item),
   then build a delivery timeline consistent with that.
3. Each persona then decides whether to complain. Honest users mostly complain
   about bad orders; abusers also complain about fine ones.
4. Credits follow the old "always credit 30%" baseline, so abusers build up a
   high credit-to-spend ratio.

Everything random comes from one `random.Random(seed)` (and a seeded Faker),
so the same seed always gives the same database.
All data is fictional. Emails use the reserved example.com domain.
"""

import argparse
import random
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

# Allow `python scripts/generate_data.py` from the repo root to import `app`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faker import Faker  # noqa: E402
from sqlalchemy import Engine  # noqa: E402
from sqlmodel import Session  # noqa: E402

from app.db import create_tables, get_engine  # noqa: E402
from app.models import (  # noqa: E402
    Category,
    Complaint,
    Credit,
    DeliveryEvent,
    Device,
    Order,
    Persona,
    User,
)

# Fixed time window (not "now") so output never depends on when you run it.
# Timezone-aware UTC: SQLModel stores datetimes as UTC and rejects naive ones.
END = datetime(2026, 11, 1, tzinfo=UTC)
START = END - timedelta(days=182)

PERSONA_SHARES = {
    Persona.HONEST_RARE: 0.70,
    Persona.HONEST_UNLUCKY: 0.15,
    Persona.OPPORTUNIST: 0.08,
    Persona.SERIAL_ABUSER: 0.05,
    Persona.RING: 0.02,
}
ABUSER_PERSONAS = {Persona.OPPORTUNIST, Persona.SERIAL_ABUSER, Persona.RING}
RING_SIZE = 5
FAMILY_SHARED_DEVICE_PAIRS = 0.02  # share of users in honest households sharing a tablet

# (min, max) orders per user over the 6 months, per persona. ~8k for 500 users.
ORDERS_PER_USER = {
    Persona.HONEST_RARE: (3, 30),
    Persona.HONEST_UNLUCKY: (8, 30),
    Persona.OPPORTUNIST: (8, 25),
    Persona.SERIAL_ABUSER: (10, 25),
    Persona.RING: (5, 15),
}

# Probability that an order genuinely goes wrong.
P_BAD_ORDER = {"base": 0.06, "unlucky": 0.22, "bad_weather_bonus": 0.08}
PROBLEMS = ["late", "slow_pickup", "detour", "missing_item", "wrong_item", "damaged"]
PROBLEM_WEIGHTS = [0.30, 0.20, 0.10, 0.20, 0.10, 0.10]

# Which complaint category a real problem leads to.
PROBLEM_TO_CATEGORY = {
    "late": [Category.LATE],
    "slow_pickup": [Category.COLD],
    "detour": [Category.LATE, Category.COLD],
    "missing_item": [Category.MISSING_ITEM],
    "wrong_item": [Category.WRONG_ITEM],
    "damaged": [Category.DAMAGED],
}

# How likely each persona complains: (on a bad order, on a fine order).
P_COMPLAIN = {
    Persona.HONEST_RARE: (0.60, 0.01),
    Persona.HONEST_UNLUCKY: (0.70, 0.01),
    Persona.OPPORTUNIST: (0.80, 0.30),
    Persona.SERIAL_ABUSER: (0.90, 0.55),
    Persona.RING: (0.90, 0.45),
}

BASELINE_CREDIT_PCT = 0.30
BASELINE_CREDIT_CAP = 10.0
CREDIT_EXPIRY_DAYS = 182

RESTAURANTS = [
    "Pizzeria Napoli",
    "Curry Haus",
    "Sushi Kaiten",
    "Burger Brothers",
    "Falafel Eck",
    "Pho Saigon",
    "Taverna Kreta",
    "Green Bowl",
    "Döner König",
    "Ramen Ya",
    "Taqueria Sol",
    "Schnitzel Stube",
    "Thai Orchid",
    "Bagel Corner",
    "Dim Sum Garden",
]

# --------------------------------------------------------------------------
# Complaint text. Honest users get freshly combined sentences (varied wording);
# abusers pick one script and reuse it (high text similarity).
# --------------------------------------------------------------------------

OPENERS = {
    "en": ["Hi,", "Hello,", "Hey there,", "Hi team,", "Good evening,", ""],
    "de": ["Hallo,", "Guten Abend,", "Hi,", "Hallo zusammen,", "Moin,", ""],
}
BODIES = {
    "en": {
        Category.COLD: [
            "my {dish} was cold when it arrived",
            "the food was lukewarm at best",
            "everything arrived cold, the {dish} was not edible like this",
            "the {dish} had clearly been sitting somewhere for a while, it was cold",
        ],
        Category.LATE: [
            "the order came much later than the estimate",
            "I waited forever for my {dish}",
            "delivery took way longer than shown in the app",
            "the courier arrived very late",
        ],
        Category.MISSING_ITEM: [
            "the {dish} was missing from my bag",
            "one item was not in the delivery",
            "I paid for a {dish} but it wasn't there",
        ],
        Category.WRONG_ITEM: [
            "I got someone else's order instead of my {dish}",
            "the {dish} was the wrong one",
            "this is not what I ordered",
        ],
        Category.DAMAGED: [
            "the bag was soaked and the {dish} spilled everywhere",
            "the box was crushed and the {dish} was ruined",
            "the sauce leaked all over the order",
        ],
        Category.OTHER: ["something was off with the order", "I'm not happy with this order"],
    },
    "de": {
        Category.COLD: [
            "mein {dish} war kalt, als es ankam",
            "das Essen war höchstens lauwarm",
            "alles kam kalt an, das {dish} war so nicht essbar",
            "das {dish} lag offensichtlich irgendwo herum, es war kalt",
        ],
        Category.LATE: [
            "die Bestellung kam viel später als angezeigt",
            "ich habe ewig auf mein {dish} gewartet",
            "die Lieferung hat deutlich länger gedauert als in der App stand",
            "der Kurier kam sehr spät",
        ],
        Category.MISSING_ITEM: [
            "das {dish} fehlte in der Tüte",
            "ein Artikel war nicht in der Lieferung",
            "ich habe ein {dish} bezahlt, aber es war nicht dabei",
        ],
        Category.WRONG_ITEM: [
            "ich habe eine fremde Bestellung statt meinem {dish} bekommen",
            "das {dish} war das falsche",
            "das habe ich nicht bestellt",
        ],
        Category.DAMAGED: [
            "die Tüte war durchnässt und das {dish} ausgelaufen",
            "die Box war zerdrückt und das {dish} kaputt",
            "die Soße ist über die ganze Bestellung gelaufen",
        ],
        Category.OTHER: ["irgendwas stimmte mit der Bestellung nicht", "ich bin unzufrieden"],
    },
}
CLOSERS = {
    "en": ["Can you help?", "Not great.", "Please look into it.", "Thanks.", "", "Disappointing."],
    "de": ["Könnt ihr helfen?", "Schade.", "Bitte prüfen.", "Danke.", "", "Enttäuschend."],
}
DISHES = {
    "en": ["pizza", "curry", "burger", "pasta", "ramen", "bowl", "sushi"],
    "de": ["Pizza", "Curry", "Burger", "Nudeln", "Ramen", "Bowl", "Sushi"],
}
# Scripts reused by serial abusers and rings (only small variations).
ABUSER_SCRIPTS = {
    "en": {
        Category.COLD: [
            "Food arrived cold again. I want a refund.",
            "The food was completely cold. Please refund me.",
        ],
        Category.LATE: ["Order was very late again. Refund please.", "Delivery was way too late."],
    },
    "de": {
        Category.COLD: [
            "Essen kam wieder kalt an. Ich möchte eine Erstattung.",
            "Das Essen war komplett kalt. Bitte erstatten.",
        ],
        Category.LATE: ["Bestellung kam wieder viel zu spät. Bitte erstatten.", "Viel zu spät."],
    },
}


def honest_text(rng: random.Random, lang: str, category: Category) -> str:
    body = rng.choice(BODIES[lang][category]).format(dish=rng.choice(DISHES[lang]))
    parts = [rng.choice(OPENERS[lang]), body + ".", rng.choice(CLOSERS[lang])]
    text = " ".join(p for p in parts if p)
    return text[0].upper() + text[1:]


def scripted_text(rng: random.Random, script: str) -> str:
    """Reuse a script, sometimes with a tiny variation (abusers aren't perfect robots)."""
    roll = rng.random()
    if roll < 0.6:
        return script
    if roll < 0.8:
        return script.replace(".", "!", 1)
    return script + " " + rng.choice(["Thanks.", "Danke.", "!!", "Again."])


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------


@dataclass
class Dataset:
    users: list[User] = field(default_factory=list)
    orders: list[Order] = field(default_factory=list)
    events: list[DeliveryEvent] = field(default_factory=list)
    complaints: list[Complaint] = field(default_factory=list)
    credits: list[Credit] = field(default_factory=list)
    devices: list[Device] = field(default_factory=list)


def persona_counts(n_users: int) -> dict[Persona, int]:
    """Users per persona. Minorities get at least a few members; the rest are honest_rare."""
    minimums = {Persona.HONEST_UNLUCKY: 1, Persona.OPPORTUNIST: 1, Persona.SERIAL_ABUSER: 1}
    counts = {
        p: max(minimums.get(p, 0), round(n_users * share))
        for p, share in PERSONA_SHARES.items()
        if p is not Persona.HONEST_RARE
    }
    counts[Persona.RING] = max(2, counts[Persona.RING])  # a ring needs 2+ accounts
    counts[Persona.HONEST_RARE] = n_users - sum(counts.values())
    if counts[Persona.HONEST_RARE] < 1:
        raise ValueError("n_users too small for the persona mix")
    return counts


def _token(rng: random.Random, prefix: str) -> str:
    return f"{prefix}-{rng.getrandbits(48):012x}"


def _random_time(rng: random.Random, start: datetime, end: datetime) -> datetime:
    seconds = int((end - start).total_seconds())
    return start + timedelta(seconds=rng.randrange(max(1, seconds)))


def _make_users(rng: random.Random, fake: Faker, n_users: int, ds: Dataset) -> None:
    personas: list[Persona] = []
    for persona, count in persona_counts(n_users).items():
        personas += [persona] * count
    rng.shuffle(personas)

    for uid, persona in enumerate(personas, start=1):
        if persona in (Persona.SERIAL_ABUSER, Persona.RING):
            # Mostly fresh accounts.
            signup = _random_time(rng, START - timedelta(days=60), END - timedelta(days=60))
        else:
            signup = _random_time(rng, START - timedelta(days=730), END - timedelta(days=30))
        ds.users.append(
            User(
                id=uid,
                name=fake.name(),
                email=f"user{uid}@example.com",
                language="de" if rng.random() < 0.6 else "en",
                signup_at=signup,
                persona=persona.value,
                is_abuser=persona in ABUSER_PERSONAS,
            )
        )


def _make_devices(rng: random.Random, ds: Dataset) -> None:
    ring_members = [u for u in ds.users if u.persona == Persona.RING]
    honest = [u for u in ds.users if u.persona == Persona.HONEST_RARE]

    # Default: every user has their own phone and card.
    own = {u.id: (_token(rng, "dev"), _token(rng, "pm")) for u in ds.users}

    # Rings: groups of RING_SIZE share one device and one payment method.
    for i in range(0, len(ring_members), RING_SIZE):
        group = ring_members[i : i + RING_SIZE]
        shared = (_token(rng, "dev"), _token(rng, "pm"))
        for u in group:
            ds.devices.append(
                Device(user_id=u.id, device_id=shared[0], payment_fingerprint=shared[1])
            )

    # Honest households: pairs sharing a family tablet (a source of false positives).
    n_pairs = max(1, round(len(ds.users) * FAMILY_SHARED_DEVICE_PAIRS / 2))
    family = rng.sample(honest, min(len(honest), 2 * n_pairs))
    for i in range(0, len(family) - 1, 2):
        tablet = _token(rng, "dev")
        for u in (family[i], family[i + 1]):
            ds.devices.append(
                Device(user_id=u.id, device_id=tablet, payment_fingerprint=own[u.id][1])
            )

    for u in ds.users:
        device_id, payment = own[u.id]
        ds.devices.append(Device(user_id=u.id, device_id=device_id, payment_fingerprint=payment))

    ds.devices.sort(key=lambda d: (d.user_id, d.device_id))
    for i, d in enumerate(ds.devices, start=1):
        d.id = i


def _timeline(rng: random.Random, distance: float, problem: str | None) -> dict[str, float]:
    """Minutes after placement for each event, plus the courier's route length."""
    prep = rng.uniform(8, 20)
    wait = rng.uniform(15, 30) if problem == "slow_pickup" else rng.uniform(0, 8)
    detour = rng.uniform(1.5, 2.2) if problem == "detour" else rng.uniform(1.0, 1.2)
    route_km = distance * detour
    travel = route_km * 3 + rng.uniform(0, 4)  # ~20 km/h city riding
    extra = rng.uniform(15, 40) if problem == "late" else 0.0
    # The ETA the app shows: typical prep + typical wait + direct ride + buffer.
    eta = 14 + 4 + distance * 1.1 * 3 + 5
    return {
        "ready": prep,
        "picked_up": prep + wait,
        "delivered": prep + wait + travel + extra,
        "promised": eta,
        "route_km": route_km,
    }


def _make_orders(rng: random.Random, ds: Dataset) -> None:
    order_id = 0
    for u in ds.users:
        persona = Persona(u.persona)
        n = rng.randint(*ORDERS_PER_USER[persona])
        first = max(START, u.signup_at)
        times = sorted(_random_time(rng, first, END) for _ in range(n))
        for placed in times:
            order_id += 1
            unlucky = persona is Persona.HONEST_UNLUCKY
            distance = rng.uniform(4, 9) if unlucky else rng.uniform(0.8, 5)
            weather = rng.choices(["clear", "rain", "snow"], weights=[0.7, 0.22, 0.08])[0]
            p_bad = P_BAD_ORDER["unlucky"] if unlucky else P_BAD_ORDER["base"]
            if weather != "clear":
                p_bad += P_BAD_ORDER["bad_weather_bonus"]
            problem = rng.choices(PROBLEMS, PROBLEM_WEIGHTS)[0] if rng.random() < p_bad else None

            t = _timeline(rng, distance, problem)
            ds.orders.append(
                Order(
                    id=order_id,
                    user_id=u.id,
                    restaurant=rng.choice(RESTAURANTS),
                    total_eur=round(rng.uniform(12, 45), 2),
                    distance_km=round(distance, 2),
                    route_km=round(t["route_km"], 2),
                    weather=weather,
                    placed_at=placed,
                    promised_at=placed + timedelta(minutes=t["promised"]),
                    delivered_at=placed + timedelta(minutes=t["delivered"]),
                    problem=problem,
                )
            )
            ds.events.append(DeliveryEvent(order_id=order_id, event="placed", at=placed))
            for name in ("ready", "picked_up", "delivered"):
                at = placed + timedelta(minutes=t[name])
                ds.events.append(DeliveryEvent(order_id=order_id, event=name, at=at))
    for i, e in enumerate(ds.events, start=1):
        e.id = i


def _make_complaints(rng: random.Random, ds: Dataset) -> None:
    users = {u.id: u for u in ds.users}
    # Each serial abuser has their own script; each ring shares one script.
    scripts: dict[int, tuple[Category, str]] = {}
    ring_scripts: dict[int, tuple[Category, str]] = {}  # ring number -> shared script
    ring_index = 0
    for u in ds.users:
        favourite = Category.COLD if rng.random() < 0.7 else Category.LATE
        script = (favourite, rng.choice(ABUSER_SCRIPTS[u.language][favourite]))
        if u.persona == Persona.SERIAL_ABUSER:
            scripts[u.id] = script
        elif u.persona == Persona.RING:
            # Same grouping as _make_devices: consecutive ring members, RING_SIZE per ring.
            scripts[u.id] = ring_scripts.setdefault(ring_index // RING_SIZE, script)
            ring_index += 1

    complaint_id = 0
    for o in ds.orders:  # orders are already in time order per user
        u = users[o.user_id]
        persona = Persona(u.persona)
        p_bad, p_fine = P_COMPLAIN[persona]
        genuine = o.problem is not None
        if rng.random() >= (p_bad if genuine else p_fine):
            continue

        if genuine:
            category = rng.choice(PROBLEM_TO_CATEGORY[o.problem])
        elif o.user_id in scripts:
            category = scripts[o.user_id][0]
        elif persona is Persona.OPPORTUNIST:
            category = rng.choices(
                [Category.COLD, Category.LATE, Category.MISSING_ITEM], weights=[0.5, 0.3, 0.2]
            )[0]
        else:  # an honest user who felt the food was cold on a fine order
            category = Category.COLD

        if o.user_id in scripts and category == scripts[o.user_id][0]:
            text = scripted_text(rng, scripts[o.user_id][1])
        else:
            text = honest_text(rng, u.language, category)

        p_photo = 0.5 if category in (Category.DAMAGED, Category.WRONG_ITEM) else 0.1
        if persona in ABUSER_PERSONAS:
            p_photo = 0.05

        complaint_id += 1
        created = o.delivered_at + timedelta(minutes=rng.uniform(5, 90))
        ds.complaints.append(
            Complaint(
                id=complaint_id,
                user_id=u.id,
                order_id=o.id,
                category=category.value,
                text=text,
                photo_provided=rng.random() < p_photo,
                created_at=created,
                is_genuine=genuine,
            )
        )
        # Baseline policy: always credit 30% (capped). This is what we compare against.
        amount = round(min(o.total_eur * BASELINE_CREDIT_PCT, BASELINE_CREDIT_CAP), 2)
        ds.credits.append(
            Credit(
                id=complaint_id,
                user_id=u.id,
                complaint_id=complaint_id,
                amount_eur=amount,
                issued_at=created,
                expires_at=created + timedelta(days=CREDIT_EXPIRY_DAYS),
            )
        )


def generate(seed: int = 42, n_users: int = 500) -> Dataset:
    """Build the whole dataset in memory. Same seed -> identical dataset."""
    rng = random.Random(seed)
    fake = Faker("de_DE")
    fake.seed_instance(seed)
    ds = Dataset()
    _make_users(rng, fake, n_users, ds)
    _make_devices(rng, ds)
    _make_orders(rng, ds)
    _make_complaints(rng, ds)
    return ds


def write(ds: Dataset, engine: Engine) -> None:
    """Replace all tables with the dataset."""
    create_tables(engine, drop_first=True)
    # expire_on_commit=False keeps the in-memory objects readable after the session closes.
    with Session(engine, expire_on_commit=False) as session:
        # Parents before children so foreign keys are satisfied.
        for rows in (ds.users, ds.orders, ds.events, ds.complaints, ds.credits, ds.devices):
            session.add_all(rows)
            session.flush()
        session.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--users", type=int, default=500)
    parser.add_argument("--db", default="data/lieferly.db")
    args = parser.parse_args()

    ds = generate(args.seed, args.users)
    write(ds, get_engine(args.db))

    abusers = sum(u.is_abuser for u in ds.users)
    print(
        f"Wrote {args.db}: {len(ds.users)} users ({abusers} abusers), {len(ds.orders)} orders, "
        f"{len(ds.complaints)} complaints, {len(ds.devices)} device links"
    )


if __name__ == "__main__":
    main()

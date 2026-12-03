"""Runtime settings from environment variables (and an optional `.env` file).

Hard rule 5: the API key is only ever read from the environment / `.env`.
We never print it or store it anywhere; `Settings` only records whether it exists.

`.env` is read with a tiny loader below instead of adding the python-dotenv
dependency. Real environment variables always win over `.env` values.
"""

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

DEFAULT_ENV_FILE = Path(".env")
# The synthetic data ends on 1 Nov 2026, so the demo pretends it is the next day.
# Set DEMO_NOW= (empty) in .env to use the real clock instead.
DEFAULT_DEMO_NOW = "2026-11-02T12:00:00+00:00"


def parse_env_line(line: str) -> tuple[str, str] | None:
    """Parse one `KEY=value  # comment` line. Returns None for blanks/comments."""
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    key, value = line.split("=", 1)
    value = value.strip()
    if value[:1] in ('"', "'"):
        # Quoted value: keep everything between the quotes (may contain " #").
        quote = value[0]
        end = value.find(quote, 1)
        value = value[1:end] if end != -1 else value[1:]
    elif " #" in value:
        value = value.split(" #", 1)[0].strip()  # strip an inline comment
    return key.strip(), value


def load_dotenv(path: Path = DEFAULT_ENV_FILE) -> None:
    """Copy KEY=value pairs from `.env` into os.environ, never overriding real env vars."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        parsed = parse_env_line(line)
        if parsed and parsed[0] not in os.environ:
            os.environ[parsed[0]] = parsed[1]


@dataclass(frozen=True)
class Settings:
    llm_mode: str  # "mock" or "live"
    model_small: str  # intake, policy, response, evidence summary
    model_large: str  # reserved for tasks that need more reasoning (none yet)
    db_path: str
    has_api_key: bool  # never the key itself
    # Web demo: a fixed clock (None = real clock) and whether /chat returns
    # the explainability data. Both default to the demo-friendly choice.
    demo_now: datetime | None = None
    demo_mode: bool = True


def parse_demo_now(raw: str) -> datetime | None:
    """'' means the real clock; otherwise an ISO time that must include a timezone."""
    raw = raw.strip()
    if not raw:
        return None
    value = datetime.fromisoformat(raw)
    if value.tzinfo is None:
        raise ValueError(f"DEMO_NOW needs a timezone, e.g. +00:00 (got {raw!r})")
    return value


def get_settings(env_file: Path = DEFAULT_ENV_FILE) -> Settings:
    load_dotenv(env_file)
    mode = os.getenv("LLM_MODE", "mock").strip().lower()
    if mode not in ("mock", "live"):
        raise ValueError(f"LLM_MODE must be 'mock' or 'live', got {mode!r}")
    return Settings(
        llm_mode=mode,
        model_small=os.getenv("MODEL_SMALL", "claude-haiku-5-5"),
        model_large=os.getenv("MODEL_LARGE", "claude-opus-5-5"),
        db_path=os.getenv("DB_PATH", "data/lieferly.db"),
        has_api_key=bool(os.getenv("ANTHROPIC_API_KEY")),
        demo_now=parse_demo_now(os.getenv("DEMO_NOW", DEFAULT_DEMO_NOW)),
        demo_mode=os.getenv("DEMO_MODE", "true").strip().lower() in ("1", "true", "yes"),
    )

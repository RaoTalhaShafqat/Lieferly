"""The single gateway to the language model (CLAUDE.md: all LLM calls go through here).

Two implementations share one interface:

- MockLLM  (LLM_MODE=mock): deterministic, no network, costs nothing. Every
  agent passes a `mock` function that computes a rule-based answer; MockLLM
  simply calls it. Tests always use this.
- LiveLLM  (LLM_MODE=live): calls Claude through the official Anthropic SDK.
  If the call fails or Claude declines, it falls back to the same `mock`
  function, so a customer always gets an answer. `source="fallback"` records
  that this happened (it ends up in the audit log).

Agents only get *answers* back from here. None of them can decide money:
that is app/rules/engine.py's job (hard rule 1).
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from app.settings import Settings, get_settings

log = logging.getLogger(__name__)

Size = Literal["small", "large"]
Source = Literal["mock", "live", "fallback"]


class LLMError(Exception):
    """The live call did not produce a usable answer."""


@dataclass
class Answer[T]:
    """A model answer plus where it came from (for the audit log)."""

    value: T
    source: Source
    model: str | None = None
    note: str | None = None  # why we fell back, if we did


@dataclass
class Tool:
    """A function the model may call. `run` gets the model's JSON input, returns text."""

    name: str
    description: str
    input_schema: dict[str, Any]
    run: Callable[[dict[str, Any]], str]

    def to_api(self) -> dict[str, Any]:
        # strict=True: the API guarantees the input matches input_schema exactly.
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "strict": True,
        }


@dataclass
class ToolRun:
    """Result of a tool-use loop: the model's final text and the calls it made."""

    text: str
    calls: list[str] = field(default_factory=list)  # e.g. ["get_order(order_id=12)"]


class LLM(Protocol):
    mode: str

    def parse[T: BaseModel](
        self,
        *,
        system: str,
        prompt: str,
        output: type[T],
        mock: Callable[[], T],
        size: Size = "small",
        effort: str = "low",
    ) -> Answer[T]: ...

    def run_tools(
        self,
        *,
        system: str,
        prompt: str,
        tools: list[Tool],
        mock: Callable[[], ToolRun],
        size: Size = "small",
        max_turns: int = 6,
    ) -> Answer[ToolRun]: ...


class MockLLM:
    """Deterministic stand-in: returns whatever the agent's mock function computes."""

    mode = "mock"

    def parse[T: BaseModel](
        self,
        *,
        system: str,
        prompt: str,
        output: type[T],
        mock: Callable[[], T],
        size: Size = "small",
        effort: str = "low",
    ) -> Answer[T]:
        return Answer(value=mock(), source="mock")

    def run_tools(
        self,
        *,
        system: str,
        prompt: str,
        tools: list[Tool],
        mock: Callable[[], ToolRun],
        size: Size = "small",
        max_turns: int = 6,
    ) -> Answer[ToolRun]:
        return Answer(value=mock(), source="mock")


class LiveLLM:
    """Calls Claude. `client` is an `anthropic.Anthropic()` (or a fake in tests)."""

    mode = "live"

    def __init__(self, client: Any, settings: Settings):
        self.client = client
        self.models = {"small": settings.model_small, "large": settings.model_large}

    # -- structured answer ------------------------------------------------------

    def parse[T: BaseModel](
        self,
        *,
        system: str,
        prompt: str,
        output: type[T],
        mock: Callable[[], T],
        size: Size = "small",
        effort: str = "low",
    ) -> Answer[T]:
        model = self.models[size]
        try:
            # messages.parse sends the pydantic model as a JSON schema and
            # validates the reply back into an instance (`parsed_output`).
            response = self.client.messages.parse(
                model=model,
                max_tokens=4096,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_format=output,
                output_config={"effort": effort},
            )
            self._check_stop(response)
            value = response.parsed_output
            if value is None:
                raise LLMError("no parsed output")
            return Answer(value=value, source="live", model=model)
        except Exception as exc:  # any failure -> safe deterministic answer
            return self._fallback(mock, model, exc)

    # -- tool-use loop ----------------------------------------------------------

    def run_tools(
        self,
        *,
        system: str,
        prompt: str,
        tools: list[Tool],
        mock: Callable[[], ToolRun],
        size: Size = "small",
        max_turns: int = 6,
    ) -> Answer[ToolRun]:
        """A manual agentic loop: Claude asks for tools, we run them, repeat.

        We write the loop ourselves (instead of the SDK's beta tool runner) so
        every step is visible and we can record exactly which tools were called.
        """
        model = self.models[size]
        by_name = {t.name: t for t in tools}
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        calls: list[str] = []
        try:
            for _ in range(max_turns):
                response = self.client.messages.create(
                    model=model,
                    max_tokens=4096,
                    system=system,
                    tools=[t.to_api() for t in tools],
                    messages=messages,
                    output_config={"effort": "low"},
                )
                self._check_stop(response)
                if response.stop_reason != "tool_use":
                    text = "".join(b.text for b in response.content if b.type == "text")
                    return Answer(value=ToolRun(text.strip(), calls), source="live", model=model)

                # Keep Claude's full turn (incl. thinking + tool_use blocks) in history.
                messages.append({"role": "assistant", "content": response.content})
                results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    calls.append(f"{block.name}({_args(block.input)})")
                    results.append(_run_one(by_name, block))
                # All results go back together in ONE user message.
                messages.append({"role": "user", "content": results})
            raise LLMError(f"no final answer after {max_turns} turns")
        except Exception as exc:
            return self._fallback(mock, model, exc)

    # -- helpers ----------------------------------------------------------------

    @staticmethod
    def _check_stop(response: Any) -> None:
        if response.stop_reason == "refusal":
            raise LLMError("model declined (refusal)")
        if response.stop_reason == "max_tokens":
            raise LLMError("answer was cut off (max_tokens)")

    @staticmethod
    def _fallback[T](mock: Callable[[], T], model: str, exc: Exception) -> Answer[T]:
        log.warning("LLM call failed, using deterministic fallback: %s", exc)
        return Answer(value=mock(), source="fallback", model=model, note=str(exc)[:200])


def _args(data: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in data.items())


def _run_one(by_name: dict[str, Tool], block: Any) -> dict[str, Any]:
    """Run one tool call and wrap the output as a tool_result block."""
    tool = by_name.get(block.name)
    if tool is None:
        content, is_error = f"Unknown tool {block.name!r}", True
    else:
        try:
            content, is_error = tool.run(dict(block.input)), False
        except Exception as exc:  # report the error to Claude instead of crashing
            content, is_error = json.dumps({"error": str(exc)}), True
    return {
        "type": "tool_result",
        "tool_use_id": block.id,
        "content": content,
        "is_error": is_error,
    }


def get_llm(settings: Settings | None = None) -> LLM:
    """Build the LLM for the configured mode."""
    settings = settings or get_settings()
    if settings.llm_mode == "mock":
        return MockLLM()
    if not settings.has_api_key:
        raise RuntimeError("LLM_MODE=live needs ANTHROPIC_API_KEY in .env (see .env.example)")
    import anthropic  # imported here so mock mode never needs the SDK

    return LiveLLM(anthropic.Anthropic(), settings)

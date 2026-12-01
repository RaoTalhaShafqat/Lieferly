"""A fake Anthropic client for testing LiveLLM without network or cost.

It mimics only what app/llm.py uses: `client.messages.parse(...)` and
`client.messages.create(...)`. Each call pops the next prepared response
(or raises it, if it is an exception) and records the arguments.
"""

from types import SimpleNamespace
from typing import Any


def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def tool_use_block(block_id: str, name: str, **tool_input: Any) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=block_id, name=name, input=tool_input)


def parsed(value: Any, stop_reason: str = "end_turn") -> SimpleNamespace:
    """A messages.parse() response carrying an already-validated object."""
    return SimpleNamespace(stop_reason=stop_reason, parsed_output=value, content=[])


def message(*blocks: SimpleNamespace, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(stop_reason=stop_reason, content=list(blocks))


class FakeMessages:
    def __init__(self, parse: list | None = None, create: list | None = None, default=None):
        self.parse_queue = list(parse or [])
        self.create_queue = list(create or [])
        self.default = default  # used when a queue is empty (e.g. an exception)
        self.parse_calls: list[dict] = []
        self.create_calls: list[dict] = []

    def _next(self, queue: list) -> Any:
        item = queue.pop(0) if queue else self.default
        if isinstance(item, Exception):
            raise item
        if item is None:
            raise AssertionError("FakeMessages ran out of prepared responses")
        return item

    def parse(self, **kwargs: Any) -> Any:
        self.parse_calls.append(kwargs)
        return self._next(self.parse_queue)

    def create(self, **kwargs: Any) -> Any:
        # Copy the list: the loop keeps appending to the same list object.
        self.create_calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self._next(self.create_queue)


class FakeClient:
    def __init__(self, **kwargs: Any):
        self.messages = FakeMessages(**kwargs)

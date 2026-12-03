import json
import os
from dataclasses import replace

import pytest
from pydantic import BaseModel

from app.llm import Answer, LiveLLM, MockLLM, Tool, ToolRun, get_llm
from app.settings import Settings, get_settings, load_dotenv, parse_demo_now, parse_env_line
from tests.fakes import FakeClient, message, parsed, text_block, tool_use_block

SETTINGS = Settings(
    llm_mode="live",
    model_small="small-model",
    model_large="large-model",
    db_path=":memory:",
    has_api_key=True,
)


class Echo(BaseModel):
    word: str


# --- settings ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("LLM_MODE=mock", ("LLM_MODE", "mock")),
        ("LLM_MODE=live            # comment", ("LLM_MODE", "live")),
        ('KEY="a # not a comment"', ("KEY", "a # not a comment")),
        ("KEY='single'", ("KEY", "single")),
        ("EMPTY=", ("EMPTY", "")),
        ("# just a comment", None),
        ("", None),
        ("no equals sign", None),
    ],
)
def test_parse_env_line(line, expected):
    assert parse_env_line(line) == expected


def test_load_dotenv_never_overrides_real_env(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("LIEFERLY_A=from_file\nLIEFERLY_B=from_file\n")
    monkeypatch.setenv("LIEFERLY_A", "from_env")
    monkeypatch.delenv("LIEFERLY_B", raising=False)
    load_dotenv(env)
    assert os.environ["LIEFERLY_A"] == "from_env"
    assert os.environ["LIEFERLY_B"] == "from_file"
    monkeypatch.delenv("LIEFERLY_B")


def test_get_settings_defaults_and_validation(tmp_path, monkeypatch):
    for var in ("LLM_MODE", "MODEL_SMALL", "MODEL_LARGE", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    s = get_settings(tmp_path / "missing.env")
    assert s.llm_mode == "mock"
    assert s.model_small == "claude-haiku-5-5"
    assert s.model_large == "claude-opus-5-5"
    assert s.has_api_key is False

    monkeypatch.setenv("LLM_MODE", "turbo")
    with pytest.raises(ValueError):
        get_settings(tmp_path / "missing.env")


def test_demo_settings(tmp_path, monkeypatch):
    for var in ("DEMO_NOW", "DEMO_MODE"):
        monkeypatch.delenv(var, raising=False)
    s = get_settings(tmp_path / "missing.env")
    assert s.demo_now is not None and s.demo_now.isoformat() == "2026-11-02T12:00:00+00:00"
    assert s.demo_mode is True

    monkeypatch.setenv("DEMO_NOW", "")  # empty = real clock
    monkeypatch.setenv("DEMO_MODE", "false")
    s = get_settings(tmp_path / "missing.env")
    assert s.demo_now is None and s.demo_mode is False


def test_parse_demo_now_requires_a_timezone():
    assert parse_demo_now("  ") is None
    with pytest.raises(ValueError):
        parse_demo_now("2026-11-02T12:00:00")


def test_get_llm(monkeypatch):
    assert isinstance(get_llm(replace(SETTINGS, llm_mode="mock")), MockLLM)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        get_llm(replace(SETTINGS, has_api_key=False))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    llm = get_llm(SETTINGS)  # builds the real SDK client; no request is sent
    assert isinstance(llm, LiveLLM)
    assert llm.models == {"small": "small-model", "large": "large-model"}


# --- mock -------------------------------------------------------------------


def test_mock_llm_returns_the_mock_answer():
    llm = MockLLM()
    a = llm.parse(system="s", prompt="p", output=Echo, mock=lambda: Echo(word="hi"))
    assert a == Answer(value=Echo(word="hi"), source="mock")
    t = llm.run_tools(system="s", prompt="p", tools=[], mock=lambda: ToolRun("done"))
    assert t.value.text == "done" and t.source == "mock"


# --- live: structured answers ------------------------------------------------


def test_live_parse_success_sends_expected_request():
    client = FakeClient(parse=[parsed(Echo(word="live"))])
    a = LiveLLM(client, SETTINGS).parse(
        system="sys", prompt="hello", output=Echo, mock=lambda: Echo(word="mock"), effort="low"
    )
    assert a.value.word == "live" and a.source == "live" and a.model == "small-model"
    call = client.messages.parse_calls[0]
    assert call["model"] == "small-model"
    assert call["system"] == "sys"
    assert call["messages"] == [{"role": "user", "content": "hello"}]
    assert call["output_format"] is Echo
    assert call["output_config"] == {"effort": "low"}


@pytest.mark.parametrize(
    ("response", "note"),
    [
        (parsed(None, stop_reason="refusal"), "refusal"),
        (parsed(None, stop_reason="max_tokens"), "max_tokens"),
        (parsed(None), "no parsed output"),
        (ConnectionError("network down"), "network down"),
    ],
)
def test_live_parse_falls_back_to_mock(response, note):
    client = FakeClient(parse=[response])
    a = LiveLLM(client, SETTINGS).parse(
        system="s", prompt="p", output=Echo, mock=lambda: Echo(word="safe")
    )
    assert a.value.word == "safe"
    assert a.source == "fallback"
    assert note in a.note


# --- live: tool-use loop ------------------------------------------------------


def make_tools(log: list) -> list[Tool]:
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}

    def double(args):
        log.append(args)
        return json.dumps({"result": args["x"] * 2})

    def broken(args):
        raise ValueError("tool exploded")

    return [Tool("double", "Doubles x", schema, double), Tool("broken", "Fails", schema, broken)]


def test_tool_loop_runs_tools_and_returns_final_text():
    log: list = []
    client = FakeClient(
        create=[
            message(
                text_block("Let me check."),
                tool_use_block("t1", "double", x=2),
                tool_use_block("t2", "broken", x=1),
                tool_use_block("t3", "nope", x=1),
                stop_reason="tool_use",
            ),
            message(text_block("The answer is 4."), stop_reason="end_turn"),
        ]
    )
    a = LiveLLM(client, SETTINGS).run_tools(
        system="s", prompt="go", tools=make_tools(log), mock=lambda: ToolRun("mock")
    )
    assert a.source == "live"
    assert a.value.text == "The answer is 4."
    assert a.value.calls == ["double(x=2)", "broken(x=1)", "nope(x=1)"]
    assert log == [{"x": 2}]

    # Second request: assistant turn kept, then ONE user message with all 3 results.
    second = client.messages.create_calls[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    results = second[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2", "t3"]
    assert [r["is_error"] for r in results] == [False, True, True]
    assert json.loads(results[0]["content"]) == {"result": 4}
    assert "tool exploded" in results[1]["content"]
    # Tools are sent with strict=True.
    assert all(t["strict"] for t in client.messages.create_calls[0]["tools"])


def test_tool_loop_gives_up_after_max_turns():
    endless = message(tool_use_block("t", "double", x=1), stop_reason="tool_use")
    client = FakeClient(create=[endless, endless, endless])
    a = LiveLLM(client, SETTINGS).run_tools(
        system="s", prompt="go", tools=make_tools([]), mock=lambda: ToolRun("mock"), max_turns=2
    )
    assert a.source == "fallback" and a.value.text == "mock"
    assert "2 turns" in a.note


def test_tool_loop_refusal_falls_back():
    client = FakeClient(create=[message(stop_reason="refusal")])
    a = LiveLLM(client, SETTINGS).run_tools(
        system="s", prompt="go", tools=[], mock=lambda: ToolRun("mock")
    )
    assert a.source == "fallback" and "refusal" in a.note

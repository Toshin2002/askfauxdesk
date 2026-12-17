"""Tests for rewriting follow-up messages into standalone questions.

Most tests use a fake LLM. `test_real_rewrite_resolves_the_plan` calls the real rewrite
model (marker `llm`); it runs with `uv run --env-file .env pytest` and is skipped
when LLM_API_KEY is not set.
"""

import json
import os
from pathlib import Path

import pytest

from askfauxdesk.conversation import (
    MAX_HISTORY_TURNS,
    HistoryError,
    Turn,
    build_rewrite_prompt,
    clean_rewrite,
    load_history,
    rewrite_question,
    rewriter_from_env,
)

# The conversation from the spec. The assistant's reply is part of the history: it is
# where "Enterprise" comes from (the user's own messages never name the plan).
SSO_HISTORY = [
    Turn("user", "Which plan has SSO?"),
    Turn("assistant", "SSO (single sign-on) is included in the Enterprise plan [D03]."),
]
FOLLOW_UP = "how much does it cost?"


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.prompts.append((system, user))
        return self.reply


# --------------------------------------------------------------------------- fake LLM


def test_no_history_returns_the_message_without_an_llm_call() -> None:
    llm = FakeLLM("should not be used")
    assert rewrite_question([], "  What is the refund window? ", llm) == (
        "What is the refund window?"
    )
    assert llm.prompts == []


def test_rewrite_sends_history_and_latest_message() -> None:
    llm = FakeLLM("How much does the Enterprise plan cost?")

    question = rewrite_question(SSO_HISTORY, FOLLOW_UP, llm)

    assert question == "How much does the Enterprise plan cost?"
    system, user = llm.prompts[0]
    assert "standalone question" in system
    assert "User: Which plan has SSO?" in user
    assert "Assistant: SSO (single sign-on) is included in the Enterprise plan" in user
    assert user.rstrip().endswith(f"Latest message: {FOLLOW_UP}\n\nStandalone question:")


def test_prompt_keeps_only_recent_turns_and_shortens_long_ones() -> None:
    history = [Turn("user", f"question {i}") for i in range(10)]
    history.append(Turn("assistant", "x" * 5000))

    prompt = build_rewrite_prompt(history, "and then?")

    assert "question 4" not in prompt  # only the last MAX_HISTORY_TURNS turns
    assert prompt.count("User: ") == MAX_HISTORY_TURNS - 1
    assert "x" * 997 + "..." in prompt and "x" * 1000 not in prompt


@pytest.mark.parametrize(
    ("reply", "cleaned"),
    [
        ("How much does Enterprise cost?", "How much does Enterprise cost?"),
        ('Standalone question: "How much does Enterprise cost?"', "How much does Enterprise cost?"),
        ("\n\n“How much does Enterprise cost?”\nExtra line", "How much does Enterprise cost?"),
        ("   ", ""),
    ],
)
def test_clean_rewrite(reply: str, cleaned: str) -> None:
    assert clean_rewrite(reply) == cleaned


def test_empty_rewrite_falls_back_to_the_message() -> None:
    assert rewrite_question(SSO_HISTORY, FOLLOW_UP, FakeLLM('""')) == FOLLOW_UP


def test_load_history(tmp_path: Path) -> None:
    path = tmp_path / "chat.json"
    path.write_text(
        json.dumps([{"role": "user", "content": " Which plan has SSO? "}]), encoding="utf-8"
    )
    assert load_history(path) == [Turn("user", "Which plan has SSO?")]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("not json", "not valid JSON"),
        ('{"role": "user"}', "JSON list"),
        ('[{"role": "bot", "content": "hi"}]', "role must be"),
        ('[{"role": "user", "content": "  "}]', "non-empty text"),
    ],
)
def test_load_history_rejects_bad_files(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "chat.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(HistoryError, match=message):
        load_history(path)


def test_rewriter_uses_rewrite_model_with_low_reasoning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.delenv("REWRITE_MODEL", raising=False)
    rewriter = rewriter_from_env()
    assert rewriter.model == "openai/gpt-oss-20b"
    assert rewriter.reasoning_effort == "low"

    monkeypatch.setenv("REWRITE_MODEL", "some/other-model")
    assert rewriter_from_env().model == "some/other-model"


# --------------------------------------------------------------------------- real LLM


@pytest.mark.llm
def test_real_rewrite_resolves_the_plan() -> None:
    if not os.environ.get("LLM_API_KEY"):
        pytest.skip("LLM_API_KEY not set; run: uv run --env-file .env pytest")

    question = rewrite_question(SSO_HISTORY, FOLLOW_UP, rewriter_from_env())

    assert "enterprise" in question.lower(), question
    assert "cost" in question.lower() or "price" in question.lower(), question

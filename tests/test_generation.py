"""Tests for prompt building, citation parsing and the LLM client.

No test calls a real LLM: a fake ChatModel stands in, so these are free and offline.
"""

from datetime import date
from types import SimpleNamespace

import pytest

from askfauxdesk.cli import main
from askfauxdesk.generation import (
    IDK_ANSWER,
    LLMClient,
    LLMError,
    build_prompt,
    cited_doc_ids,
    generate_answer,
    is_idk,
)
from askfauxdesk.retrieval import SearchResult


def chunk(doc_id: str, title: str, heading_path: list[str], body: str, day: date | None):
    prefix = " > ".join([title, *heading_path[1:]])
    return SearchResult(
        chunk_id=f"{doc_id}-c",
        doc_id=doc_id,
        title=title,
        heading_path=heading_path,
        text=f"{prefix}\n\n{body}",
        score=0.7,
        effective_date=day,
    )


CHUNKS = [
    chunk(
        "D09",
        "Refund Policy (v2)",
        ["Refund Policy (v2)", "Page 1"],
        "Annual plans: full refund within 30 days.",
        date(2026, 3, 1),
    ),
    chunk("D06", "Help Center", ["Help Center", "Billing", "Refunds?"], "See policy.", None),
]


class FakeLLM:
    """Returns a canned reply and remembers what it was asked."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


# --------------------------------------------------------------------------- prompt


def test_system_prompt_states_the_grounding_rules() -> None:
    system, _ = build_prompt("q", CHUNKS)
    assert "only" in system
    assert "[D09]" in system  # shows the citation format
    assert IDK_ANSWER in system


def test_each_chunk_is_wrapped_in_document_tags_with_its_metadata() -> None:
    _, user = build_prompt("What is the refund window?", CHUNKS)

    assert (
        '<document index="1" doc_id="D09" title="Refund Policy (v2)" section="Page 1" '
        'effective_date="2026-03-01">\nAnnual plans: full refund within 30 days.\n</document>'
    ) in user
    assert (
        '<document index="2" doc_id="D06" title="Help Center" section="Billing > Refunds?" ' in user
    )
    assert 'effective_date="unknown"' in user  # D06 has no date
    assert "Refund Policy (v2) > Page 1\n\n" not in user  # prefix line not repeated
    assert user.startswith("<documents>\n")
    assert user.count("<document ") == user.count("</document>") == 2
    assert user.index('index="1"') < user.index('index="2"') < user.index("Question: What is")


# --------------------------------------------------------------------------- citations


def test_citations_keep_context_doc_ids_in_order_without_duplicates() -> None:
    answer = "Within 30 days [D09]. Also see [d06, D09] and [D99]; passage [1]."
    assert cited_doc_ids(answer, ["D09", "D06"]) == ["D09", "D06"]


@pytest.mark.parametrize(
    "answer",
    [
        "Enterprise costs $59 per agent per month【D07】.",  # seen from gpt-oss in `ask`
        "Enterprise costs $59【 D07 】.",
        "Enterprise costs $59【D07，D03】.",  # full-width comma
        "Enterprise costs $59 [D07][D03]【D07】.",
    ],
)
def test_citations_accept_full_width_brackets(answer: str) -> None:
    assert cited_doc_ids(answer, ["D07", "D03"])[0] == "D07"


def test_mismatched_or_nested_brackets_do_not_merge_citations() -> None:
    assert cited_doc_ids("see [D07】 and 【D03]", ["D07", "D03"]) == ["D07", "D03"]
    assert cited_doc_ids("【note [D03] here】", ["D03"]) == ["D03"]


def test_generate_answer_returns_answer_citations_and_chunks() -> None:
    llm = FakeLLM("Annual plans can be refunded within 30 days [D09].")

    result = generate_answer("What is the refund window?", CHUNKS, llm)

    assert result.answer == "Annual plans can be refunded within 30 days [D09]."
    assert result.cited_doc_ids == ["D09"]
    assert result.chunks == CHUNKS
    assert len(llm.calls) == 1


@pytest.mark.parametrize(
    "reply", [IDK_ANSWER, "I don’t know based on the available documents", "  " + IDK_ANSWER]
)
def test_idk_answer_has_no_citations(reply: str) -> None:
    result = generate_answer("Who founded Fauxdesk? [D09]", CHUNKS, FakeLLM(reply))
    assert is_idk(result.answer)
    assert result.cited_doc_ids == []


def test_partial_answer_mentioning_idk_phrase_keeps_citations() -> None:
    reply = f"Refunds take 30 days [D09]. For the rest: {IDK_ANSWER}"
    assert not is_idk(reply)
    assert generate_answer("q", CHUNKS, FakeLLM(reply)).cited_doc_ids == ["D09"]


def test_no_context_skips_the_llm() -> None:
    llm = FakeLLM("should not be used")
    result = generate_answer("anything", [], llm)
    assert result.answer == IDK_ANSWER
    assert llm.calls == []


# --------------------------------------------------------------------------- client


def test_client_requires_key_and_known_provider() -> None:
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        LLMClient("groq", "some-model", api_key="  ")
    with pytest.raises(LLMError, match="unsupported LLM_PROVIDER"):
        LLMClient("acme", "some-model", api_key="key")


def test_client_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "Groq")
    monkeypatch.setenv("LLM_MODEL", "my-model")
    monkeypatch.setenv("LLM_API_KEY", "test-key")  # placeholder; no request is made
    client = LLMClient.from_env()
    assert (client.provider, client.model) == ("groq", "my-model")


def _fake_response(content: str | None, finish_reason: str) -> SimpleNamespace:
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])


def _client_returning(response: SimpleNamespace) -> LLMClient:
    client = LLMClient("groq", "my-model", api_key="test-key")

    def create(**kwargs: object) -> SimpleNamespace:  # stands in for the SDK call
        return response

    completions = SimpleNamespace(create=create)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client


def test_complete_returns_text_and_rejects_cut_off_or_empty_answers() -> None:
    assert _client_returning(_fake_response(" Hi [D09] ", "stop")).complete("s", "u") == "Hi [D09]"
    with pytest.raises(LLMError, match="cut off"):
        _client_returning(_fake_response("partial", "length")).complete("s", "u")
    with pytest.raises(LLMError, match="empty"):
        _client_returning(_fake_response(None, "stop")).complete("s", "u")


def test_ask_without_key_fails_fast(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert main(["ask", "What is the refund window?"]) == 1
    assert "LLM_API_KEY" in capsys.readouterr().err


def test_tests_cannot_reach_the_real_llm() -> None:
    # conftest.no_real_llm_calls blocks the Groq SDK's HTTP layer for tests not marked `llm`.
    llm = LLMClient(provider="groq", model="openai/gpt-oss-20b", api_key="not-a-real-key")
    with pytest.raises(AssertionError, match="real LLM request"):
        llm.complete("system", "user")


def test_prompt_marks_superseded_passages_with_their_replacement() -> None:
    old = SearchResult(
        "c1",
        "D08",
        "Refund Policy v1",
        [],
        "Refunds within 14 days.",
        0.7,
        effective_date=date(2024, 2, 1),
        status="superseded",
        superseded_by="D09",
    )
    new = SearchResult(
        "c2",
        "D09",
        "Refund Policy v2",
        [],
        "Refunds within 30 days.",
        0.7,
        effective_date=date(2026, 3, 1),
        status="current",
    )
    _, user = build_prompt("Refund window?", [old, new])
    assert (
        'doc_id="D08" title="Refund Policy v1" section="-" effective_date="2024-02-01" '
        'status="superseded by D09 (an older version)">'
    ) in user
    assert 'effective_date="2026-03-01">\n' in user  # current passages: no status attribute

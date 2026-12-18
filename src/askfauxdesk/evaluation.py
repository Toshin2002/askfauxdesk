"""Score the system against the eval set.

Reads only Context-folder/eval/eval_set.json (never answer_key/).

- Retrieval: for every answerable question with source_doc_ids, does an expected document
  appear in the top k (recall@k), and how high does the first one rank (MRR@k)?
- Answers: run the full pipeline (retrieve + generate), then an LLM judge with a strict
  rubric scores correctness vs expected_answer and faithfulness to the retrieved chunks.
  LLM replies are cached on disk, so re-runs only pay for what changed.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from askfauxdesk.generation import (
    ChatModel,
    LLMError,
    LLMRateLimitError,
    generate_answer,
    is_idk,
)
from askfauxdesk.rerank import RERANK_CANDIDATES, RERANK_TOP_N, Reranker, rerank
from askfauxdesk.retrieval import SearchResult
from askfauxdesk.roles import DEFAULT_ROLE, expand_role
from askfauxdesk.router import DOCUMENT_QA, answer_by_route, route_question

DEFAULT_EVAL_SET = "Context-folder/eval/eval_set.json"
DEFAULT_RESULTS_DIR = "results"
SKIPPED_TYPES = frozenset({"unanswerable"})  # no expected document to retrieve

# search(question, k, role): the k best chunks that a user with `role` may see.
SearchFn = Callable[[str, int, str], Sequence[SearchResult]]


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    question_type: str
    source_doc_ids: tuple[str, ...]
    asking_role: str | None = None
    expected_answer: str = ""
    evidence: tuple[str, ...] = ()  # short quotes from the source documents


@dataclass
class QuestionResult:
    id: str
    question_type: str
    question: str
    expected_doc_ids: list[str]
    retrieved: list[dict[str, Any]]  # [{rank, doc_id, chunk_id, score}], best first
    first_relevant_rank: int | None  # 1-based; None = no expected doc in the top k
    hit: bool  # recall@k for this question
    reciprocal_rank: float  # 1 / first_relevant_rank, or 0.0


@dataclass
class RetrievalReport:
    config: dict[str, Any]
    overall: dict[str, Any]
    by_type: dict[str, dict[str, Any]]
    skipped: list[str] = field(default_factory=list)  # ids of questions not evaluated
    questions: list[QuestionResult] = field(default_factory=list)


# --------------------------------------------------------------------------- loading


def eval_set_path_from_env() -> str:
    return os.environ.get("EVAL_SET_PATH") or DEFAULT_EVAL_SET


def load_eval_set(path: str | Path) -> list[EvalQuestion]:
    """All questions in eval_set.json (a JSON list of objects)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        EvalQuestion(
            id=item["id"],
            question=item["question"],
            question_type=item.get("question_type") or "unknown",
            source_doc_ids=tuple(item.get("source_doc_ids") or ()),
            asking_role=item.get("asking_role"),
            expected_answer=item.get("expected_answer") or "",
            evidence=tuple(item.get("evidence") or ()),
        )
        for item in raw
    ]


def retrieval_questions(
    questions: Sequence[EvalQuestion],
) -> tuple[list[EvalQuestion], list[EvalQuestion]]:
    """(questions to evaluate, skipped ones): skip unanswerable or source-less questions."""
    kept, skipped = [], []
    for q in questions:
        if q.source_doc_ids and q.question_type not in SKIPPED_TYPES:
            kept.append(q)
        else:
            skipped.append(q)
    return kept, skipped


# --------------------------------------------------------------------------- metrics


def first_relevant_rank(retrieved_doc_ids: Sequence[str], expected: Sequence[str]) -> int | None:
    """1-based rank of the first retrieved chunk whose document is expected, else None."""
    wanted = set(expected)
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in wanted:
            return rank
    return None


def reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank else 0.0


def evaluate_question(question: EvalQuestion, results: Sequence[SearchResult]) -> QuestionResult:
    rank = first_relevant_rank([r.doc_id for r in results], question.source_doc_ids)
    return QuestionResult(
        id=question.id,
        question_type=question.question_type,
        question=question.question,
        expected_doc_ids=list(question.source_doc_ids),
        retrieved=[
            {"rank": i, "doc_id": r.doc_id, "chunk_id": r.chunk_id, "score": round(r.score, 4)}
            for i, r in enumerate(results, start=1)
        ],
        first_relevant_rank=rank,
        hit=rank is not None,
        reciprocal_rank=reciprocal_rank(rank),
    )


def _scores(results: Sequence[QuestionResult]) -> dict[str, Any]:
    n = len(results)
    return {
        "n": n,
        "recall": sum(r.hit for r in results) / n if n else 0.0,
        "mrr": sum(r.reciprocal_rank for r in results) / n if n else 0.0,
    }


def summarize(results: Sequence[QuestionResult]) -> tuple[dict, dict[str, dict]]:
    """(overall scores, scores per question_type sorted by type)."""
    by_type: dict[str, list[QuestionResult]] = {}
    for r in results:
        by_type.setdefault(r.question_type, []).append(r)
    return _scores(results), {t: _scores(group) for t, group in sorted(by_type.items())}


# --------------------------------------------------------------------------- run + save


def evaluate_retrieval(
    questions: Sequence[EvalQuestion],
    search: SearchFn,
    k: int = 5,
    config: dict[str, Any] | None = None,
    reranker: Reranker | None = None,
) -> RetrievalReport:
    """Run `search(question, k, asking_role)` for each evaluable question and score them.

    With a reranker, RERANK_CANDIDATES chunks are retrieved and reranked, and the top k
    of the reranked list are scored (so recall@k stays comparable with no reranking).
    """
    kept, skipped = retrieval_questions(questions)
    per_question = [evaluate_question(q, _retrieve(q, search, k, reranker)[0][:k]) for q in kept]
    overall, by_type = summarize(per_question)
    return RetrievalReport(
        config={**(config or {}), "k": k, **_rerank_config(reranker)},
        overall=overall,
        by_type=by_type,
        skipped=[q.id for q in skipped],
        questions=per_question,
    )


def _write_json(
    prefix: str, report: Any, out_dir: str | Path, now: datetime | None, tag: str | None
) -> Path:
    """Write <out_dir>/<prefix>_<YYYYmmdd-HHMMSS>[_<tag>].json and return the path."""
    now = now or datetime.now()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    path = out / f"{prefix}_{now:%Y%m%d-%H%M%S}{suffix}.json"
    payload = {"created_at": now.isoformat(timespec="seconds"), "tag": tag, **asdict(report)}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def save_report(
    report: RetrievalReport,
    out_dir: str | Path = DEFAULT_RESULTS_DIR,
    now: datetime | None = None,
    tag: str | None = None,
) -> Path:
    """Write the retrieval report to <out_dir>/retrieval_<timestamp>[_<tag>].json."""
    return _write_json("retrieval", report, out_dir, now, tag)


# =========================================================================== answers

DEFAULT_LLM_CACHE = "results/llm_cache.json"
MAX_CONSECUTIVE_LLM_ERRORS = 3  # stop early instead of burning through a rate limit
# Free-tier limits are per minute: on a rate limit, wait and retry the question this many
# times (replies already received come from the cache) before counting it as an error.
RATE_LIMIT_RETRIES = 2
RATE_LIMIT_WAIT_SECONDS = 60.0


# --------------------------------------------------------------------------- LLM cache


@dataclass(frozen=True)
class LLMCall:
    """One LLM reply plus what it cost to produce: wall-clock time and tokens.

    Cached with the reply, so a re-run served from the cache still reports the latency
    and token usage of the original call (instead of ~0 ms and no tokens).
    """

    reply: str
    latency_s: float
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMCache:
    """Prompt -> LLMCall cache in one JSON file, saved after every new entry.

    The key covers provider, model and both prompts, so any change to the question,
    the retrieved chunks, the prompt wording or the model is a cache miss.
    """

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None  # None = caching disabled
        self._entries: dict[str, Any] = {}
        if self.path and self.path.exists():
            self._entries = json.loads(self.path.read_text(encoding="utf-8"))

    @staticmethod
    def key(provider: str, model: str, system: str, user: str) -> str:
        payload = json.dumps([provider, model, system, user], ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> LLMCall | None:
        entry = self._entries.get(key) if self.path else None
        if not isinstance(entry, dict):  # missing, or an old reply-only entry: re-run it
            return None
        return LLMCall(**entry)

    def put(self, key: str, call: LLMCall) -> None:
        if not self.path:
            return
        self._entries[key] = asdict(call)
        self._save()

    def _save(self, attempts: int = 5) -> None:
        """Write the cache atomically (temp file + rename), so a crash never leaves a
        half-written file. Sync tools like OneDrive can briefly lock the file, so retry;
        if it still fails, warn and keep going: the entry stays in memory for this run
        and is written with the next successful save."""
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        for attempt in range(1, attempts + 1):
            try:
                tmp.write_text(json.dumps(self._entries, ensure_ascii=False), encoding="utf-8")
                tmp.replace(self.path)
                return
            except PermissionError as err:
                if attempt == attempts:
                    print(f"warning: could not save LLM cache ({err}); continuing", flush=True)
                    return
                time.sleep(0.2 * attempt)


class CachedChatModel:
    """Wraps a ChatModel: answers from the cache when possible, times and counts calls.

    `history` holds one LLMCall per complete() (cached or new), with the original
    latency and tokens, so callers can attribute time and cost to each question.
    """

    def __init__(self, llm: ChatModel, cache: LLMCache) -> None:
        self.llm = llm
        self.cache = cache
        self.model = getattr(llm, "model", "unknown")
        self.provider = getattr(llm, "provider", "unknown")
        self.calls = 0
        self.hits = 0
        self.history: list[LLMCall] = []

    def complete(self, system: str, user: str) -> str:
        key = LLMCache.key(self.provider, self.model, system, user)
        call = self.cache.get(key)
        if call is not None:
            self.hits += 1
        else:
            start = time.perf_counter()
            reply = self.llm.complete(system, user)
            usage = getattr(self.llm, "last_usage", None) or (None, None)
            call = LLMCall(reply, time.perf_counter() - start, usage[0], usage[1])
            self.calls += 1
            self.cache.put(key, call)
        self.history.append(call)
        return call.reply


@dataclass(frozen=True)
class Pricing:
    """USD per 1M tokens, for estimating what LLM calls would cost at list price."""

    input_per_m: float = 0.33  # Groq openai/gpt-oss-120b list price, Dec 2026
    output_per_m: float = 0.71

    @classmethod
    def from_env(cls) -> Pricing:
        default = cls()
        return cls(
            float(os.environ.get("LLM_PRICE_INPUT_PER_M") or default.input_per_m),
            float(os.environ.get("LLM_PRICE_OUTPUT_PER_M") or default.output_per_m),
        )

    def cost(self, calls: Sequence[LLMCall]) -> float:
        return sum(
            (c.input_tokens or 0) * self.input_per_m / 1e6
            + (c.output_tokens or 0) * self.output_per_m / 1e6
            for c in calls
        )


# --------------------------------------------------------------------------- judge

JUDGE_SYSTEM = """\
You are a strict grader for a question-answering system over a company's internal documents.
Grade the SYSTEM ANSWER on two criteria, each 0 or 1.

correct:
- 1 only if the answer states the key facts of the EXPECTED ANSWER: same numbers, amounts, \
dates, names, codes and conditions (exact values, units included).
- Extra details are fine if they do not contradict the expected answer.
- 0 if any key fact is missing, wrong, contradicted, or if the answer hedges between \
alternatives (e.g. gives both an old and a new value without saying which applies).
- 0 if the answer says it doesn't know.

faithful:
- 1 only if every factual claim in the answer is supported by the RETRIEVED CHUNKS.
- 0 if any claim is not stated in the chunks, even if it happens to be true.
- Citations like [D09] are not claims; ignore whether they point to the right chunk.

Reply with JSON only, no other text:
{"correct": 0 or 1, "faithful": 0 or 1, "reason": "<one short line explaining both scores>"}"""


@dataclass(frozen=True)
class Verdict:
    correct: int
    faithful: int
    reason: str


class JudgeError(ValueError):
    """The judge's reply was not the JSON verdict we asked for."""


def build_judge_prompt(
    question: EvalQuestion, answer: str, chunks: Sequence[SearchResult]
) -> tuple[str, str]:
    evidence = "\n".join(f"- {e}" for e in question.evidence) or "- (none)"
    context = "\n\n".join(f"[{i}] {c.doc_id}\n{c.text}" for i, c in enumerate(chunks, 1))
    user = (
        f"QUESTION:\n{question.question}\n\n"
        f"EXPECTED ANSWER:\n{question.expected_answer or '(none)'}\n\n"
        f"EVIDENCE (quotes from the source documents):\n{evidence}\n\n"
        f"RETRIEVED CHUNKS:\n{context or '(none)'}\n\n"
        f"SYSTEM ANSWER:\n{answer}"
    )
    return JUDGE_SYSTEM, user


def _score(value: Any, name: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if value in (0, 1, "0", "1"):
        return int(value)
    raise JudgeError(f"{name} must be 0 or 1, got {value!r}")


def parse_verdict(reply: str) -> Verdict:
    """Parse {"correct": 0|1, "faithful": 0|1, "reason": "..."} from the judge's reply."""
    start, end = reply.find("{"), reply.rfind("}")
    if start == -1 or end < start:
        raise JudgeError(f"no JSON object in judge reply: {reply[:120]!r}")
    try:
        data = json.loads(reply[start : end + 1])
    except json.JSONDecodeError as err:
        raise JudgeError(f"invalid JSON in judge reply: {err}") from err
    if not isinstance(data, dict):
        raise JudgeError("judge reply is not a JSON object")
    reason = " ".join(str(data.get("reason") or "").split())
    if not reason:
        raise JudgeError("judge reply has no reason")
    return Verdict(
        _score(data.get("correct"), "correct"),
        _score(data.get("faithful"), "faithful"),
        reason[:300],
    )


# --------------------------------------------------------------------------- run


def _rerank_config(reranker: Reranker | None) -> dict[str, Any]:
    if reranker is None:
        return {"rerank": "off"}
    return {
        "rerank": "on",
        "rerank_model": reranker.model_name,
        "rerank_candidates": RERANK_CANDIDATES,
        "rerank_top_n": RERANK_TOP_N,
    }


def question_role(question: EvalQuestion) -> str:
    """The role the question is asked as (eval_set asking_role); public if not given."""
    return question.asking_role or DEFAULT_ROLE


def _retrieve(
    q: EvalQuestion, search: SearchFn, k: int, reranker: Reranker | None
) -> tuple[list[SearchResult], float, float | None]:
    """(chunks, retrieval_ms, rerank_ms), searching as the question's asking_role.

    Without a reranker: k chunks, rerank_ms None.
    """
    question = q.question
    start = time.perf_counter()
    chunks = list(search(question, RERANK_CANDIDATES if reranker else k, question_role(q)))
    retrieval_ms = (time.perf_counter() - start) * 1000
    if reranker is None:
        return chunks, retrieval_ms, None
    start = time.perf_counter()
    chunks = rerank(question, chunks, reranker, RERANK_TOP_N)
    return chunks, retrieval_ms, (time.perf_counter() - start) * 1000


@dataclass
class AnswerResult:
    id: str
    question_type: str
    question: str
    expected_answer: str
    answer: str
    cited_doc_ids: list[str]
    retrieved_doc_ids: list[str]  # doc_id of each retrieved chunk, best first
    correct: int | None  # None = not scored (error)
    faithful: int | None
    reason: str
    scored_by: str  # "rule", "judge", "rule+judge" or "error"
    # What answering cost (the judge is evaluation overhead and is kept separate).
    retrieval_ms: float = 0.0  # embed + search, measured live
    rerank_ms: float | None = None  # cross-encoder rescoring; None when RERANK=off
    route: str = DOCUMENT_QA  # document_qa or ticket_analytics (what actually answered)
    route_ms: float | None = None  # router LLM call (original latency if cached); None = no router
    route_note: str = ""  # query that ran, or why the router fell back to document_qa
    llm_ms: float | None = None  # generation call; original latency when served from cache
    gen_input_tokens: int | None = None
    gen_output_tokens: int | None = None
    gen_cost_usd: float = 0.0  # at list price; the free tier actually charges $0
    judge_cost_usd: float = 0.0


@dataclass
class AnswerReport:
    config: dict[str, Any]
    overall: dict[str, Any]
    by_type: dict[str, dict[str, Any]]
    llm_calls: int = 0
    cache_hits: int = 0
    stopped_early: bool = False
    questions: list[AnswerResult] = field(default_factory=list)


def _is_unanswerable(question: EvalQuestion) -> bool:
    return question.question_type in SKIPPED_TYPES


def score_answer(
    question: EvalQuestion, answer: str, chunks: Sequence[SearchResult], judge: ChatModel
) -> tuple[int, int, str, str]:
    """(correct, faithful, reason, scored_by). Deterministic rules first, then the judge."""
    said_idk = is_idk(answer)
    if said_idk:
        if _is_unanswerable(question):
            return 1, 1, "Correctly said it doesn't know (unanswerable question).", "rule"
        return 0, 1, "Said it doesn't know, but the documents answer this question.", "rule"

    verdict = parse_verdict(judge.complete(*build_judge_prompt(question, answer, chunks)))
    if _is_unanswerable(question):
        reason = (
            f"Answered an unanswerable question instead of saying it doesn't know. "
            f"Judge on faithfulness: {verdict.reason}"
        )
        return 0, verdict.faithful, reason, "rule+judge"
    return verdict.correct, verdict.faithful, verdict.reason, "judge"


def _answer_scores(results: Sequence[AnswerResult]) -> dict[str, Any]:
    scored = [r for r in results if r.correct is not None]
    n = len(scored)
    return {
        "n": n,
        "errors": len(results) - n,
        "correctness": sum(r.correct for r in scored) / n if n else 0.0,
        "faithfulness": sum(r.faithful for r in scored) / n if n else 0.0,
    }


def evaluate_answers(
    questions: Sequence[EvalQuestion],
    search: SearchFn,
    generator: CachedChatModel,
    judge: CachedChatModel,
    k: int = 5,
    config: dict[str, Any] | None = None,
    on_result: Callable[[int, int, AnswerResult], None] | None = None,
    pricing: Pricing | None = None,
    reranker: Reranker | None = None,
    router: CachedChatModel | None = None,
    tickets_loader: Callable[[], Any] | None = None,
    rate_limit_wait_s: float = RATE_LIMIT_WAIT_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> AnswerReport:
    """Retrieve, generate and judge every question (unanswerable ones included).

    With a reranker, the LLM gets the RERANK_TOP_N best of RERANK_CANDIDATES chunks.
    With a router (and tickets_loader), ticket-analytics questions are answered by a
    predefined query over the ticket CSV instead; the judge then sees the query result.
    """
    pricing = pricing or Pricing()
    results: list[AnswerResult] = []
    consecutive_errors = 0
    stopped_early = False
    for number, q in enumerate(questions, start=1):
        route_name, route_note, route_ms, routed = DOCUMENT_QA, "", None, None
        if router is not None and tickets_loader is not None:
            router_before = len(router.history)
            route = route_question(q.question, router)
            route, routed = answer_by_route(route, tickets_loader, expand_role(question_role(q)))
            route_name, route_note = route.route, route.note
            if routed is not None:
                call = ", ".join(f"{k}={v}" for k, v in route.params.items() if v)
                route_note = f"{route.function}({call})"
            route_calls = router.history[router_before:]
            route_ms = round(sum(c.latency_s for c in route_calls) * 1000, 1)
        if routed is not None:
            chunks, retrieval_ms, rerank_ms = list(routed.chunks), 0.0, None
        else:
            chunks, retrieval_ms, rerank_ms = _retrieve(q, search, k, reranker)
        gen_before, judge_before = len(generator.history), len(judge.history)
        answer, cited = "", []
        try:
            for attempt in range(RATE_LIMIT_RETRIES + 1):
                try:
                    generated = routed or generate_answer(q.question, chunks, generator)
                    answer, cited = generated.answer, generated.cited_doc_ids
                    correct, faithful, reason, scored_by = score_answer(q, answer, chunks, judge)
                    break
                except LLMRateLimitError:
                    if attempt == RATE_LIMIT_RETRIES:
                        raise
                    print(f"rate limit on {q.id}: waiting {rate_limit_wait_s:g} s", flush=True)
                    sleep(rate_limit_wait_s)
            consecutive_errors = 0
        except (LLMError, JudgeError) as err:
            correct = faithful = None
            reason, scored_by = f"error: {err}", "error"
            consecutive_errors += 1
        gen_calls = generator.history[gen_before:]  # empty if there was no context to send
        judge_calls = judge.history[judge_before:]
        result = AnswerResult(
            id=q.id,
            question_type=q.question_type,
            question=q.question,
            expected_answer=q.expected_answer,
            answer=answer,
            cited_doc_ids=cited,
            retrieved_doc_ids=[c.doc_id for c in chunks],
            correct=correct,
            faithful=faithful,
            reason=reason,
            scored_by=scored_by,
            retrieval_ms=round(retrieval_ms, 1),
            rerank_ms=None if rerank_ms is None else round(rerank_ms, 1),
            route=route_name,
            route_ms=route_ms,
            route_note=route_note,
            llm_ms=round(sum(c.latency_s for c in gen_calls) * 1000, 1) if gen_calls else None,
            gen_input_tokens=sum(c.input_tokens or 0 for c in gen_calls) if gen_calls else None,
            gen_output_tokens=sum(c.output_tokens or 0 for c in gen_calls) if gen_calls else None,
            gen_cost_usd=pricing.cost(gen_calls),
            judge_cost_usd=pricing.cost(judge_calls),
        )
        results.append(result)
        if on_result:
            on_result(number, len(questions), result)
        if consecutive_errors >= MAX_CONSECUTIVE_LLM_ERRORS:
            stopped_early = True  # e.g. rate limit: answered questions stay cached
            break

    by_type: dict[str, list[AnswerResult]] = {}
    for r in results:
        by_type.setdefault(r.question_type, []).append(r)
    return AnswerReport(
        config={
            **(config or {}),
            "k": k,
            **_rerank_config(reranker),
            "router_model": router.model if router is not None else None,
            "generator_model": generator.model,
            "judge_model": judge.model,
            "price_per_m_tokens": {"input": pricing.input_per_m, "output": pricing.output_per_m},
        },
        overall=_answer_scores(results),
        by_type={t: _answer_scores(group) for t, group in sorted(by_type.items())},
        llm_calls=generator.calls + judge.calls + (router.calls if router else 0),
        cache_hits=generator.hits + judge.hits + (router.hits if router else 0),
        stopped_early=stopped_early,
        questions=results,
    )


def save_answer_report(
    report: AnswerReport,
    out_dir: str | Path = DEFAULT_RESULTS_DIR,
    now: datetime | None = None,
    tag: str | None = None,
) -> Path:
    """Write the answer report to <out_dir>/answers_<timestamp>[_<tag>].json."""
    return _write_json("answers", report, out_dir, now, tag)


# =========================================================================== REPORT.md

WORST_COUNT = 10


def worst_questions(
    answers: AnswerReport, retrieval: RetrievalReport, count: int = WORST_COUNT
) -> list[tuple[AnswerResult, QuestionResult | None]]:
    """The `count` worst questions, worst first.

    Order: answer errors, then wrong + unfaithful, wrong, unfaithful, then (among fully
    correct answers) retrieval misses and low reciprocal rank. Unanswerable questions
    have no retrieval result and count as perfect retrieval here.
    """
    by_id = {r.id: r for r in retrieval.questions}

    def badness(a: AnswerResult) -> tuple:
        ret = by_id.get(a.id)
        return (
            -1 if a.correct is None else a.correct,
            -1 if a.faithful is None else a.faithful,
            ret.hit if ret else True,
            ret.reciprocal_rank if ret else 1.0,
            a.id,
        )

    ranked = sorted(answers.questions, key=badness)
    return [(a, by_id.get(a.id)) for a in ranked[:count]]


def latency_and_cost(answers: AnswerReport) -> dict[str, Any]:
    """Medians per question (only questions that reached the LLM) and run totals."""
    answered = [a for a in answers.questions if a.llm_ms is not None]

    def median(values: list[float]) -> float | None:
        return statistics.median(values) if values else None

    return {
        "questions_timed": len(answered),
        "median_retrieval_ms": median([a.retrieval_ms for a in answers.questions]),
        "median_rerank_ms": median(
            [a.rerank_ms for a in answers.questions if a.rerank_ms is not None]
        ),
        "median_llm_ms": median([a.llm_ms for a in answered]),
        "median_total_ms": median(
            [a.retrieval_ms + (a.rerank_ms or 0.0) + a.llm_ms for a in answered]
        ),
        "median_gen_cost_usd": median([a.gen_cost_usd for a in answered]),
        "total_gen_cost_usd": sum(a.gen_cost_usd for a in answers.questions),
        "total_judge_cost_usd": sum(a.judge_cost_usd for a in answers.questions),
    }


def _fmt(value: float | None, pattern: str) -> str:
    return "–" if value is None else pattern.format(value)


def _cell(text: str) -> str:
    """Make text safe inside a Markdown table cell."""
    return " ".join(text.split()).replace("|", "\\|")


def build_markdown_report(
    retrieval: RetrievalReport,
    answers: AnswerReport,
    tag: str | None = None,
    now: datetime | None = None,
) -> str:
    """REPORT.md: scores per question_type, the worst questions, latency and cost."""
    now = now or datetime.now()
    k = retrieval.config.get("k", answers.config.get("k"))
    cfg = answers.config
    lines = [
        f"# AskFauxdesk evaluation report{f' — {tag}' if tag else ''}",
        "",
        f"- **Run:** {tag or '(untagged)'}, {now:%Y-%m-%d %H:%M}",
        f"- **Retrieval:** {retrieval.config.get('retrieval_mode', 'vector')} mode, "
        + (
            f"rerank on (`{retrieval.config.get('rerank_model')}`, top "
            f"{retrieval.config.get('rerank_candidates')} → "
            f"{retrieval.config.get('rerank_top_n')} chunks to the LLM)"
            if retrieval.config.get("rerank") == "on"
            else "rerank off"
        ),
        f"- **Models:** embeddings `{retrieval.config.get('embedding_model', '?')}`, "
        f"generator `{cfg.get('generator_model', '?')}`, judge `{cfg.get('judge_model', '?')}`",
        f"- **Questions:** {len(answers.questions)} answered "
        f"({len(retrieval.questions)} with source docs for retrieval scoring), k={k}",
        f"- **LLM calls:** {answers.llm_calls} new, {answers.cache_hits} from cache"
        + (" — **stopped early after repeated LLM errors**" if answers.stopped_early else ""),
        "",
        "## Scores per question type",
        "",
        f"| question_type | n | recall@{k} | MRR@{k} | correct | faithful |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    types = sorted(set(answers.by_type) | set(retrieval.by_type))
    rows = [(t, retrieval.by_type.get(t), answers.by_type.get(t)) for t in types]
    rows.append(("**OVERALL**", retrieval.overall, answers.overall))
    for name, ret, ans in rows:
        n = (ans["n"] + ans["errors"]) if ans else (ret["n"] if ret else 0)
        lines.append(
            f"| {name} | {n} "
            f"| {_fmt(ret['recall'] if ret else None, '{:.3f}')} "
            f"| {_fmt(ret['mrr'] if ret else None, '{:.3f}')} "
            f"| {_fmt(ans['correctness'] if ans and ans['n'] else None, '{:.3f}')} "
            f"| {_fmt(ans['faithfulness'] if ans and ans['n'] else None, '{:.3f}')} |"
        )
    lines += [
        "",
        "recall/MRR: is an expected document in the top k, and how high (unanswerable "
        "questions have none: –). correct/faithful: LLM judge, 0/1 per question.",
        "",
        f"## {WORST_COUNT} worst questions",
        "",
        "| id | type | correct | faithful | first relevant rank | reason |",
        "|---|---|--:|--:|--:|---|",
    ]
    for a, ret in worst_questions(answers, retrieval):
        rank = "–" if ret is None else (str(ret.first_relevant_rank) if ret.hit else "miss")
        correct = "err" if a.correct is None else str(a.correct)
        faithful = "err" if a.faithful is None else str(a.faithful)
        lines.append(
            f"| {a.id} | {a.question_type} | {correct} | {faithful} | {rank} | {_cell(a.reason)} |"
        )

    if cfg.get("router_model"):
        routed = [a for a in answers.questions if a.route != DOCUMENT_QA]
        fallbacks = [a for a in answers.questions if "fallback" in a.route_note]
        lines += [
            "",
            "## Router",
            "",
            f"Router model `{cfg['router_model']}`: {len(routed)} questions answered by a "
            f"ticket query, {len(answers.questions) - len(routed)} by the documents "
            f"({len(fallbacks)} after a router/query fallback).",
            "",
            "| id | type | route | query or note | correct | faithful |",
            "|---|---|---|---|--:|--:|",
        ]
        for a in routed + fallbacks:
            correct = "err" if a.correct is None else str(a.correct)
            faithful = "err" if a.faithful is None else str(a.faithful)
            lines.append(
                f"| {a.id} | {a.question_type} | {a.route} | {_cell(a.route_note) or '–'} "
                f"| {correct} | {faithful} |"
            )

    lc = latency_and_cost(answers)
    prices = cfg.get("price_per_m_tokens", {})
    lines += [
        "",
        "## Latency and cost per question",
        "",
        "| metric | median per question |",
        "|---|--:|",
        f"| retrieval (embed + search) | {_fmt(lc['median_retrieval_ms'], '{:,.0f} ms')} |",
        f"| reranking | {_fmt(lc['median_rerank_ms'], '{:,.0f} ms')} |",
        f"| LLM generation | {_fmt(lc['median_llm_ms'], '{:,.0f} ms')} |",
        f"| total | {_fmt(lc['median_total_ms'], '{:,.0f} ms')} |",
        f"| generation cost | {_fmt(lc['median_gen_cost_usd'], '${:.5f}')} |",
        "",
        f"- Medians over the {lc['questions_timed']} questions that reached the LLM. "
        "LLM latency and tokens come from the original call, also when the reply was cached.",
        f"- Total generation cost for this run: {_fmt(lc['total_gen_cost_usd'], '${:.4f}')}; "
        f"judge (evaluation only): {_fmt(lc['total_judge_cost_usd'], '${:.4f}')}.",
        f"- Costs are estimates at list price (${prices.get('input', '?')} input / "
        f"${prices.get('output', '?')} output per 1M tokens). On the free tier the actual "
        "charge is $0. Embedding and search run locally: $0.",
        "",
    ]
    return "\n".join(lines)


def write_markdown_report(
    markdown: str, out_dir: str | Path = DEFAULT_RESULTS_DIR, tag: str | None = None
) -> list[Path]:
    """Write REPORT.md (latest run) and, for a tagged run, REPORT_<tag>.md (kept)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "REPORT.md"] + ([out / f"REPORT_{tag}.md"] if tag else [])
    for path in paths:
        path.write_text(markdown, encoding="utf-8")
    return paths


# =========================================================================== CI subset + gate

DEFAULT_SUBSET_SEED = 42
DEFAULT_MAX_DROP_POINTS = 5.0
GATED_METRICS = ("recall", "correctness")  # recall@k (retrieval) and correctness (answers)


def select_subset(
    questions: Sequence[EvalQuestion], size: int, seed: int = DEFAULT_SUBSET_SEED
) -> list[EvalQuestion]:
    """A fixed, seeded sample of `size` questions, spread over question types.

    Each type's questions are shuffled with the seed, then types take turns (in sorted
    order) giving one question each until `size` are picked, so every type is represented
    before any type gets a second question. Same questions + seed -> same subset.
    Returned in the eval set's original order.
    """
    import random

    if size < 1:
        raise ValueError(f"subset size must be at least 1, got {size}")
    if size >= len(questions):
        return list(questions)
    rng = random.Random(seed)
    by_type: dict[str, list[EvalQuestion]] = {}
    for q in questions:
        by_type.setdefault(q.question_type, []).append(q)
    queues = []
    for question_type in sorted(by_type):
        group = sorted(by_type[question_type], key=lambda q: q.id)
        rng.shuffle(group)
        queues.append(group)
    picked: set[str] = set()
    while len(picked) < size:
        for queue in queues:
            if queue and len(picked) < size:
                picked.add(queue.pop(0).id)
    return [q for q in questions if q.id in picked]


@dataclass
class GateRow:
    metric: str
    baseline: float
    current: float
    drop_points: float  # positive = worse than the baseline, in percentage points
    ok: bool


def baseline_scores(retrieval: RetrievalReport, answers: AnswerReport) -> dict[str, float]:
    return {
        "recall": retrieval.overall["recall"],
        "correctness": answers.overall["correctness"],
    }


def build_baseline(
    retrieval: RetrievalReport,
    answers: AnswerReport,
    subset_ids: Sequence[str],
    seed: int,
    now: datetime | None = None,
) -> dict[str, Any]:
    """What results/ci_baseline.json stores: the scores plus how they were produced."""
    return {
        "created": f"{(now or datetime.now()):%Y-%m-%d %H:%M}",
        "subset": {"size": len(subset_ids), "seed": seed, "ids": list(subset_ids)},
        "k": retrieval.config.get("k"),
        "retrieval_mode": retrieval.config.get("retrieval_mode"),
        "rerank": retrieval.config.get("rerank", "off"),
        "generator_model": answers.config.get("generator_model"),
        "judge_model": answers.config.get("judge_model"),
        "scores": baseline_scores(retrieval, answers),
    }


def compare_to_baseline(
    current: dict[str, float],
    baseline: dict[str, Any],
    max_drop_points: float = DEFAULT_MAX_DROP_POINTS,
) -> list[GateRow]:
    """One row per gated metric; ok=False when it fell more than max_drop_points."""
    rows = []
    for metric in GATED_METRICS:
        base = float(baseline["scores"][metric])
        now = float(current[metric])
        drop = round((base - now) * 100, 2)
        rows.append(GateRow(metric, base, now, drop, ok=drop <= max_drop_points))
    return rows


def gate_markdown(
    rows: Sequence[GateRow],
    baseline: dict[str, Any],
    max_drop_points: float,
    subset_ids: Sequence[str],
    seed: int,
    passed: bool,
    note: str = "",
) -> str:
    lines = [
        "## CI regression check",
        "",
        f"- **Result:** {'PASS' if passed else 'FAIL'}"
        + (f": {note}" if note else "")
        + f" (fails when a metric drops more than {max_drop_points:g} points below the "
        f"baseline of {baseline.get('created', '?')})",
        f"- **Subset:** {len(subset_ids)} questions, seed {seed}: {', '.join(subset_ids)}",
        "",
        "| metric | baseline | this run | change (points) | ok |",
        "|---|--:|--:|--:|:-:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.metric} | {r.baseline:.3f} | {r.current:.3f} | {-r.drop_points:+.1f} "
            f"| {'✓' if r.ok else '✗'} |"
        )
    lines.append("")
    return "\n".join(lines)

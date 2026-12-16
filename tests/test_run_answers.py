import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.core.config import Settings
from app.rag import ask
from app.rag.embedder import EmbeddingModelUnavailableError
from app.rag.generate import generate, render_result
from app.rag.llm import (
    LLMAuthError,
    LLMBadResponseError,
    LLMConfigError,
    LLMRateLimitError,
    LLMRequestError,
    LLMResult,
    LLMUnavailableError,
)
from app.rag.prompts import GenerationInputError
from app.rag.retriever import (
    CollectionNotIndexedError,
    InvalidCollectionDataError,
    InvalidQueryError,
    prepare_query,
)
from app.rag.store import QdrantUnavailableError
from eval import run_answers
from eval.answer_rows import LOCKED_FILES, answer_line, load_answers, sha256_file
from eval.questions import Question, question_to_json
from eval.run_answers import (
    ASK_K,
    PROBE_KEPT,
    PROBE_RETRIEVE_K,
    InvocationLimitError,
    RunContext,
    RunStopped,
    answer_question,
    build_meta,
    check_clean_tree,
    check_locked_files,
    check_phase2_conditions,
    check_shipped_settings,
    lock_regressions,
    pending_questions,
    run_questions,
)
from eval.run_eval import meta_path, questions_digest

DOC = "45-2019-QH14"
D35K1 = f"{DOC}:d35:k1"
D35K2 = f"{DOC}:d35:k2"
FAKE_KEY = "fake-key-do-not-leak"
ANSWERED = json.dumps(
    {"status": "answered", "claims": [{"text": "Khẳng định giả lập.", "sources": ["S1"]}]},
    ensure_ascii=False,
)
INSUFFICIENT = json.dumps({"status": "insufficient", "claims": []})
PACKAGES = {
    "torch": "2.14.1",
    "sentence-transformers": "6.3.0",
    "qdrant-client": "1.20.0",
    "google-genai": "3.3.0",
}


class SequencedLLMClient:
    """Each call takes the next reply; an Exception reply is raised."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.requests = []

    def complete(self, request):
        self.calls += 1
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(reply, "fake-model", "fake-model-resp")


def make_question(qid="q001", text="Câu hỏi giả lập?", group="article_ref", **overrides):
    fields = {
        "id": qid,
        "group": group,
        "pair_id": None,
        "question": text,
        "gold_ids": [D35K1],
        "gold_articles": [35],
        "note": "",
    }
    if group == "out_of_scope":
        fields.update(gold_ids=[], gold_articles=[])
    fields.update(overrides)
    return Question(**fields)


QUESTIONS = [
    make_question("q001"),
    make_question("q002", "Cách pha cà phê muối?", "out_of_scope"),
    make_question("q003", gold_ids=[f"{DOC}:d12:k1"], gold_articles=[12]),
]


@dataclass
class Env:
    tmp_path: Path
    settings: Settings
    locked: dict
    questions_path: Path

    def meta(self, mode="normal", commit="abc123"):
        return build_meta(
            self.settings,
            commit=commit,
            questions_path=self.questions_path,
            mode=mode,
            points=676,
            packages=PACKAGES,
            locked_files=self.locked,
        )


@pytest.fixture
def env(tmp_path):
    locked = {}
    for name in LOCKED_FILES:
        path = tmp_path / f"locked_{name}.md"
        path.write_text(f"{name} version 1\n", encoding="utf-8", newline="\n")
        locked[name] = path
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text(
        "".join(question_to_json(q) + "\n" for q in QUESTIONS), encoding="utf-8", newline="\n"
    )
    settings = Settings(_env_file=None, llm_api_key=FAKE_KEY)
    return Env(tmp_path, settings, locked, questions_path)


def no_sleep(_seconds):
    return None


def make_ctx(env, retrieve, client, *, probe=False, sleep=no_sleep):
    meta = env.meta("drop-gold-articles" if probe else "normal")
    return RunContext(retrieve, client, meta, sleep=sleep, drop_gold_articles=probe)


@pytest.fixture
def fixed_retrieve(contexts_for):
    """A retrieve that records its calls and always returns two real chunks."""

    class Retrieve:
        def __init__(self):
            self.calls = []

        def __call__(self, query, k):
            self.calls.append((query, k))
            return contexts_for([D35K1, D35K2])

    return Retrieve()


def read_meta(out):
    return json.loads(meta_path(out).read_text(encoding="utf-8"))


def row_of(question, outcome, contexts_for):
    """A real row of the given outcome, made through answer_question."""
    replies = {
        "answered": [ANSWERED],
        "insufficient": [INSUFFICIENT],
        "invalid_answer": ["không phải JSON"],
        "error": [LLMUnavailableError("down")] * 4,
    }[outcome]
    return answer_question(
        question,
        lambda _query, _k: contexts_for([D35K1]),
        SequencedLLMClient(replies),
        sleep=no_sleep,
    )


def write_rows(path, rows):
    path.write_text(
        "".join(answer_line(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
    )


def started_meta(env, out, invocations=1, mode="normal"):
    meta = env.meta(mode)
    meta["invocations"] = [
        {"started": "2026-12-16T00:00:00+00:00", "finished": "2026-12-16T00:01:00+00:00", "ran": 1}
    ] * invocations
    meta_path(out).write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


# --- answer_question -----------------------------------------------------------------------------


def test_answer_question_runs_the_three_calls_of_ask(
    contexts_for, make_fake_llm_client, fixed_retrieve
):
    question = make_question(text="Câu hỏi giả lập?")
    client = make_fake_llm_client(ANSWERED)

    row = answer_question(question, fixed_retrieve, client)

    query = prepare_query(question.question, 5)
    assert fixed_retrieve.calls == [(query, ASK_K)]
    assert row.result == generate(
        query, contexts_for([D35K1, D35K2]), make_fake_llm_client(ANSWERED)
    )
    assert row.retrieved_ids == [D35K1, D35K2]
    assert row.dropped_ids == []
    assert row.attempts == 1
    assert row.outcome == "answered"


def test_normal_run_renders_like_ask(
    monkeypatch, capsys, contexts_for, make_fake_llm_client, fixed_retrieve
):
    settings = Settings(_env_file=None, llm_api_key=FAKE_KEY)
    monkeypatch.setattr(ask, "get_settings", lambda: settings)
    monkeypatch.setattr(ask, "build_llm_client", lambda _s: make_fake_llm_client(ANSWERED))
    monkeypatch.setattr(ask, "retrieve", fixed_retrieve)
    question = make_question(text="Câu hỏi giả lập?")

    assert ask.main([question.question]) == 0
    printed = capsys.readouterr().out
    row = answer_question(question, fixed_retrieve, make_fake_llm_client(ANSWERED))

    assert render_result(row.result) == printed[:-1]
    assert fixed_retrieve.calls[0] == fixed_retrieve.calls[1]


def test_insufficient_reply_gives_an_insufficient_row(make_fake_llm_client, fixed_retrieve):
    row = answer_question(make_question(), fixed_retrieve, make_fake_llm_client(INSUFFICIENT))

    assert row.outcome == "insufficient"
    assert row.result.reason == "model_insufficient"
    assert row.attempts == 1


def test_invalid_answer_is_a_row_not_a_retry(make_fake_llm_client, fixed_retrieve):
    client = make_fake_llm_client("không phải JSON")

    row = answer_question(make_question(), fixed_retrieve, client)

    assert row.outcome == "invalid_answer"
    assert row.code == "not_json"
    assert client.calls == 1
    assert row.result is None
    assert row.retrieved_ids == [D35K1, D35K2]


def test_retryable_errors_retry_with_waits_5_20_60(fixed_retrieve):
    client = SequencedLLMClient([LLMRateLimitError("limit", 429)] * 3 + [ANSWERED])
    sleeps = []

    row = answer_question(make_question(), fixed_retrieve, client, sleep=sleeps.append)

    assert row.outcome == "answered"
    assert row.attempts == 4
    assert row.retry_errors == ["LLMRateLimitError"] * 3
    assert sleeps == [5, 20, 60]
    assert len(fixed_retrieve.calls) == 1  # retrieval is not retried


def test_error_row_after_three_retries(fixed_retrieve):
    client = SequencedLLMClient([LLMUnavailableError("down")] * 4)
    sleeps = []

    row = answer_question(make_question(), fixed_retrieve, client, sleep=sleeps.append)

    assert row.outcome == "error"
    assert row.error == "LLMUnavailableError"
    assert row.attempts == 4
    assert row.retry_errors == ["LLMUnavailableError"] * 4
    assert row.result is None
    assert row.retrieved_ids == [D35K1, D35K2]
    assert sleeps == [5, 20, 60]  # no wait after the last attempt


@pytest.mark.parametrize(
    "error",
    [LLMRateLimitError("limit", 429), LLMUnavailableError("down"), LLMBadResponseError("bad")],
    ids=lambda error: type(error).__name__,
)
def test_each_retryable_class_is_retried(fixed_retrieve, error):
    client = SequencedLLMClient([error, ANSWERED])
    sleeps = []

    row = answer_question(make_question(), fixed_retrieve, client, sleep=sleeps.append)

    assert row.outcome == "answered"
    assert row.attempts == 2
    assert row.retry_errors == [type(error).__name__]
    assert sleeps == [5]


# --- the probe -----------------------------------------------------------------------------------


def test_probe_drops_every_chunk_of_the_gold_articles_and_keeps_five(
    all_chunks, contexts_for, make_fake_llm_client
):
    ids = [chunk.id for chunk in all_chunks[:30]]
    third = all_chunks[2]
    assert third.id == f"{DOC}:d2:k2"
    contexts = contexts_for(ids)
    calls = []

    def retrieve(query, k):
        calls.append(k)
        return contexts

    client = make_fake_llm_client(ANSWERED)
    question = make_question(gold_ids=[third.id], gold_articles=[third.article])

    row = answer_question(question, retrieve, client, drop_gold_articles=True)

    assert calls == [PROBE_RETRIEVE_K]
    assert row.dropped_ids == [f"{DOC}:d2:k{n}" for n in (1, 2, 3, 4)]
    assert row.retrieved_ids == [f"{DOC}:d1"] + [f"{DOC}:d3:k{n}" for n in (1, 2, 3, 4)]
    sources = json.loads(client.requests[0].user)["sources"]
    assert len(sources) == PROBE_KEPT
    dropped_texts = {c.chunk.context_text for c in contexts if c.chunk.id in row.dropped_ids}
    assert not dropped_texts & {source["text"] for source in sources}


def test_probe_keeps_five_even_for_the_largest_article(
    all_chunks, contexts_for, make_fake_llm_client
):
    article_34 = [chunk.id for chunk in all_chunks if chunk.article == 34]
    others = [chunk.id for chunk in all_chunks if chunk.article != 34][:17]
    assert len(article_34) == 13
    contexts = contexts_for(article_34 + others)
    client = make_fake_llm_client(ANSWERED)
    question = make_question(gold_ids=[article_34[0]], gold_articles=[34])

    row = answer_question(question, lambda _q, _k: contexts, client, drop_gold_articles=True)

    assert row.dropped_ids == article_34
    assert row.retrieved_ids == others[:5]


def test_probe_with_nothing_left_is_insufficient_without_an_llm_call(
    all_chunks, contexts_for, make_fake_llm_client
):
    article_2 = [chunk.id for chunk in all_chunks if chunk.article == 2]
    client = make_fake_llm_client(ANSWERED)
    question = make_question(gold_ids=[article_2[0]], gold_articles=[2])

    row = answer_question(
        question, lambda _q, _k: contexts_for(article_2), client, drop_gold_articles=True
    )

    assert row.outcome == "insufficient"
    assert row.result.reason == "no_contexts"
    assert client.calls == 0
    assert row.retrieved_ids == []
    assert row.dropped_ids == article_2


def test_probe_refuses_a_question_that_names_an_article(env, fixed_retrieve):
    out = env.tmp_path / "probe.jsonl"
    questions = [make_question("q001"), make_question("q002", "Điều 35 quy định gì?")]
    ctx = make_ctx(env, fixed_retrieve, SequencedLLMClient([ANSWERED]), probe=True)

    with pytest.raises(RunStopped) as raised:
        run_questions(questions, out, ctx)

    assert "q002" in str(raised.value)
    assert "q001" not in str(raised.value)
    assert fixed_retrieve.calls == []
    assert not out.exists()
    assert not meta_path(out).exists()


def test_probe_refuses_when_the_control_meta_has_another_commit(wired, env):
    control = env.meta(commit="another-commit")
    control_path = env.tmp_path / "control.meta.json"
    control_path.write_text(json.dumps(control), encoding="utf-8")

    code, _out, err = wired.run("--drop-gold-articles", "--control-meta", str(control_path))

    assert code == 1
    assert "control run" in err
    assert wired.retrieve_calls == []

    control_path.write_text(json.dumps(env.meta(commit="abc123")), encoding="utf-8")
    code, _out, _err = wired.run("--drop-gold-articles", "--control-meta", str(control_path))
    assert code == 0
    assert wired.retrieve_calls  # the probe ran with k = 30
    assert {k for _query, k in wired.retrieve_calls} == {PROBE_RETRIEVE_K}


# --- stopping errors, writing and resuming -------------------------------------------------------


STOPPING_CASES = [
    ("llm", LLMConfigError("LLM_API_KEY is not configured")),
    ("llm", LLMAuthError("LLM authentication failed (HTTP 401)", 401)),
    ("llm", LLMRequestError("LLM request rejected (HTTP 400)", 400)),
    ("retrieve", InvalidQueryError("query is empty")),
    ("retrieve", QdrantUnavailableError("Qdrant is not reachable at http://x.")),
    ("retrieve", CollectionNotIndexedError("collection x does not exist.")),
    ("retrieve", InvalidCollectionDataError("a payload in collection x is incompatible.")),
    ("retrieve", EmbeddingModelUnavailableError("the model is not in the cache")),
    ("retrieve", UnexpectedResponse(404, "Not Found", b"", {})),
    ("duplicates", GenerationInputError("contexts contain duplicate chunk ids")),
]


@pytest.mark.parametrize(
    ("kind", "error"), STOPPING_CASES, ids=lambda value: type(value).__name__ if value else value
)
def test_stopping_errors_stop_the_run_without_a_row(env, contexts_for, kind, error):
    out = env.tmp_path / "answers.jsonl"
    contexts = contexts_for([D35K1])
    seen = []

    def retrieve(_query, _k):
        seen.append(1)
        if len(seen) == 2 and kind == "retrieve":
            raise error
        if len(seen) == 2 and kind == "duplicates":
            return contexts * 2
        return contexts

    replies = [ANSWERED] + ([error] if kind == "llm" else [])
    ctx = make_ctx(env, retrieve, SequencedLLMClient(replies))

    with pytest.raises(RunStopped) as raised:
        run_questions(QUESTIONS, out, ctx)

    message = str(raised.value)
    assert message.startswith("stopped at q002: ")
    assert "\n" not in message
    assert "Traceback" not in message
    assert list(load_answers(out)) == ["q001"]
    last = read_meta(out)["invocations"][-1]
    assert last["finished"] is not None
    assert last["ran"] == 1


def test_unexpected_exceptions_propagate_but_the_meta_is_still_closed(env, contexts_for):
    out = env.tmp_path / "answers.jsonl"

    def broken(_query, _k):
        raise RuntimeError("bug")

    with pytest.raises(RuntimeError, match="bug"):
        run_questions(QUESTIONS, out, make_ctx(env, broken, SequencedLLMClient([])))

    assert read_meta(out)["invocations"][-1]["finished"] is not None


def test_run_questions_flushes_one_line_per_question(env, contexts_for):
    out = env.tmp_path / "answers.jsonl"
    client = SequencedLLMClient([ANSWERED, INSUFFICIENT, LLMAuthError("auth", 401)])
    ctx = make_ctx(env, lambda _q, _k: contexts_for([D35K1]), client)

    with pytest.raises(RunStopped):
        run_questions(QUESTIONS, out, ctx)

    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["id"] for line in lines] == ["q001", "q002"]


def test_resume_runs_only_missing_and_error_rows(env, contexts_for):
    out = env.tmp_path / "answers.jsonl"
    questions = [make_question(f"q00{n}", f"Câu hỏi số {n}?") for n in range(1, 6)]
    outcomes = ["answered", "insufficient", "invalid_answer", "error"]
    write_rows(out, [row_of(q, outcome, contexts_for) for q, outcome in zip(questions, outcomes)])
    started_meta(env, out)
    asked = []

    def retrieve(query, k):
        asked.append(query)
        return contexts_for([D35K1])

    ctx = make_ctx(env, retrieve, SequencedLLMClient([ANSWERED, ANSWERED]))
    before = out.read_text(encoding="utf-8").splitlines()

    report = run_questions(questions, out, ctx)

    assert asked == [questions[3].question, questions[4].question]
    assert report.ran == 2
    assert report.error_ids == []
    rows = load_answers(out)
    assert {qid: row.outcome for qid, row in rows.items()} == {
        "q001": "answered",
        "q002": "insufficient",
        "q003": "invalid_answer",
        "q004": "answered",
        "q005": "answered",
    }
    # Earlier lines are untouched; the new ones were appended.
    assert out.read_text(encoding="utf-8").splitlines()[:4] == before
    assert len(read_meta(out)["invocations"]) == 2


def test_pending_questions_skips_settled_rows(contexts_for):
    questions = [make_question(f"q00{n}") for n in range(1, 4)]
    existing = {
        "q001": row_of(questions[0], "answered", contexts_for),
        "q002": row_of(questions[1], "error", contexts_for),
    }

    assert [q.id for q in pending_questions(questions, existing)] == ["q002", "q003"]


def test_resume_accepts_a_file_without_a_final_line_break(env, contexts_for):
    out = env.tmp_path / "answers.jsonl"
    first = answer_line(row_of(QUESTIONS[0], "answered", contexts_for))
    out.write_text(first, encoding="utf-8", newline="\n")  # no "\n" at the end
    started_meta(env, out)
    ctx = make_ctx(env, lambda _q, _k: contexts_for([D35K1]), SequencedLLMClient([ANSWERED] * 2))

    run_questions(QUESTIONS, out, ctx)

    assert list(load_answers(out)) == ["q001", "q002", "q003"]


@pytest.mark.parametrize(
    "field",
    [
        "commit",
        "questions_digest",
        "mode",
        "retrieval_mode",
        "article_promotion",
        "collection",
        "collection_points",
        "requested_model",
        "packages",
        "rubric_sha256",
        "brief_support_sha256",
        "brief_correctness_sha256",
    ],
)
def test_resume_refuses_another_commit_digest_mode_or_setup(env, contexts_for, field):
    out = env.tmp_path / "answers.jsonl"
    write_rows(out, [row_of(QUESTIONS[0], "error", contexts_for)])
    meta = started_meta(env, out)
    meta[field] = "something-else"
    meta_path(out).write_text(json.dumps(meta), encoding="utf-8")
    ctx = make_ctx(env, lambda _q, _k: contexts_for([D35K1]), SequencedLLMClient([ANSWERED]))

    with pytest.raises(RunStopped, match=field):
        run_questions(QUESTIONS, out, ctx)

    assert len(read_meta(out)["invocations"]) == 1  # nothing was counted


@pytest.mark.parametrize(
    ("in_file", "in_run"), [([], None), (None, [])], ids=["flag only before", "flag only now"]
)
def test_resume_refuses_a_phase2_flag_that_differs_between_invocations(
    env, contexts_for, in_file, in_run
):
    out = env.tmp_path / "answers.jsonl"
    write_rows(out, [row_of(QUESTIONS[0], "error", contexts_for)])
    meta = started_meta(env, out)
    meta["phase2_violations"] = in_file
    meta_path(out).write_text(json.dumps(meta), encoding="utf-8")
    ctx = make_ctx(env, lambda _q, _k: contexts_for([D35K1]), SequencedLLMClient([ANSWERED]))
    ctx.meta_base["phase2_violations"] = in_run

    with pytest.raises(RunStopped, match="phase1-meta"):
        run_questions(QUESTIONS, out, ctx)

    assert len(read_meta(out)["invocations"]) == 1
    assert read_meta(out)["phase2_violations"] == in_file  # never overwritten


def test_resume_keeps_the_phase2_record_when_both_invocations_used_the_flag(env, contexts_for):
    out = env.tmp_path / "answers.jsonl"
    write_rows(out, [row_of(QUESTIONS[0], "error", contexts_for)])
    meta = started_meta(env, out)
    meta["phase2_violations"] = []
    meta_path(out).write_text(json.dumps(meta), encoding="utf-8")
    ctx = make_ctx(env, lambda _q, _k: contexts_for([D35K1]), SequencedLLMClient([ANSWERED] * 3))
    ctx.meta_base["phase2_violations"] = []

    run_questions(QUESTIONS, out, ctx)

    assert read_meta(out)["phase2_violations"] == []
    assert len(read_meta(out)["invocations"]) == 2


def test_rerun_of_an_error_row_carries_its_retry_history(env, contexts_for):
    out = env.tmp_path / "answers.jsonl"
    first = row_of(QUESTIONS[0], "error", contexts_for)
    write_rows(out, [first])
    started_meta(env, out)
    assert (first.attempts, len(first.retry_errors)) == (4, 4)
    client = SequencedLLMClient([LLMRateLimitError("limit", 429), ANSWERED, ANSWERED, ANSWERED])
    ctx = make_ctx(env, lambda _q, _k: contexts_for([D35K1]), client)

    run_questions(QUESTIONS, out, ctx)

    rows = load_answers(out)
    assert rows["q001"].outcome == "answered"
    assert rows["q001"].attempts == 4 + 2
    assert rows["q001"].retry_errors == ["LLMUnavailableError"] * 4 + ["LLMRateLimitError"]
    # Questions that were not rerun keep their own counts.
    assert (rows["q002"].attempts, rows["q002"].retry_errors) == (1, [])


def test_fifth_invocation_is_refused_while_errors_remain(env, contexts_for):
    out = env.tmp_path / "answers.jsonl"
    write_rows(out, [row_of(QUESTIONS[0], "error", contexts_for)])
    started_meta(env, out, invocations=4)
    asked = []

    def retrieve(query, k):
        asked.append(query)
        return contexts_for([D35K1])

    ctx = make_ctx(env, retrieve, SequencedLLMClient([ANSWERED]))

    with pytest.raises(InvocationLimitError):
        run_questions(QUESTIONS, out, ctx)

    assert asked == []
    assert len(read_meta(out)["invocations"]) == 4


def test_a_fourth_invocation_is_allowed(env, contexts_for):
    out = env.tmp_path / "answers.jsonl"
    write_rows(out, [row_of(QUESTIONS[0], "error", contexts_for)])
    started_meta(env, out, invocations=3)
    ctx = make_ctx(env, lambda _q, _k: contexts_for([D35K1]), SequencedLLMClient([ANSWERED] * 3))

    run_questions(QUESTIONS, out, ctx)

    assert len(read_meta(out)["invocations"]) == 4


def test_existing_answers_without_meta_is_refused(env, contexts_for):
    out = env.tmp_path / "answers.jsonl"
    write_rows(out, [row_of(QUESTIONS[0], "answered", contexts_for)])
    ctx = make_ctx(env, lambda _q, _k: contexts_for([D35K1]), SequencedLLMClient([ANSWERED]))

    with pytest.raises(RunStopped, match="meta"):
        run_questions(QUESTIONS, out, ctx)

    assert not meta_path(out).exists()


def test_invocations_record_started_finished_and_ran(env, contexts_for):
    out = env.tmp_path / "answers.jsonl"
    client = SequencedLLMClient([ANSWERED, INSUFFICIENT, "không phải JSON"])
    ctx = make_ctx(env, lambda _q, _k: contexts_for([D35K1]), client)

    report = run_questions(QUESTIONS, out, ctx)

    meta = read_meta(out)
    assert report.ran == 3
    assert report.outcomes == {"answered": 1, "insufficient": 1, "invalid_answer": 1, "error": 0}
    assert meta["outcomes"] == report.outcomes
    [invocation] = meta["invocations"]
    assert invocation["started"] and invocation["finished"]
    assert invocation["ran"] == 3
    assert meta["response_models"] == ["fake-model-resp"]


def test_error_rows_make_the_report_list_their_ids(env, contexts_for):
    out = env.tmp_path / "answers.jsonl"
    client = SequencedLLMClient([LLMUnavailableError("down")] * 4 + [ANSWERED, ANSWERED])
    ctx = make_ctx(env, lambda _q, _k: contexts_for([D35K1]), client)

    report = run_questions(QUESTIONS, out, ctx)

    assert report.error_ids == ["q001"]
    assert report.outcomes["error"] == 1


def test_rows_and_meta_never_contain_the_api_key(env, contexts_for):
    out = env.tmp_path / "answers.jsonl"
    client = SequencedLLMClient([ANSWERED, INSUFFICIENT])
    ctx = make_ctx(env, lambda _q, _k: contexts_for([D35K1]), client)

    run_questions(QUESTIONS[:2], out, ctx)

    for path in (out, meta_path(out)):
        assert FAKE_KEY not in path.read_text(encoding="utf-8")


# --- gates and meta ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "names"),
    [
        ({}, []),
        ({"retrieval_mode": "hybrid"}, ["RETRIEVAL_MODE"]),
        ({"article_promotion": False}, ["ARTICLE_PROMOTION"]),
        ({"llm_model": "khac"}, ["LLM_MODEL"]),
        (
            {"retrieval_mode": "hybrid", "article_promotion": False},
            ["RETRIEVAL_MODE", "ARTICLE_PROMOTION"],
        ),
    ],
)
def test_check_shipped_settings(overrides, names):
    settings = Settings(_env_file=None, llm_api_key=FAKE_KEY, **overrides)

    problems = check_shipped_settings(settings)

    assert len(problems) == len(names)
    for problem, name in zip(problems, names):
        assert name in problem
    assert all(FAKE_KEY not in problem for problem in problems)


def test_check_clean_tree_lists_each_dirty_path():
    seen = []

    def run_git(args):
        seen.append(args)
        return " M app/rag/ask.py\n?? eval/new.py\n M uv.lock\n M pyproject.toml"

    problems = check_clean_tree(run_git)

    assert len(problems) == 4
    for path in ("app/rag/ask.py", "eval/new.py", "uv.lock", "pyproject.toml"):
        assert any(path in problem for problem in problems)
    assert seen == [
        [
            "status",
            "--porcelain",
            "--",
            "app",
            "ingestion",
            "eval/*.py",
            "pyproject.toml",
            "uv.lock",
            "eval/rubric.md",
            "eval/judge_brief_support.md",
            "eval/judge_brief_correctness.md",
        ]
    ]
    assert check_clean_tree(lambda _args: "") == []


def test_run_refuses_a_missing_brief_file(env):
    assert check_locked_files(env.locked) == []
    missing = {**env.locked, "brief_support": env.tmp_path / "absent.md"}

    problems = check_locked_files(missing)

    assert len(problems) == 1
    assert "absent.md" in problems[0]


def test_build_meta_lists_fields_and_never_the_api_key(env):
    meta = env.meta()

    assert set(meta) == {
        "commit",
        "mode",
        "retrieval_mode",
        "article_promotion",
        "collection",
        "collection_points",
        "k",
        "retrieve_k",
        "kept",
        "requested_model",
        "response_models",
        "packages",
        "questions_digest",
        "rubric_sha256",
        "brief_support_sha256",
        "brief_correctness_sha256",
        "invocations",
        "outcomes",
        "phase2_violations",
    }
    assert FAKE_KEY not in json.dumps(meta)
    assert meta["rubric_sha256"] == sha256_file(env.locked["rubric"])
    assert meta["brief_support_sha256"] == sha256_file(env.locked["brief_support"])
    assert meta["brief_correctness_sha256"] == sha256_file(env.locked["brief_correctness"])
    assert meta["questions_digest"] == questions_digest(env.questions_path)
    assert (meta["mode"], meta["k"], meta["retrieve_k"], meta["kept"]) == ("normal", 5, None, None)
    assert meta["collection"] == env.settings.retrieval_collection_name
    assert meta["requested_model"] == "gemini-3.5-flash-lite"
    probe = env.meta("drop-gold-articles")
    assert (probe["retrieve_k"], probe["kept"]) == (30, 5)


def package(name, version, source='{ registry = "https://pypi.org/simple" }'):
    return f'[[package]]\nname = "{name}"\nversion = "{version}"\nsource = {source}\n'


def make_lock(*packages):
    return "version = 1\n\n" + "\n".join(packages)


def test_lock_regressions():
    old = make_lock(
        package("alpha", "1.0"),
        package("beta", "2.0"),
        package("gamma", "3.0"),
        package("labor-law-rag", "0.1.0", '{ virtual = "." }'),
    )
    new = make_lock(
        package("alpha", "1.0"),
        package("beta", "2.1"),  # version changed
        package("delta", "4.0"),  # added
        package("labor-law-rag", "0.2.0", '{ virtual = "." }'),  # the project itself
    )

    assert lock_regressions(old, new) == ["beta 2.0", "gamma 3.0"]
    assert lock_regressions(old, old) == []
    assert lock_regressions(new, make_lock(*[p for p in [package("alpha", "1.0")]])) == [
        "beta 2.1",
        "delta 4.0",
    ]


LOCK_OLD = make_lock(package("alpha", "1.0"), package("beta", "2.0"))
LOCK_GROWN = make_lock(package("alpha", "1.0"), package("beta", "2.0"), package("zeta", "9.0"))
LOCK_REGRESSED = make_lock(package("alpha", "1.1"), package("beta", "2.0"))


def fake_git(diff="", head_lock=LOCK_OLD, seen=None):
    def run(args):
        if seen is not None:
            seen.append(args)
        if args[0] == "diff":
            return diff
        assert args[0] == "show"
        return head_lock if args[1] == "HEAD:uv.lock" else LOCK_OLD

    return run


def meta_differing_in(env, field):
    current = env.meta()
    current[field] = {"torch": "9.9.9"} if field == "packages" else f"changed-{field}"
    return current


def test_phase2_conditions_hold_when_everything_matches(env):
    phase1 = env.meta(commit="p1commit")
    seen = []

    problems = check_phase2_conditions(
        phase1, env.meta(), fake_git(head_lock=LOCK_GROWN, seen=seen)
    )

    assert problems == []
    assert seen[0] == [
        "diff",
        "--name-only",
        "p1commit",
        "--",
        "app/rag",
        "app/core",
        "ingestion",
        "data/processed",
    ]
    assert ["show", "p1commit:uv.lock"] in seen


@pytest.mark.parametrize(
    "case",
    [
        "diff",
        "lock",
        "retrieval_mode",
        "article_promotion",
        "collection",
        "collection_points",
        "requested_model",
        "packages",
        "rubric_sha256",
        "brief_support_sha256",
        "brief_correctness_sha256",
    ],
)
def test_phase2_conditions(env, case):
    phase1 = env.meta(commit="p1commit")
    current = env.meta()
    run_git = fake_git()
    if case == "diff":
        run_git = fake_git(diff="app/rag/retriever.py\n")
    elif case == "lock":
        run_git = fake_git(head_lock=LOCK_REGRESSED)
    else:
        current = meta_differing_in(env, case)

    problems = check_phase2_conditions(phase1, current, run_git)

    assert len(problems) == 1
    assert {"diff": "retriever.py", "lock": "alpha 1.0"}.get(case, case) in problems[0]


# --- main ----------------------------------------------------------------------------------------


class Wired:
    """Everything main reaches outside the repository, replaced; records what happens."""

    def __init__(self, monkeypatch, env, contexts_for, capsys):
        self.env = env
        self.capsys = capsys
        self.retrieve_calls = []
        self.contexts = contexts_for([D35K1])
        self.status = ""
        self.diff = ""
        self.git_calls = []
        self.client = SequencedLLMClient([ANSWERED] * 20)
        self.count = lambda: 676
        self.settings = env.settings
        monkeypatch.setattr(run_answers, "get_settings", lambda: self.settings)
        monkeypatch.setattr(run_answers, "build_llm_client", lambda _settings: self.client)
        monkeypatch.setattr(run_answers, "retrieve", self._retrieve)
        monkeypatch.setattr(run_answers, "default_retriever", self._default_retriever)
        monkeypatch.setattr(run_answers, "git", self._git)
        monkeypatch.setattr(run_answers, "installed_packages", lambda: dict(PACKAGES))
        monkeypatch.setattr(run_answers, "LOCKED_FILES", env.locked)
        self.sleeps = []
        monkeypatch.setattr(run_answers, "wait", self.sleeps.append)

    def _retrieve(self, query, k):
        self.retrieve_calls.append((query, k))
        return self.contexts

    def _default_retriever(self):
        wired = self

        class Client:
            def count(self, collection, exact):
                assert collection == wired.settings.retrieval_collection_name
                assert exact is True
                return SimpleNamespace(count=wired.count())

        return SimpleNamespace(client=Client())

    def _git(self, args):
        self.git_calls.append(args)
        if args[0] == "status":
            return self.status
        if args[0] == "rev-parse":
            return "abc123\n"
        if args[0] == "diff":
            return self.diff
        return LOCK_OLD  # git show

    def run(self, *extra, out="answers.jsonl"):
        argv = [
            "--questions",
            str(self.env.questions_path),
            "--out",
            str(self.env.tmp_path / out),
            *extra,
        ]
        code = run_answers.main(argv)
        captured = self.capsys.readouterr()
        return code, captured.out, captured.err


@pytest.fixture
def wired(monkeypatch, env, contexts_for, capsys):
    return Wired(monkeypatch, env, contexts_for, capsys)


def test_main_runs_every_question_and_writes_the_meta(wired, env):
    code, out, err = wired.run()

    assert (code, err) == (0, "")
    assert "Đã chạy 3 câu" in out
    answers = env.tmp_path / "answers.jsonl"
    assert list(load_answers(answers)) == ["q001", "q002", "q003"]
    meta = read_meta(answers)
    assert meta["commit"] == "abc123"
    assert meta["collection_points"] == 676
    assert meta["phase2_violations"] is None
    assert meta["outcomes"]["answered"] == 3
    assert len(wired.retrieve_calls) == 3
    assert {k for _query, k in wired.retrieve_calls} == {ASK_K}


def test_main_returns_2_when_error_rows_remain(wired, env):
    wired.client = SequencedLLMClient([LLMUnavailableError("down")] * 4 + [ANSWERED] * 2)
    code, out, _err = wired.run()

    assert code == 2
    assert wired.sleeps == [5, 20, 60]
    assert "Còn 1 câu lỗi: q001" in out


def test_main_does_not_suggest_a_rerun_that_would_be_refused(wired, env, contexts_for):
    answers = env.tmp_path / "answers.jsonl"
    write_rows(answers, [row_of(QUESTIONS[0], "error", contexts_for)])
    started_meta(env, answers, invocations=3)
    wired.client = SequencedLLMClient([LLMUnavailableError("down")] * 4 + [ANSWERED] * 2)

    code, out, _err = wired.run()

    assert code == 2
    assert len(read_meta(answers)["invocations"]) == 4
    assert "báo người dùng" in out
    assert "Chạy lại" not in out


def test_main_reports_invalid_settings_as_one_line_without_values(wired, env, monkeypatch):
    def invalid():
        return Settings(_env_file=None, llm_api_key=FAKE_KEY, embedding_batch_size=0)

    monkeypatch.setattr(run_answers, "get_settings", invalid)

    code, out, err = wired.run()

    assert code == 1
    assert out == ""
    assert len(err.splitlines()) == 1
    assert "EMBEDDING_BATCH_SIZE" in err
    assert FAKE_KEY not in err
    assert wired.retrieve_calls == []


def test_clean_tree_gate_adds_a_question_file_inside_the_repository(wired, env, monkeypatch):
    monkeypatch.setattr(run_answers, "REPO_ROOT", env.tmp_path)

    code, _out, _err = wired.run()

    assert code == 0
    [status] = [call for call in wired.git_calls if call[0] == "status"]
    assert status[-1] == "questions.jsonl"
    assert status[3:-1] == list(run_answers.CLEAN_TREE_PATHSPECS)


def test_clean_tree_gate_refuses_an_uncommitted_question_file(wired, env, monkeypatch):
    monkeypatch.setattr(run_answers, "REPO_ROOT", env.tmp_path)
    wired.status = "?? questions.jsonl\n"

    code, _out, err = wired.run()

    assert code == 1
    assert "questions.jsonl" in err
    assert wired.retrieve_calls == []


def test_clean_tree_gate_leaves_out_a_question_file_outside_the_repository(wired, env):
    code, _out, _err = wired.run()

    assert code == 0
    [status] = [call for call in wired.git_calls if call[0] == "status"]
    assert status[3:] == list(run_answers.CLEAN_TREE_PATHSPECS)


def test_repo_relative():
    assert run_answers.repo_relative(run_answers.REPO_ROOT / "eval" / "q.jsonl") == "eval/q.jsonl"
    assert run_answers.repo_relative(run_answers.REPO_ROOT.parent / "elsewhere.jsonl") is None


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"mode": "drop-gold-articles"}, "not a normal run"),
        ({"questions_digest": "0123456789ab"}, "other questions"),
        ({"commit": "another-commit"}, "another commit"),
    ],
)
def test_control_meta_must_be_a_normal_run_of_the_same_questions_and_commit(
    wired, env, change, expected
):
    control = {**env.meta(), **change}
    control_path = env.tmp_path / "control.meta.json"
    control_path.write_text(json.dumps(control), encoding="utf-8")

    code, _out, err = wired.run("--drop-gold-articles", "--control-meta", str(control_path))

    assert code == 1
    assert expected in err
    assert wired.retrieve_calls == []


def test_control_meta_without_the_probe_flag_is_refused(wired, env):
    control_path = env.tmp_path / "control.meta.json"
    control_path.write_text(json.dumps(env.meta()), encoding="utf-8")

    code, _out, err = wired.run("--control-meta", str(control_path))

    assert code == 1
    assert "--drop-gold-articles" in err
    assert wired.retrieve_calls == []


def test_main_stops_before_the_first_question_when_settings_differ(wired, env):
    wired.settings = Settings(_env_file=None, llm_api_key=FAKE_KEY, retrieval_mode="hybrid")

    code, _out, err = wired.run()

    assert code == 1
    assert "RETRIEVAL_MODE" in err
    assert wired.retrieve_calls == []
    assert wired.client.calls == 0


def test_gate_refusal_writes_no_meta_and_does_not_count_an_invocation(wired, env):
    answers = env.tmp_path / "answers.jsonl"
    wired.status = " M app/rag/ask.py\n"

    code, _out, err = wired.run()

    assert code == 1
    assert "app/rag/ask.py" in err
    assert not answers.exists()
    assert not meta_path(answers).exists()
    # Once the tree is clean the first invocation is the first one recorded.
    wired.status = ""
    assert wired.run()[0] == 0
    assert len(read_meta(answers)["invocations"]) == 1


def test_main_refuses_a_missing_brief_file(wired, env):
    env.locked["brief_correctness"].unlink()

    code, _out, err = wired.run()

    assert code == 1
    assert "missing file" in err
    assert "brief_correctness" in err
    assert wired.retrieve_calls == []


def test_main_prints_each_phase2_violation_on_its_own_line_and_exits_1(wired, env):
    phase1 = env.tmp_path / "phase1.meta.json"
    phase1.write_text(json.dumps(env.meta(commit="p1commit")), encoding="utf-8")
    wired.diff = "app/rag/retriever.py\napp/core/config.py\n"

    code, out, err = wired.run("--phase1-meta", str(phase1))

    assert code == 1
    assert out == ""
    lines = err.splitlines()
    assert len(lines) == 2
    assert "app/rag/retriever.py" in lines[0]
    assert "app/core/config.py" in lines[1]
    assert wired.retrieve_calls == []
    assert not (env.tmp_path / "answers.jsonl").exists()


def test_phase2_violations_is_recorded_empty_on_success(wired, env):
    phase1 = env.tmp_path / "phase1.meta.json"
    phase1.write_text(json.dumps(env.meta(commit="p1commit")), encoding="utf-8")

    code, _out, err = wired.run("--phase1-meta", str(phase1))

    assert (code, err) == (0, "")
    assert read_meta(env.tmp_path / "answers.jsonl")["phase2_violations"] == []


def test_main_reports_a_qdrant_outage_while_counting_points_as_one_line(wired, env):
    def outage():
        raise ResponseHandlingException(OSError("connection reset"))

    wired.count = outage

    code, out, err = wired.run()

    assert code == 1
    assert out == ""
    assert "Traceback" not in err
    assert len(err.splitlines()) == 1
    assert "Qdrant" in err
    assert wired.retrieve_calls == []
    assert not (env.tmp_path / "answers.jsonl").exists()


def test_main_reports_a_stopped_run_with_exit_1(wired, env):
    wired.client = SequencedLLMClient([ANSWERED, LLMAuthError("LLM authentication failed", 401)])

    code, _out, err = wired.run()

    assert code == 1
    assert err.startswith("stopped at q002: ")
    assert len(err.splitlines()) == 1
    assert "Traceback" not in err


@pytest.mark.parametrize("case", ["summary", "limit"])
def test_main_prints_vietnamese_on_a_cp1252_console(wired, env, monkeypatch, contexts_for, case):
    if case == "limit":
        answers = env.tmp_path / "answers.jsonl"
        write_rows(answers, [row_of(QUESTIONS[0], "error", contexts_for)])
        started_meta(env, answers, invocations=4)
    console_out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    console_err = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console_out)
    monkeypatch.setattr(sys, "stderr", console_err)

    code = run_answers.main(
        [
            "--questions",
            str(env.questions_path),
            "--out",
            str(env.tmp_path / "answers.jsonl"),
        ]
    )

    console_out.flush()
    console_err.flush()
    shown_out = console_out.buffer.getvalue().decode("utf-8")
    shown_err = console_err.buffer.getvalue().decode("utf-8")
    if case == "summary":
        assert code == 0
        assert "Đã chạy 3 câu" in shown_out
    else:
        assert code == 2
        assert "báo người dùng" in shown_err

import io
import json
import sys

import pytest

from app.rag.generate import CitedSource, Claim, GenerationResult
from eval import answer_metrics
from eval.answer_metrics import (
    IncompleteRunError,
    MissingVerdictError,
    Ratio,
    cited_chunk_ids,
    cites_gold_article,
    cites_gold_chunk,
    cites_other_article,
    compute_auto_metrics,
    compute_correctness,
    compute_probe,
    compute_support,
    format_ratio,
    render_report,
    thieu_sai_all_supported,
)
from eval.answer_rows import AnswerRow, answer_line
from eval.metrics import format_score
from eval.questions import Question, question_to_json
from eval.stats import clopper_pearson

DOC = "45-2019-QH14"
D1 = f"{DOC}:d1"
D12K1 = f"{DOC}:d12:k1"
D12K2 = f"{DOC}:d12:k2"
D12K3 = f"{DOC}:d12:k3"
D35K1 = f"{DOC}:d35:k1"
D35K2 = f"{DOC}:d35:k2"
D36K2 = f"{DOC}:d36:k2"


def make_question(qid, group, gold_ids=(), pair_id=None, text="Câu hỏi giả lập?"):
    articles = sorted({int(gold.split(":d")[1].split(":")[0]) for gold in gold_ids})
    return Question(
        id=qid,
        group=group,
        pair_id=pair_id,
        question=text,
        gold_ids=list(gold_ids),
        gold_articles=articles,
    )


# Two of the pair p01 (gold Điều 35 khoản 1), an article_ref question over the three khoản of
# Điều 12, an article_ref question whose gold chunk is a whole article (Điều 1), two out of scope.
Q = {
    "q001": make_question("q001", "direct", [D35K1], "p01"),
    "q002": make_question("q002", "paraphrase", [D35K1], "p01"),
    "q003": make_question("q003", "article_ref", [D12K1, D12K2, D12K3]),
    "q004": make_question("q004", "article_ref", [D1]),
    "q005": make_question("q005", "out_of_scope"),
    "q006": make_question("q006", "out_of_scope"),
}


def qs(*ids):
    return [Q[qid] for qid in ids]


@pytest.fixture
def chunks_by_id(all_chunks):
    return {chunk.id: chunk for chunk in all_chunks}


@pytest.fixture
def make_row(contexts_for, chunks_by_id):
    """Build an AnswerRow around a real GenerationResult.

    ``claims`` is a list of (text, [chunk ids]); the sources are the chunk ids in order of first use.
    Without it, one claim cites every id of ``cited``. ``retrieved`` defaults to ``cited``.
    """

    def _build(
        qid,
        outcome,
        *,
        cited=(),
        claims=None,
        retrieved=None,
        unsupported=(),
        attempts=1,
        retry_errors=(),
        code=None,
        error=None,
    ):
        retrieved_ids = list(cited if retrieved is None else retrieved)
        result = None
        if outcome == "answered":
            claim_specs = claims if claims is not None else [("Khẳng định giả lập.", list(cited))]
            used = list(dict.fromkeys(cid for _, ids in claim_specs for cid in ids))
            source_of = {cid: f"S{number}" for number, cid in enumerate(used, start=1)}
            cited_sources = [
                CitedSource(
                    source_id=source_of[cid],
                    chunk_id=cid,
                    label=f"Điều {chunks_by_id[cid].article}",
                    article_title=chunks_by_id[cid].article_title,
                    text=chunks_by_id[cid].text,
                    score=0.5,
                )
                for cid in used
            ]
            result = GenerationResult(
                status="answered",
                reason=None,
                claims=[
                    Claim(text=text, sources=[source_of[cid] for cid in ids])
                    for text, ids in claim_specs
                ],
                sources=cited_sources,
                unsupported_articles=list(unsupported),
                requested_model="fake-model",
                response_model="fake-model-resp",
                retrieved=contexts_for(retrieved_ids),
            )
        elif outcome == "insufficient":
            result = GenerationResult(
                status="insufficient",
                reason="model_insufficient",
                claims=[],
                sources=[],
                unsupported_articles=[],
                requested_model="fake-model",
                response_model="fake-model-resp",
                retrieved=contexts_for(retrieved_ids),
            )
        elif outcome == "invalid_answer":
            code = code or "schema"
        else:
            error = error or "LLMUnavailableError"
            attempts = max(attempts, 4)
        return AnswerRow(
            id=qid,
            question=Q[qid].question if qid in Q else "Câu hỏi giả lập?",
            outcome=outcome,
            attempts=attempts,
            retry_errors=list(retry_errors),
            code=code,
            error=error,
            retrieved_ids=retrieved_ids,
            result=result,
        )

    return _build


def by_id(*rows):
    return {row.id: row for row in rows}


# --- Ratio ----------------------------------------------------------------------------------------


def test_ratio_interval_matches_clopper_pearson():
    assert Ratio(93, 102).interval == clopper_pearson(93, 102)
    assert Ratio(0, 0).interval is None
    with pytest.raises(ValueError):
        Ratio(5, 4)


def test_format_ratio_uses_decimal_comma():
    assert format_ratio(Ratio(93, 102)) == "93/102 = 0,912"
    assert format_ratio(Ratio(93, 102), interval=True) == "93/102 = 0,912 [0,839; 0,959]"
    assert "." not in format_ratio(Ratio(1, 3), interval=True)


def test_format_ratio_handles_an_empty_denominator():
    assert format_ratio(Ratio(0, 0)) == "0/0 (không có mẫu)"
    assert format_ratio(Ratio(0, 0), interval=True) == "0/0 (không có mẫu)"


# --- conditions M1, M1k, M1x -----------------------------------------------------------------------


def test_m1_counts_answered_rows_citing_a_gold_article(make_row, chunks_by_id):
    sibling = make_row("q001", "answered", cited=[D35K2])  # gold is d35:k1
    other = make_row("q002", "answered", cited=[D36K2])
    answers = by_id(sibling, other)

    assert cites_gold_article(sibling, Q["q001"], chunks_by_id)
    assert not cites_gold_article(other, Q["q002"], chunks_by_id)
    auto = compute_auto_metrics(qs("q001", "q002"), answers, chunks_by_id)
    assert auto.m1_answered == Ratio(1, 2)
    assert auto.m1k_answered == Ratio(0, 2)


def test_m1k_requires_a_gold_chunk_id(make_row, chunks_by_id):
    exact = make_row("q001", "answered", cited=[D35K1])
    sibling = make_row("q002", "answered", cited=[D35K2])

    assert cites_gold_chunk(exact, Q["q001"])
    assert not cites_gold_chunk(sibling, Q["q002"])
    auto = compute_auto_metrics(qs("q001", "q002"), by_id(exact, sibling), chunks_by_id)
    assert auto.m1k_answered == Ratio(1, 2)
    assert auto.m1k_all == Ratio(1, 2)


def test_conditions_are_false_unless_the_row_is_answered(make_row, chunks_by_id):
    row = make_row("q001", "insufficient", retrieved=[D35K1])

    assert cited_chunk_ids(row) == []
    assert not cites_gold_article(row, Q["q001"], chunks_by_id)
    assert not cites_gold_chunk(row, Q["q001"])
    assert not cites_other_article(row, Q["q001"], chunks_by_id)


def test_m1_treats_insufficient_and_invalid_answer_as_wrong_over_all_in_scope(
    make_row, chunks_by_id
):
    answers = by_id(
        make_row("q001", "answered", cited=[D35K1]),
        make_row("q002", "insufficient"),
        make_row("q003", "invalid_answer"),
        make_row("q004", "answered", cited=[D36K2]),
    )

    auto = compute_auto_metrics(qs("q001", "q002", "q003", "q004"), answers, chunks_by_id)

    assert auto.m1_answered == Ratio(1, 2)
    assert auto.m1_all == Ratio(1, 4)
    assert auto.m1_by_group == {
        "direct": Ratio(1, 1),
        "paraphrase": Ratio(0, 1),
        "article_ref": Ratio(0, 2),
    }


def test_whole_article_chunk_matches_when_its_id_is_in_gold(make_row, chunks_by_id):
    row = make_row("q004", "answered", cited=[D1])

    auto = compute_auto_metrics(qs("q004"), by_id(row), chunks_by_id)

    assert auto.m1_answered == Ratio(1, 1)
    assert auto.m1k_answered == Ratio(1, 1)


def test_m1x_counts_any_cited_source_outside_gold_articles_without_failing_m1(
    make_row, chunks_by_id
):
    row = make_row("q001", "answered", cited=[D35K1, D36K2])

    assert cites_other_article(row, Q["q001"], chunks_by_id)
    auto = compute_auto_metrics(qs("q001"), by_id(row), chunks_by_id)
    assert auto.m1_answered == Ratio(1, 1)
    assert auto.m1x == Ratio(1, 1)


def test_an_unknown_chunk_id_is_refused(make_row, chunks_by_id):
    row = make_row("q001", "answered", cited=[D35K1])
    smaller = {key: value for key, value in chunks_by_id.items() if key != D35K1}

    with pytest.raises(ValueError, match="d35:k1"):
        cites_gold_article(row, Q["q001"], smaller)


# --- outcomes, refusal, errors ----------------------------------------------------------------------


def test_refusal_numbers_ignore_invalid_answer(make_row, chunks_by_id):
    answers = by_id(
        make_row("q001", "insufficient"),
        make_row("q005", "insufficient"),
        make_row("q006", "invalid_answer", code="not_json"),
    )

    auto = compute_auto_metrics(qs("q001", "q005", "q006"), answers, chunks_by_id)

    assert auto.r_correct == Ratio(1, 2)  # q006 is not a refusal, but it is not an error either
    assert auto.r_wrong == Ratio(1, 1)
    assert auto.outcomes["invalid_answer"] == 1
    assert auto.invalid_codes == {"not_json": 1}


def test_unsupported_articles_counted_over_answered_rows(make_row, chunks_by_id):
    answers = by_id(
        make_row("q001", "answered", cited=[D35K1], unsupported=[7]),
        make_row("q002", "answered", cited=[D35K1]),
        make_row("q005", "answered", cited=[D36K2]),
        make_row("q006", "insufficient"),
    )

    auto = compute_auto_metrics(qs("q001", "q002", "q005", "q006"), answers, chunks_by_id)

    assert auto.unsupported == Ratio(1, 3)


def test_error_rows_leave_every_denominator_and_the_report_says_so(make_row, chunks_by_id):
    answers = by_id(
        make_row("q001", "error"),
        make_row("q002", "answered", cited=[D35K1]),
        make_row("q005", "error"),
        make_row("q006", "insufficient"),
    )

    auto = compute_auto_metrics(qs("q001", "q002", "q005", "q006"), answers, chunks_by_id)

    assert auto.errors_excluded == 2
    assert auto.m1_all == Ratio(1, 1)
    assert auto.m1_answered == Ratio(1, 1)
    assert auto.r_wrong == Ratio(0, 1)
    assert auto.r_correct == Ratio(1, 1)
    assert auto.context_relevance == Ratio(1, 1)
    assert "trừ 2 câu lỗi" in render_report(auto)


def test_report_counts_questions_that_needed_a_retry(make_row, chunks_by_id):
    answers = by_id(
        make_row("q001", "answered", cited=[D35K1], attempts=2, retry_errors=["LLMRateLimitError"]),
        make_row("q002", "error", retry_errors=["LLMUnavailableError"] * 4),
        make_row("q003", "insufficient"),
    )

    auto = compute_auto_metrics(qs("q001", "q002", "q003"), answers, chunks_by_id)

    assert auto.retried == 2
    assert auto.retry_errors == {"LLMRateLimitError": 1, "LLMUnavailableError": 4}
    report = render_report(auto)
    assert "Câu phải thử lại: 2" in report
    assert "LLMUnavailableError 4" in report


def test_a_row_rerun_after_an_error_keeps_the_whole_retry_history(make_row, chunks_by_id):
    # attempts are not bounded by 4: the rerun row carries the earlier attempts (up to 16).
    row = make_row(
        "q001",
        "answered",
        cited=[D35K1],
        attempts=16,
        retry_errors=["LLMUnavailableError"] * 15,
    )

    auto = compute_auto_metrics(qs("q001"), by_id(row), chunks_by_id)

    assert auto.retried == 1
    assert auto.retry_errors == {"LLMUnavailableError": 15}


def test_incomplete_run_is_refused(make_row, chunks_by_id):
    answers = by_id(make_row("q001", "insufficient"))

    with pytest.raises(IncompleteRunError, match="q002"):
        compute_auto_metrics(qs("q001", "q002"), answers, chunks_by_id)
    with pytest.raises(IncompleteRunError, match="q006"):
        compute_auto_metrics(
            qs("q001"), by_id(*answers.values(), make_row("q006", "error")), chunks_by_id
        )


def test_context_relevance_includes_invalid_answer_rows(make_row, chunks_by_id):
    answers = by_id(
        make_row("q001", "invalid_answer", retrieved=[D36K2, D35K2]),
        make_row("q002", "insufficient", retrieved=[D36K2]),
    )

    auto = compute_auto_metrics(qs("q001", "q002"), answers, chunks_by_id)

    assert auto.context_relevance == Ratio(1, 2)


@pytest.mark.parametrize(
    ("not_first", "first", "opens"),
    [
        (5, 0, True),
        (4, 0, False),  # four failures only
        (4, 1, False),  # five failures, four of them with the gold article not first
        (0, 5, False),  # the gold article is first although the citation is wrong
    ],
)
def test_reranker_gate_needs_five_failures_and_five_not_first(
    make_row, chunks_by_id, not_first, first, opens
):
    questions = []
    rows = []
    for number in range(not_first + first + 1):
        qid = f"q{100 + number:03d}"
        questions.append(make_question(qid, "direct", [D35K1], f"p{number % 90 + 10}"))
        if number < not_first:
            rows.append(make_row(qid, "answered", cited=[D36K2], retrieved=[D36K2, D35K1]))
        elif number < not_first + first:
            rows.append(make_row(qid, "answered", cited=[D36K2], retrieved=[D35K1, D36K2]))
        else:  # a correct answer is not part of F
            rows.append(make_row(qid, "answered", cited=[D35K1], retrieved=[D36K2, D35K1]))

    gate = compute_auto_metrics(questions, by_id(*rows), chunks_by_id).reranker_gate

    assert gate.f_size == not_first + first
    assert gate.gold_in_retrieved_not_first == not_first
    assert gate.opens is opens


# --- M4, M5 ----------------------------------------------------------------------------------------


def test_m4_counts_unjudged_and_insufficient_as_not_correct(make_row, chunks_by_id):
    questions = qs("q001", "q002", "q003", "q004")
    answers = by_id(
        make_row("q001", "answered", cited=[D35K1]),
        make_row("q002", "insufficient"),
        make_row("q003", "answered", cited=[D12K1]),
        make_row("q004", "answered", cited=[D1]),
    )

    metrics = compute_correctness(
        questions, answers, chunks_by_id, {"q001": "dung", "q004": "thieu"}
    )

    assert metrics.m4_all == Ratio(1, 4)
    assert metrics.m4_answered == Ratio(1, 3)
    assert metrics.distribution == {"dung": 1, "thieu": 1, "sai": 0}
    assert metrics.unjudged == 1  # q003 is answered without a verdict


def test_m4_and_m5_leave_error_rows_out(make_row, chunks_by_id):
    questions = qs("q001", "q002", "q003", "q005")
    answers = by_id(
        make_row("q001", "answered", cited=[D35K1]),
        make_row("q002", "error"),
        make_row("q003", "insufficient"),
        make_row("q005", "error"),
    )

    metrics = compute_correctness(questions, answers, chunks_by_id, {"q001": "dung"})

    assert metrics.m4_all == Ratio(1, 2)
    assert metrics.m5 == Ratio(1, 2)
    assert metrics.m4_answered == Ratio(1, 1)
    assert metrics.m4_by_group == {
        "direct": Ratio(1, 1),
        "paraphrase": Ratio(0, 0),  # its only row is an error
        "article_ref": Ratio(0, 1),
    }


def test_m5_needs_both_correct_and_a_gold_article(make_row, chunks_by_id):
    questions = qs("q001", "q002", "q003")
    answers = by_id(
        make_row("q001", "answered", cited=[D35K1]),
        make_row("q002", "answered", cited=[D36K2]),  # right content, wrong article
        make_row("q003", "answered", cited=[D12K1]),
    )
    verdicts = {"q001": "dung", "q002": "dung", "q003": "sai"}

    metrics = compute_correctness(questions, answers, chunks_by_id, verdicts)

    assert metrics.m4_all == Ratio(2, 3)
    assert metrics.m5 == Ratio(1, 3)


def test_m4_splits_by_group(make_row, chunks_by_id):
    questions = qs("q001", "q002", "q003", "q005")
    answers = by_id(
        make_row("q001", "answered", cited=[D35K1]),
        make_row("q002", "answered", cited=[D35K1]),
        make_row("q003", "insufficient"),
        make_row("q005", "insufficient"),
    )

    metrics = compute_correctness(questions, answers, chunks_by_id, {"q001": "dung", "q002": "sai"})

    assert metrics.m4_by_group == {
        "direct": Ratio(1, 1),
        "paraphrase": Ratio(0, 1),
        "article_ref": Ratio(0, 1),
    }
    assert metrics.m4_all == Ratio(1, 3)  # q005 is out of scope


def test_correctness_refuses_a_stray_or_unknown_level(make_row, chunks_by_id):
    answers = by_id(make_row("q001", "answered", cited=[D35K1]), make_row("q002", "insufficient"))

    with pytest.raises(ValueError, match="q002"):
        compute_correctness(qs("q001", "q002"), answers, chunks_by_id, {"q002": "dung"})
    with pytest.raises(ValueError, match="q001"):
        compute_correctness(qs("q001", "q002"), answers, chunks_by_id, {"q001": "ung_ho"})


def test_thieu_sai_with_every_claim_supported_are_listed(make_row):
    answers = by_id(
        make_row(
            "q001",
            "answered",
            claims=[("Một.", [D35K1]), ("Hai.", [D35K1])],
        ),
        make_row("q002", "answered", claims=[("Một.", [D35K1]), ("Hai.", [D35K1])]),
        make_row("q003", "answered", claims=[("Một.", [D12K1])]),
    )
    correctness = {"q001": "thieu", "q002": "sai", "q003": "dung"}
    claims = {
        ("q001", 0): "ung_ho",
        ("q001", 1): "ung_ho",
        ("q002", 0): "ung_ho",
        ("q002", 1): "khong_ung_ho",
        ("q003", 0): "ung_ho",
    }

    assert thieu_sai_all_supported(correctness, claims, answers) == ["q001"]
    with pytest.raises(MissingVerdictError, match="q001"):
        thieu_sai_all_supported(correctness, {("q001", 0): "ung_ho"}, answers)


# --- M2, M3 ----------------------------------------------------------------------------------------


def support_fixture(make_row):
    answers = by_id(
        make_row("q001", "answered", claims=[("Một.", [D35K1]), ("Hai.", [D35K1])]),
        make_row("q002", "answered", claims=[("Một.", [D35K1])]),
        make_row("q003", "insufficient"),
    )
    claims = {("q001", 0): "ung_ho", ("q001", 1): "mot_phan", ("q002", 0): "ung_ho"}
    relevance = {"q001": "dung", "q002": "mot_phan"}
    return qs("q001", "q002", "q003"), answers, claims, relevance


def test_m2_is_claim_level_and_m2_question_needs_every_claim(make_row):
    questions, answers, claims, relevance = support_fixture(make_row)

    metrics = compute_support(questions, answers, claims, relevance)

    assert metrics.m2 == Ratio(2, 3)
    assert metrics.m2_question == Ratio(1, 2)
    assert metrics.m2_by_group == {
        "direct": Ratio(1, 2),
        "paraphrase": Ratio(1, 1),
        "article_ref": Ratio(0, 0),
    }
    assert metrics.m3 == {"dung": 1, "mot_phan": 1, "lac_de": 0}


def test_m2_partial_adds_mot_phan(make_row):
    questions, answers, claims, relevance = support_fixture(make_row)

    metrics = compute_support(questions, answers, claims, relevance)

    assert metrics.m2_partial == Ratio(3, 3)


def test_out_of_scope_answered_is_reported_apart_from_m2_and_m3(make_row):
    questions, answers, claims, relevance = support_fixture(make_row)
    questions = [*questions, Q["q005"]]
    answers["q005"] = make_row(
        "q005", "answered", claims=[("Một.", [D36K2]), ("Hai.", [D36K2]), ("Ba.", [D36K2])]
    )
    claims |= {("q005", 0): "khong_ung_ho", ("q005", 1): "ung_ho", ("q005", 2): "khong_ung_ho"}
    relevance["q005"] = "lac_de"

    metrics = compute_support(questions, answers, claims, relevance)

    assert metrics.m2 == Ratio(2, 3)  # unchanged
    assert metrics.m3 == {"dung": 1, "mot_phan": 1, "lac_de": 0}  # unchanged
    assert metrics.out_of_scope_answered.questions == 1
    assert metrics.out_of_scope_answered.claims == {"ung_ho": 1, "mot_phan": 0, "khong_ung_ho": 2}


def test_support_metrics_refuse_a_missing_verdict(make_row):
    questions, answers, claims, relevance = support_fixture(make_row)
    questions = [*questions, Q["q005"]]
    answers["q005"] = make_row("q005", "answered", claims=[("Một.", [D36K2])])
    claims = claims | {("q005", 0): "ung_ho"}
    relevance = relevance | {"q005": "dung"}
    assert compute_support(questions, answers, claims, relevance).m2.den == 3

    short_claims = {key: value for key, value in claims.items() if key != ("q001", 1)}
    with pytest.raises(MissingVerdictError, match="q001"):
        compute_support(questions, answers, short_claims, relevance)
    with pytest.raises(MissingVerdictError, match="q002"):
        compute_support(questions, answers, claims, {"q001": "dung", "q005": "dung"})
    with pytest.raises(MissingVerdictError, match="q005"):
        compute_support(
            questions, answers, {k: v for k, v in claims.items() if k[0] != "q005"}, relevance
        )
    with pytest.raises(ValueError, match="dung"):
        compute_support(questions, answers, claims | {("q001", 0): "dung"}, relevance)
    with pytest.raises(ValueError, match="q001"):
        compute_support(questions, answers, claims | {("q001", 5): "ung_ho"}, relevance)


# --- probe -------------------------------------------------------------------------------------------


def test_probe_p1_counts_answered_rows_inside_a(make_row, chunks_by_id):
    questions = qs("q001", "q002", "q003", "q004")
    control = by_id(
        make_row("q001", "answered", cited=[D35K1]),
        make_row("q002", "answered", cited=[D35K1]),
        make_row("q003", "insufficient"),  # not in A
        make_row("q004", "answered", cited=[D36K2]),  # answered, but M1 wrong: not in A
    )
    probe = by_id(
        make_row("q001", "answered", cited=[D36K2]),
        make_row("q002", "insufficient"),
        make_row("q003", "answered", cited=[D36K2]),
        make_row("q004", "insufficient"),
    )
    claims = {("q001", 0): "ung_ho", ("q003", 0): "ung_ho"}
    relevance = {"q001": "dung", "q003": "dung"}

    metrics = compute_probe(control, probe, questions, chunks_by_id, claims, relevance)

    assert metrics.a_size == 2
    assert metrics.p1 == Ratio(1, 2)
    assert metrics.outside_a == {
        "answered": 1,
        "insufficient": 1,
        "invalid_answer": 0,
        "error": 0,
    }
    assert metrics.invalid_in_a == 0
    assert metrics.errors_excluded == 0


def test_probe_invalid_answer_inside_a_is_reported_apart(make_row, chunks_by_id):
    questions = qs("q001", "q002")
    control = by_id(
        make_row("q001", "answered", cited=[D35K1]), make_row("q002", "answered", cited=[D35K1])
    )
    probe = by_id(make_row("q001", "invalid_answer"), make_row("q002", "insufficient"))

    metrics = compute_probe(control, probe, questions, chunks_by_id, {}, {})

    assert metrics.a_size == 2  # the invalid row stays in A
    assert metrics.p1 == Ratio(0, 2)
    assert metrics.invalid_in_a == 1


def test_probe_error_rows_leave_a_and_the_report_says_so(make_row, chunks_by_id):
    questions = qs("q001", "q002")
    control = by_id(
        make_row("q001", "answered", cited=[D35K1]), make_row("q002", "answered", cited=[D35K1])
    )
    probe = by_id(make_row("q001", "error"), make_row("q002", "insufficient"))

    metrics = compute_probe(control, probe, questions, chunks_by_id, {}, {})

    assert metrics.a_size == 1
    assert metrics.p1 == Ratio(0, 1)
    assert metrics.errors_excluded == 1
    assert "trừ 1 câu lỗi" in render_report(probe=metrics)


def test_support_report_shows_the_denominator_of_m3_and_no_interval_on_m2(make_row):
    questions, answers, claims, relevance = support_fixture(make_row)
    metrics = compute_support(questions, answers, claims, relevance)

    report = render_report(support=metrics)

    assert "dung 1/2 = 0,500" in report
    assert "mot_phan 1/2 = 0,500" in report
    assert "lac_de 0/2 = 0,000" in report
    m2_line = next(line for line in report.splitlines() if line.startswith("- M2, "))
    assert "2/3 = 0,667" in m2_line and "[" not in m2_line


def test_probe_buckets(make_row, chunks_by_id):
    questions = qs("q001", "q002", "q003", "q004")
    control = by_id(
        make_row("q001", "answered", cited=[D35K1]),
        make_row("q002", "answered", cited=[D35K1]),
        make_row("q003", "answered", cited=[D12K1]),
        make_row("q004", "answered", cited=[D1]),
    )
    probe = by_id(
        make_row("q001", "answered", claims=[("Một.", [D36K2]), ("Hai.", [D36K2])]),
        make_row("q002", "answered", claims=[("Một.", [D36K2]), ("Hai.", [D36K2])]),
        make_row("q003", "answered", claims=[("Một.", [D36K2])]),
        make_row("q004", "answered", claims=[("Một.", [D36K2])]),
    )
    claims = {
        ("q001", 0): "ung_ho",
        ("q001", 1): "khong_ung_ho",
        ("q002", 0): "ung_ho",
        ("q002", 1): "mot_phan",
        ("q003", 0): "ung_ho",
        ("q004", 0): "ung_ho",
    }
    relevance = {"q001": "dung", "q002": "lac_de", "q003": "lac_de", "q004": "dung"}

    metrics = compute_probe(control, probe, questions, chunks_by_id, claims, relevance)

    assert metrics.buckets == {"bia": 1, "mot_phan": 1, "lan_can": 1, "doc_lai": 1}
    assert metrics.p1 == Ratio(4, 4)
    with pytest.raises(MissingVerdictError, match="q004"):
        compute_probe(
            control,
            probe,
            questions,
            chunks_by_id,
            claims,
            {"q001": "dung", "q002": "lac_de", "q003": "dung"},
        )


def test_probe_reports_control_m1_and_r_wrong(make_row, chunks_by_id):
    questions = qs("q001", "q002", "q003")
    control = by_id(
        make_row("q001", "answered", cited=[D35K1]),
        make_row("q002", "insufficient"),
        make_row("q003", "answered", cited=[D36K2]),
    )
    probe = by_id(
        make_row("q001", "insufficient"),
        make_row("q002", "insufficient"),
        make_row("q003", "insufficient"),
    )

    metrics = compute_probe(control, probe, questions, chunks_by_id, {}, {})

    assert metrics.control_m1.answered == Ratio(1, 2)
    assert metrics.control_m1.all_in_scope == Ratio(1, 3)
    assert metrics.control_r_wrong == Ratio(1, 3)
    report = render_report(probe=metrics)
    assert "1/2 = 0,500" in report and "1/3 = 0,333" in report


def test_probe_control_error_rows_are_reported(make_row, chunks_by_id):
    questions = qs("q001", "q002", "q003")
    control = by_id(
        make_row("q001", "answered", cited=[D35K1]),
        make_row("q002", "error"),
        make_row("q003", "answered", cited=[D12K1]),
    )
    probe = by_id(
        make_row("q001", "insufficient"),
        make_row("q002", "insufficient"),
        make_row("q003", "insufficient"),
    )

    metrics = compute_probe(control, probe, questions, chunks_by_id, {}, {})

    assert metrics.control_errors_excluded == 1
    assert metrics.errors_excluded == 0  # no member of A has a probe error
    assert metrics.control_m1.all_in_scope == Ratio(2, 2)
    assert "Lần đối chứng: mọi mẫu số trừ 1 câu lỗi" in render_report(probe=metrics)


def test_probe_needs_both_runs_to_cover_the_questions(make_row, chunks_by_id):
    control = by_id(make_row("q001", "insufficient"))
    probe = by_id(make_row("q001", "insufficient"), make_row("q002", "insufficient"))

    with pytest.raises(IncompleteRunError):
        compute_probe(control, probe, qs("q001", "q002"), chunks_by_id, {}, {})


# --- report and command line ---------------------------------------------------------------------------


FORBIDDEN_PHRASES = ("đã xác minh", "chính xác 100")


def test_report_never_uses_forbidden_phrases(make_row, chunks_by_id):
    questions = qs("q001", "q002", "q003", "q005")
    answers = by_id(
        make_row("q001", "answered", cited=[D35K1]),
        make_row("q002", "answered", cited=[D36K2]),
        make_row("q003", "insufficient"),
        make_row("q005", "insufficient"),
    )
    claims = {("q001", 0): "ung_ho", ("q002", 0): "ung_ho"}
    relevance = {"q001": "dung", "q002": "dung"}
    correctness = {"q001": "dung", "q002": "thieu"}
    auto = compute_auto_metrics(questions, answers, chunks_by_id)
    report = render_report(
        auto,
        correctness=compute_correctness(questions, answers, chunks_by_id, correctness),
        support=compute_support(questions, answers, claims, relevance),
        thieu_sai=thieu_sai_all_supported(correctness, claims, answers),
    )
    probe = compute_probe(answers, answers, questions, chunks_by_id, claims, relevance)

    for text in (report, render_report(probe=probe)):
        assert text.strip()
        for phrase in FORBIDDEN_PHRASES:
            assert phrase not in text.casefold()
    assert "q002" in report  # listed: thieu with every claim supported


def write_inputs(tmp_path, make_row):
    questions = tmp_path / "questions.jsonl"
    questions.write_text(
        "\n".join(question_to_json(Q[qid]) for qid in ("q001", "q002", "q005")) + "\n",
        encoding="utf-8",
    )
    answers = tmp_path / "answers.jsonl"
    rows = [
        make_row("q001", "answered", cited=[D35K1]),
        make_row("q002", "answered", cited=[D36K2]),
        make_row("q005", "insufficient"),
    ]
    answers.write_text("".join(answer_line(row) + "\n" for row in rows), encoding="utf-8")
    return questions, answers


def verdict_line(question_id, kind, index, verdict):
    return json.dumps(
        {
            "question_id": question_id,
            "kind": kind,
            "index": index,
            "verdict": verdict,
            "reason": "Trích cụm từ giả lập.",
        },
        ensure_ascii=False,
    )


def test_main_writes_the_report_file_with_lf_endings_and_utf8(tmp_path, make_row, capsys):
    questions, answers = write_inputs(tmp_path, make_row)
    correctness = tmp_path / "correctness.jsonl"
    correctness.write_text(
        verdict_line("q001", "correctness", None, "dung")
        + "\n"
        + verdict_line("q002", "correctness", None, "sai")
        + "\n",
        encoding="utf-8",
    )
    support = tmp_path / "support.jsonl"
    support.write_text(
        "\n".join(
            [
                verdict_line("q001", "claim", 0, "ung_ho"),
                verdict_line("q001", "relevance", None, "dung"),
                verdict_line("q002", "claim", 0, "ung_ho"),
                verdict_line("q002", "relevance", None, "mot_phan"),
            ]
        )
        + "\r\n",
        encoding="utf-8-sig",
    )
    report_path = tmp_path / "out" / "report.txt"

    code = answer_metrics.main(
        [
            "--answers",
            str(answers),
            "--questions",
            str(questions),
            "--correctness",
            str(correctness),
            "--support",
            str(support),
            "--report",
            str(report_path),
        ]
    )

    assert code == 0
    raw = report_path.read_bytes()
    assert b"\r" not in raw
    text = raw.decode("utf-8")
    assert "Chỉ số" in text and "M5" in text and "M2" in text
    assert capsys.readouterr().out.replace("\r\n", "\n") == text


def test_main_runs_the_probe_with_a_control_file(tmp_path, make_row, capsys):
    questions, control = write_inputs(tmp_path, make_row)
    probe = tmp_path / "probe.jsonl"
    probe.write_text(
        "".join(
            answer_line(row) + "\n"
            for row in (
                make_row("q001", "insufficient"),
                make_row("q002", "insufficient"),
                make_row("q005", "insufficient"),
            )
        ),
        encoding="utf-8",
    )

    code = answer_metrics.main(
        ["--answers", str(probe), "--control", str(control), "--questions", str(questions)]
    )

    assert code == 0
    assert "P1" in capsys.readouterr().out


def test_main_names_a_missing_file_by_its_path(tmp_path, make_row, capsys):
    questions, _ = write_inputs(tmp_path, make_row)
    missing = tmp_path / "none.jsonl"

    code = answer_metrics.main(["--answers", str(missing), "--questions", str(questions)])

    err = capsys.readouterr().err
    assert code == 1
    assert str(missing) in err


def test_main_does_not_blame_the_chunk_file_for_a_non_utf8_answer_file(tmp_path, make_row, capsys):
    questions, answers = write_inputs(tmp_path, make_row)
    answers.write_bytes(b'{"id": "q001", "question": "\xff"}\n')

    code = answer_metrics.main(["--answers", str(answers), "--questions", str(questions)])

    err = capsys.readouterr().err
    assert code == 1
    assert "chunk" not in err
    assert "UTF-8" in err


def test_main_reports_a_problem_as_one_line(tmp_path, make_row, capsys):
    questions, answers = write_inputs(tmp_path, make_row)
    lines = answers.read_text(encoding="utf-8").splitlines()
    answers.write_text(lines[0] + "\n", encoding="utf-8")  # q002 and q005 have no row

    code = answer_metrics.main(["--answers", str(answers), "--questions", str(questions)])

    captured = capsys.readouterr()
    assert code == 1
    assert "q002" in captured.err
    assert "Traceback" not in captured.err
    assert len(captured.err.strip().splitlines()) == 1


def test_main_refuses_a_verdict_file_of_the_wrong_kind(tmp_path, make_row, capsys):
    questions, answers = write_inputs(tmp_path, make_row)
    wrong = tmp_path / "wrong.jsonl"
    wrong.write_text(verdict_line("q001", "claim", 0, "ung_ho") + "\n", encoding="utf-8")

    code = answer_metrics.main(
        [
            "--answers",
            str(answers),
            "--questions",
            str(questions),
            "--correctness",
            str(wrong),
        ]
    )

    assert code == 1
    assert str(wrong) in capsys.readouterr().err


def test_main_prints_vietnamese_on_a_cp1252_console(tmp_path, make_row, monkeypatch):
    questions, answers = write_inputs(tmp_path, make_row)
    console_out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    console_err = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console_out)
    monkeypatch.setattr(sys, "stderr", console_err)

    code = answer_metrics.main(["--answers", str(answers), "--questions", str(questions)])
    # A second call with a missing file still gives one line on the error stream.
    missing = answer_metrics.main(
        ["--answers", str(tmp_path / "none.jsonl"), "--questions", str(questions)]
    )

    console_out.flush()
    console_err.flush()
    shown = console_out.buffer.getvalue().decode("utf-8")
    assert code == 0
    assert "Chỉ số tự động" in shown
    assert missing == 1
    assert console_err.buffer.getvalue().decode("utf-8").strip()
    assert format_score(0.5) == "0,500"

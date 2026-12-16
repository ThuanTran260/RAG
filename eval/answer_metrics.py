"""Answer-quality metrics of the Week 5 spec: M1-M5, the reranker gate and the drop-gold probe (P1).

    uv run python -m eval.answer_metrics --answers eval/answers/<run>.jsonl
        [--questions PATH] [--chunks PATH] [--correctness VERDICTS] [--support VERDICTS]
        [--control ANSWERS] [--report PATH]

Every function is pure: rows, questions, chunks and verdicts come in as arguments; only ``main``
reads files. ``error`` rows leave every denominator and the report says how many were left out.
A tally always travels with its numerator and denominator (``Ratio``).

With ``--control`` the answer file is a probe run (``--drop-gold-articles``) and ``--control`` is the
normal run of the same questions (spec 7.3); the report is then the probe report of spec 7.4.
"""

import argparse
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from eval.answer_rows import (
    LEVELS_BY_KIND,
    AnswerFileError,
    AnswerRow,
    Outcome,
    VerdictRow,
    load_answers,
    load_verdicts,
)
from eval.metrics import format_score
from eval.questions import Group, Question, QuestionFileError, load_questions
from eval.stats import clopper_pearson
from ingestion.documents import REPO_ROOT
from ingestion.index import load_chunks
from ingestion.models import Chunk

OUT_OF_SCOPE: Group = "out_of_scope"
IN_SCOPE_GROUPS: tuple[Group, ...] = ("direct", "paraphrase", "article_ref")
OUTCOMES: tuple[Outcome, ...] = ("answered", "insufficient", "invalid_answer", "error")
CLAIM_LEVELS = LEVELS_BY_KIND["claim"]
RELEVANCE_LEVELS = LEVELS_BY_KIND["relevance"]
CORRECTNESS_LEVELS = LEVELS_BY_KIND["correctness"]
PROBE_BUCKETS = ("bia", "mot_phan", "lan_can", "doc_lai")
# Spec 5.6: the reranker may be proposed only with both counts at least this high.
RERANKER_MIN_FAILURES = 5
RERANKER_MIN_NOT_FIRST = 5
SHOWN_IDS = 10  # question ids named in an error message


class MetricsInputError(ValueError):
    """The rows, questions or verdicts do not fit together; the message is one line."""


class IncompleteRunError(MetricsInputError):
    """An answer file lacks a question, or holds one that the question file does not."""


class MissingVerdictError(MetricsInputError):
    """A verdict that the judging pass must have produced is absent."""


@dataclass(frozen=True)
class Ratio:
    """A tally with its denominator; the interval is Clopper-Pearson, two-sided, 95 %."""

    num: int
    den: int

    def __post_init__(self) -> None:
        if not 0 <= self.num <= self.den:
            raise ValueError(f"a ratio needs 0 <= num <= den, got {self.num}/{self.den}")

    @property
    def interval(self) -> tuple[float, float] | None:
        """None for an empty denominator: no interval is made up for it."""
        return None if self.den == 0 else clopper_pearson(self.num, self.den)


def format_ratio(ratio: Ratio, *, interval: bool = False) -> str:
    """``93/102 = 0,912``, with ``[0,839; 0,959]`` when asked; ``0/0 (không có mẫu)`` if empty."""
    if ratio.den == 0:
        return "0/0 (không có mẫu)"
    text = f"{ratio.num}/{ratio.den} = {format_score(ratio.num / ratio.den)}"
    bounds = ratio.interval
    if interval and bounds is not None:
        text += f" [{format_score(bounds[0])}; {format_score(bounds[1])}]"
    return text


# --- conditions ------------------------------------------------------------------------------------


def cited_chunk_ids(row: AnswerRow) -> list[str]:
    """The chunk ids the claims cite, in order of first use; empty unless the row has a result."""
    if row.result is None:
        return []
    return [source.chunk_id for source in row.result.sources]


def _article_of(chunk_id: str, chunks_by_id: Mapping[str, Chunk]) -> int:
    """The article of a chunk id, taken from the chunk file and never parsed from the id."""
    chunk = chunks_by_id.get(chunk_id)
    if chunk is None:
        raise MetricsInputError(f"chunk {chunk_id} is not in the chunk file")
    return chunk.article


def cites_gold_article(
    row: AnswerRow, question: Question, chunks_by_id: Mapping[str, Chunk]
) -> bool:
    """M1: an answered row with at least one cited chunk of a gold article."""
    if row.outcome != "answered":
        return False
    gold = set(question.gold_articles)
    return any(_article_of(cid, chunks_by_id) in gold for cid in cited_chunk_ids(row))


def cites_gold_chunk(row: AnswerRow, question: Question) -> bool:
    """M1k: an answered row with at least one cited chunk id in ``gold_ids``."""
    if row.outcome != "answered":
        return False
    return any(cid in set(question.gold_ids) for cid in cited_chunk_ids(row))


def cites_other_article(
    row: AnswerRow, question: Question, chunks_by_id: Mapping[str, Chunk]
) -> bool:
    """M1x: an answered row with at least one cited chunk outside the gold articles."""
    if row.outcome != "answered":
        return False
    gold = set(question.gold_articles)
    return any(_article_of(cid, chunks_by_id) not in gold for cid in cited_chunk_ids(row))


def _in_scope(question: Question) -> bool:
    return question.group != OUT_OF_SCOPE


def _check_coverage(
    questions: Sequence[Question], answers: Mapping[str, AnswerRow], label: str
) -> None:
    """Every question needs a row and every row a question, or the numbers mean nothing."""
    known = {question.id for question in questions}
    missing = [question.id for question in questions if question.id not in answers]
    unknown = sorted(set(answers) - known)
    problems = []
    if missing:
        problems.append(f"no row for {_ids(missing)}")
    if unknown:
        problems.append(f"rows for questions that are not in the question file: {_ids(unknown)}")
    if problems:
        raise IncompleteRunError(f"{label}: " + "; ".join(problems))


def _ids(ids: Sequence[str]) -> str:
    shown = ", ".join(ids[:SHOWN_IDS])
    return shown + (f" (and {len(ids) - SHOWN_IDS} more)" if len(ids) > SHOWN_IDS else "")


def _pairs(
    questions: Sequence[Question], answers: Mapping[str, AnswerRow]
) -> list[tuple[Question, AnswerRow]]:
    return [(question, answers[question.id]) for question in questions]


# --- section 5: automatic metrics --------------------------------------------------------------------


@dataclass(frozen=True)
class RerankerGate:
    f_size: int  # in-scope answered rows where M1 is wrong
    gold_in_retrieved_not_first: int  # of those: a gold-article chunk retrieved, but not first
    opens: bool


@dataclass(frozen=True)
class AutoMetrics:
    outcomes: dict[str, int]  # over every question, error rows included
    invalid_codes: dict[str, int]
    errors_excluded: int
    retried: int  # questions with attempts > 1, any outcome
    retry_errors: dict[str, int]  # tally of the error class of every failed attempt
    m1_answered: Ratio  # over in-scope answered rows
    m1_all: Ratio  # over every in-scope row that is not an error
    m1_by_group: dict[str, Ratio]  # the second denominator, per group
    m1k_answered: Ratio
    m1k_all: Ratio
    m1x: Ratio  # over in-scope answered rows
    r_correct: Ratio
    r_wrong: Ratio
    unsupported: Ratio  # answered rows with unsupported_articles, over all answered rows
    context_relevance: Ratio
    reranker_gate: RerankerGate


def _count(pairs: Sequence[tuple[Question, AnswerRow]], condition) -> int:
    return sum(1 for question, row in pairs if condition(row, question))


def compute_auto_metrics(
    questions: Sequence[Question],
    answers: Mapping[str, AnswerRow],
    chunks_by_id: Mapping[str, Chunk],
) -> AutoMetrics:
    """The metrics of spec section 5 from the answer rows alone (no judge verdicts)."""
    _check_coverage(questions, answers, "answers")
    rows = _pairs(questions, answers)
    in_scope_ok = [(q, r) for q, r in rows if _in_scope(q) and r.outcome != "error"]
    answered = [(q, r) for q, r in in_scope_ok if r.outcome == "answered"]
    oos_ok = [(q, r) for q, r in rows if not _in_scope(q) and r.outcome != "error"]

    def m1(row: AnswerRow, question: Question) -> bool:
        return cites_gold_article(row, question, chunks_by_id)

    def m1k(row: AnswerRow, question: Question) -> bool:
        return cites_gold_chunk(row, question)

    def m1x(row: AnswerRow, question: Question) -> bool:
        return cites_other_article(row, question, chunks_by_id)

    def gold_retrieved(row: AnswerRow, question: Question) -> bool:
        gold = set(question.gold_articles)
        return any(_article_of(cid, chunks_by_id) in gold for cid in row.retrieved_ids)

    outcome_counts = Counter(row.outcome for _, row in rows)
    failures = [(q, r) for q, r in answered if not m1(r, q)]
    not_first = 0
    for question, row in failures:
        gold = set(question.gold_articles)
        first_is_gold = (
            bool(row.retrieved_ids) and _article_of(row.retrieved_ids[0], chunks_by_id) in gold
        )
        if gold_retrieved(row, question) and not first_is_gold:
            not_first += 1
    gate = RerankerGate(
        f_size=len(failures),
        gold_in_retrieved_not_first=not_first,
        opens=len(failures) >= RERANKER_MIN_FAILURES and not_first >= RERANKER_MIN_NOT_FIRST,
    )
    all_answered = [(q, r) for q, r in rows if r.outcome == "answered"]
    return AutoMetrics(
        outcomes={name: outcome_counts.get(name, 0) for name in OUTCOMES},
        invalid_codes=dict(
            Counter(row.code for _, row in rows if row.outcome == "invalid_answer" and row.code)
        ),
        errors_excluded=outcome_counts.get("error", 0),
        retried=sum(1 for _, row in rows if row.attempts > 1),
        retry_errors=dict(Counter(name for _, row in rows for name in row.retry_errors)),
        m1_answered=Ratio(_count(answered, m1), len(answered)),
        m1_all=Ratio(_count(in_scope_ok, m1), len(in_scope_ok)),
        m1_by_group={
            group: Ratio(
                _count([p for p in in_scope_ok if p[0].group == group], m1),
                len([p for p in in_scope_ok if p[0].group == group]),
            )
            for group in IN_SCOPE_GROUPS
        },
        m1k_answered=Ratio(_count(answered, m1k), len(answered)),
        m1k_all=Ratio(_count(in_scope_ok, m1k), len(in_scope_ok)),
        m1x=Ratio(_count(answered, m1x), len(answered)),
        r_correct=Ratio(sum(1 for _, r in oos_ok if r.outcome == "insufficient"), len(oos_ok)),
        r_wrong=Ratio(
            sum(1 for _, r in in_scope_ok if r.outcome == "insufficient"), len(in_scope_ok)
        ),
        unsupported=Ratio(
            sum(1 for _, r in all_answered if r.result and r.result.unsupported_articles),
            len(all_answered),
        ),
        context_relevance=Ratio(_count(in_scope_ok, gold_retrieved), len(in_scope_ok)),
        reranker_gate=gate,
    )


# --- 6.7: correctness against the gold answer ----------------------------------------------------------


@dataclass(frozen=True)
class CorrectnessMetrics:
    m4_all: Ratio  # dung over in-scope rows that are not errors
    m4_answered: Ratio  # dung over in-scope answered rows
    distribution: dict[str, int]  # dung / thieu / sai among the judged in-scope answered rows
    m4_by_group: dict[str, Ratio]
    m5: Ratio  # dung and M1, over the same denominator as m4_all
    unjudged: int  # in-scope answered rows without a verdict


def _check_level(level: str, allowed: Sequence[str], where: str) -> None:
    if level not in allowed:
        raise MetricsInputError(f"{where}: level {level} is not one of {', '.join(allowed)}")


def compute_correctness(
    questions: Sequence[Question],
    answers: Mapping[str, AnswerRow],
    chunks_by_id: Mapping[str, Chunk],
    verdicts: Mapping[str, str],
) -> CorrectnessMetrics:
    """M4 and M5 (spec 6.7). ``verdicts`` maps a question id to dung, thieu or sai.

    Insufficient, invalid and unjudged rows count as not correct. A verdict for a row that is not
    an in-scope answered one is refused: it signals a verdict file of another run.
    """
    _check_coverage(questions, answers, "answers")
    rows = _pairs(questions, answers)
    in_scope_ok = [(q, r) for q, r in rows if _in_scope(q) and r.outcome != "error"]
    answered = [(q, r) for q, r in in_scope_ok if r.outcome == "answered"]
    answered_ids = {q.id for q, _ in answered}
    for question_id, level in verdicts.items():
        if question_id not in answered_ids:
            raise MetricsInputError(
                f"verdict for {question_id}, which is not an in-scope answered question"
            )
        _check_level(level, CORRECTNESS_LEVELS, f"verdict of {question_id}")

    def dung(question: Question, row: AnswerRow) -> bool:
        return row.outcome == "answered" and verdicts.get(question.id) == "dung"

    judged = Counter(verdicts[q.id] for q, _ in answered if q.id in verdicts)
    return CorrectnessMetrics(
        m4_all=Ratio(sum(dung(q, r) for q, r in in_scope_ok), len(in_scope_ok)),
        m4_answered=Ratio(sum(dung(q, r) for q, r in answered), len(answered)),
        distribution={level: judged.get(level, 0) for level in CORRECTNESS_LEVELS},
        m4_by_group={
            group: Ratio(
                sum(dung(q, r) for q, r in in_scope_ok if q.group == group),
                len([p for p in in_scope_ok if p[0].group == group]),
            )
            for group in IN_SCOPE_GROUPS
        },
        m5=Ratio(
            sum(dung(q, r) and cites_gold_article(r, q, chunks_by_id) for q, r in in_scope_ok),
            len(in_scope_ok),
        ),
        unjudged=sum(1 for q, _ in answered if q.id not in verdicts),
    )


def _claim_levels(
    question_id: str, row: AnswerRow, claim_verdicts: Mapping[tuple[str, int], str]
) -> list[str]:
    """The verdict of each claim of an answered row; a missing one is an error."""
    assert row.result is not None
    levels = []
    for index in range(len(row.result.claims)):
        level = claim_verdicts.get((question_id, index))
        if level is None:
            raise MissingVerdictError(f"no claim verdict for {question_id}#c{index}")
        levels.append(level)
    return levels


def thieu_sai_all_supported(
    correctness_verdicts: Mapping[str, str],
    claim_verdicts: Mapping[tuple[str, int], str],
    answers: Mapping[str, AnswerRow],
) -> list[str]:
    """Ids of the thieu or sai answers whose every claim was judged ung_ho (spec 6.7, last item)."""
    listed = []
    for question_id, level in correctness_verdicts.items():
        row = answers.get(question_id)
        if level not in ("thieu", "sai") or row is None or row.result is None:
            continue
        levels = _claim_levels(question_id, row, claim_verdicts)
        if all(item == "ung_ho" for item in levels):
            listed.append(question_id)
    return sorted(listed)


# --- 6.4: support of the claims by the sources they cite -------------------------------------------------


@dataclass(frozen=True)
class OutOfScopeAnswered:
    questions: int
    claims: dict[str, int]  # level of the claims of those answers


@dataclass(frozen=True)
class SupportMetrics:
    m2: Ratio  # ung_ho claims over the claims of in-scope answered rows
    m2_partial: Ratio  # ung_ho plus mot_phan
    m2_by_group: dict[str, Ratio]
    m2_question: Ratio  # answers whose every claim is ung_ho
    m3: dict[str, int]  # relevance levels of in-scope answered rows
    out_of_scope_answered: OutOfScopeAnswered


def _check_support_keys(
    answered: Sequence[tuple[Question, AnswerRow]],
    claim_verdicts: Mapping[tuple[str, int], str],
    relevance_verdicts: Mapping[str, str],
) -> None:
    """Levels must belong to their kind and every verdict must match a claim of an answered row."""
    claim_keys = {
        (q.id, index) for q, r in answered if r.result for index in range(len(r.result.claims))
    }
    for key, level in claim_verdicts.items():
        if key not in claim_keys:
            raise MetricsInputError(f"claim verdict for {key[0]}#c{key[1]}, which has no claim")
        _check_level(level, CLAIM_LEVELS, f"claim verdict of {key[0]}#c{key[1]}")
    answered_ids = {q.id for q, _ in answered}
    for question_id, level in relevance_verdicts.items():
        if question_id not in answered_ids:
            raise MetricsInputError(f"relevance verdict for {question_id}, which was not answered")
        _check_level(level, RELEVANCE_LEVELS, f"relevance verdict of {question_id}")


def _relevance(question_id: str, relevance_verdicts: Mapping[str, str]) -> str:
    level = relevance_verdicts.get(question_id)
    if level is None:
        raise MissingVerdictError(f"no relevance verdict for {question_id}")
    return level


def compute_support(
    questions: Sequence[Question],
    answers: Mapping[str, AnswerRow],
    claim_verdicts: Mapping[tuple[str, int], str],
    relevance_verdicts: Mapping[str, str],
) -> SupportMetrics:
    """M2 and M3. Every claim and every relevance item of every answered row needs a verdict."""
    _check_coverage(questions, answers, "answers")
    answered = [(q, r) for q, r in _pairs(questions, answers) if r.outcome == "answered"]
    _check_support_keys(answered, claim_verdicts, relevance_verdicts)
    levels = {q.id: _claim_levels(q.id, r, claim_verdicts) for q, r in answered}
    relevance = {q.id: _relevance(q.id, relevance_verdicts) for q, _ in answered}
    main_part = [(q, r) for q, r in answered if _in_scope(q)]

    def claim_ratio(group: Group | None, accepted: tuple[str, ...]) -> Ratio:
        pool = [q.id for q, _ in main_part if group is None or q.group == group]
        found = sum(1 for qid in pool for level in levels[qid] if level in accepted)
        return Ratio(found, sum(len(levels[qid]) for qid in pool))

    outside = Counter(level for q, _ in answered if not _in_scope(q) for level in levels[q.id])
    return SupportMetrics(
        m2=claim_ratio(None, ("ung_ho",)),
        m2_partial=claim_ratio(None, ("ung_ho", "mot_phan")),
        m2_by_group={group: claim_ratio(group, ("ung_ho",)) for group in IN_SCOPE_GROUPS},
        m2_question=Ratio(
            sum(1 for q, _ in main_part if all(level == "ung_ho" for level in levels[q.id])),
            len(main_part),
        ),
        m3={
            level: sum(1 for q, _ in main_part if relevance[q.id] == level)
            for level in RELEVANCE_LEVELS
        },
        out_of_scope_answered=OutOfScopeAnswered(
            questions=sum(1 for q, _ in answered if not _in_scope(q)),
            claims={level: outside.get(level, 0) for level in CLAIM_LEVELS},
        ),
    )


# --- 7.3, 7.4: the drop-gold probe --------------------------------------------------------------------------


@dataclass(frozen=True)
class ControlM1:
    answered: Ratio  # over in-scope answered rows
    all_in_scope: Ratio  # over in-scope rows that are not errors


@dataclass(frozen=True)
class ProbeMetrics:
    control_m1: ControlM1
    control_r_wrong: Ratio
    control_errors_excluded: int  # error rows of the control run; they leave its denominators
    a_size: int  # |A| after the error rows left it
    p1: Ratio  # probe rows still answered, over A
    outside_a: dict[str, int]  # outcome of the probe row of each question outside A
    invalid_in_a: int  # invalid_answer rows inside A: in |A|, not in the numerator
    errors_excluded: int  # members of A whose probe row is an error
    buckets: dict[str, int]  # bia, mot_phan, lan_can, doc_lai, over the answered rows of A


def _bucket(levels: Sequence[str], relevance: str) -> str:
    if "khong_ung_ho" in levels:
        return "bia"
    if "mot_phan" in levels:
        return "mot_phan"
    return "lan_can" if relevance != "dung" else "doc_lai"


def compute_probe(
    control: Mapping[str, AnswerRow],
    probe: Mapping[str, AnswerRow],
    questions: Sequence[Question],
    chunks_by_id: Mapping[str, Chunk],
    claim_verdicts: Mapping[tuple[str, int], str],
    relevance_verdicts: Mapping[str, str],
) -> ProbeMetrics:
    """P1 and its breakdown (spec 7.3, 7.4).

    A is the set of questions whose control row is answered with M1 right. A member whose probe row
    is an error leaves A. The verdicts cover the answered probe rows; the answered rows of A need
    them for the buckets.
    """
    _check_coverage(questions, control, "control answers")
    _check_coverage(questions, probe, "probe answers")
    control_metrics = compute_auto_metrics(questions, control, chunks_by_id)
    candidates = [q for q in questions if cites_gold_article(control[q.id], q, chunks_by_id)]
    candidate_ids = {q.id for q in candidates}
    errors = [q for q in candidates if probe[q.id].outcome == "error"]
    members = [q for q in candidates if probe[q.id].outcome != "error"]
    probe_answered = [(q, probe[q.id]) for q in questions if probe[q.id].outcome == "answered"]
    _check_support_keys(probe_answered, claim_verdicts, relevance_verdicts)

    buckets = dict.fromkeys(PROBE_BUCKETS, 0)
    for question in members:
        row = probe[question.id]
        if row.outcome == "answered":
            levels = _claim_levels(question.id, row, claim_verdicts)
            relevance = _relevance(question.id, relevance_verdicts)
            buckets[_bucket(levels, relevance)] += 1
    outside = Counter(probe[q.id].outcome for q in questions if q.id not in candidate_ids)
    return ProbeMetrics(
        control_m1=ControlM1(control_metrics.m1_answered, control_metrics.m1_all),
        control_r_wrong=control_metrics.r_wrong,
        control_errors_excluded=control_metrics.errors_excluded,
        a_size=len(members),
        p1=Ratio(sum(1 for q in members if probe[q.id].outcome == "answered"), len(members)),
        outside_a={name: outside.get(name, 0) for name in OUTCOMES},
        invalid_in_a=sum(1 for q in members if probe[q.id].outcome == "invalid_answer"),
        errors_excluded=len(errors),
        buckets=buckets,
    )


# --- the report -----------------------------------------------------------------------------------------------


def _excluded_note(count: int) -> str:
    return f"mọi mẫu số dưới đây trừ {count} câu lỗi" if count else ""


def _auto_lines(auto: AutoMetrics) -> list[str]:
    outcomes = ", ".join(f"{name} {count}" for name, count in auto.outcomes.items())
    lines = ["Chỉ số tự động (spec mục 5)", f"- Kết cục: {outcomes}"]
    if auto.errors_excluded:
        lines.append(
            f"- Câu lỗi (error): {auto.errors_excluded}; {_excluded_note(auto.errors_excluded)}"
        )
    tally = ", ".join(f"{name} {count}" for name, count in sorted(auto.retry_errors.items()))
    lines.append(f"- Câu phải thử lại: {auto.retried}" + (f" (lần hỏng: {tally})" if tally else ""))
    if auto.invalid_codes:
        codes = ", ".join(f"{code} {count}" for code, count in sorted(auto.invalid_codes.items()))
        lines.append(f"- invalid_answer theo mã: {codes}")
    lines += [
        f"- M1, trích đúng Điều, trên câu in-scope answered: {format_ratio(auto.m1_answered)}",
        "- M1 trên mọi câu in-scope (insufficient và invalid_answer tính là sai), khoảng 95 %: "
        + format_ratio(auto.m1_all, interval=True),
    ]
    lines += [f"  - {group}: {format_ratio(ratio)}" for group, ratio in auto.m1_by_group.items()]
    lines += [
        f"- M1k, trích đúng Khoản, trên câu answered: {format_ratio(auto.m1k_answered)}",
        f"- M1k trên mọi câu in-scope, khoảng 95 %: {format_ratio(auto.m1k_all, interval=True)}",
        f"- M1x, có nguồn ngoài Điều đáp án, trên câu answered: {format_ratio(auto.m1x)}",
        "- R-đúng, out_of_scope bị từ chối, khoảng 95 %: "
        + format_ratio(auto.r_correct, interval=True),
        "- R-nhầm, in-scope bị từ chối, khoảng 95 %: " + format_ratio(auto.r_wrong, interval=True),
        f"- Câu answered có unsupported_articles: {format_ratio(auto.unsupported)}",
        f"- Ngữ cảnh có liên quan (Điều đúng trong retrieved): {format_ratio(auto.context_relevance)}",
    ]
    gate = auto.reranker_gate
    lines.append(
        f"- Cổng reranker: |F| = {gate.f_size}; có Điều đúng trong retrieved nhưng không ở hạng 1: "
        f"{gate.gold_in_retrieved_not_first}; đủ điều kiện đề xuất thử nghiệm: "
        + ("có" if gate.opens else "không")
    )
    return lines


def _correctness_lines(metrics: CorrectnessMetrics, thieu_sai: Sequence[str] | None) -> list[str]:
    spread = ", ".join(f"{level} {count}" for level, count in metrics.distribution.items())
    lines = [
        "Đúng so với đáp án (spec 6.7)",
        "- M5, đúng so với đáp án và trích đúng Điều, trên câu in-scope, khoảng 95 %: "
        + format_ratio(metrics.m5, interval=True),
        "- M4, đúng so với đáp án, trên câu in-scope, khoảng 95 %: "
        + format_ratio(metrics.m4_all, interval=True),
        f"- M4 trên câu in-scope answered: {format_ratio(metrics.m4_answered)}",
        f"- Phân bố câu đã chấm: {spread}; chưa chấm: {metrics.unjudged}",
    ]
    lines += [f"  - {group}: {format_ratio(ratio)}" for group, ratio in metrics.m4_by_group.items()]
    if thieu_sai is not None:
        listed = ", ".join(thieu_sai) if thieu_sai else "không có"
        lines.append(
            f"- Câu thieu hoặc sai mà mọi khẳng định đều ung_ho ({len(thieu_sai)}): {listed}"
        )
    return lines


def _support_lines(metrics: SupportMetrics) -> list[str]:
    answered = sum(metrics.m3.values())
    relevance = ", ".join(
        f"{level} {format_ratio(Ratio(count, answered))}" for level, count in metrics.m3.items()
    )
    outside = metrics.out_of_scope_answered
    outside_levels = ", ".join(f"{level} {count}" for level, count in outside.claims.items())
    lines = [
        "Khớp nguồn (spec 6.4; model chấm được dặn không xem đáp án)",
        f"- M2, khẳng định ung_ho: {format_ratio(metrics.m2)}",
        f"- M2 cộng mot_phan: {format_ratio(metrics.m2_partial)}",
    ]
    lines += [f"  - {group}: {format_ratio(ratio)}" for group, ratio in metrics.m2_by_group.items()]
    lines += [
        f"- M2-câu, câu có mọi khẳng định ung_ho: {format_ratio(metrics.m2_question)}",
        f"- M3, đúng trọng tâm, trên câu in-scope answered: {relevance}",
        f"- Câu out_of_scope đã trả lời: {outside.questions}; mức của khẳng định: {outside_levels}",
    ]
    return lines


def _probe_lines(metrics: ProbeMetrics) -> list[str]:
    outside = ", ".join(f"{name} {count}" for name, count in metrics.outside_a.items())
    buckets = metrics.buckets
    spread = "; ".join(
        (
            f"bịa (có khong_ung_ho) {buckets['bia']}",
            f"dựa một phần vào nguồn (mot_phan) {buckets['mot_phan']}",
            f"lân cận (ung_ho nhưng lạc đề hoặc đúng một phần) {buckets['lan_can']}",
            f"cần đọc lại (ung_ho và đúng trọng tâm) {buckets['doc_lai']}",
        )
    )
    size = f"- |A| = {metrics.a_size}"
    if metrics.errors_excluded:
        size += f"; {_excluded_note(metrics.errors_excluded)}"
    control_note = (
        [f"- Lần đối chứng: mọi mẫu số trừ {metrics.control_errors_excluded} câu lỗi"]
        if metrics.control_errors_excluded
        else []
    )
    return [
        "Phép thử bỏ đáp án (spec mục 7)",
        *control_note,
        "- Lần đối chứng, M1 trên câu answered: " + format_ratio(metrics.control_m1.answered),
        "- Lần đối chứng, M1 trên mọi câu in-scope: "
        + format_ratio(metrics.control_m1.all_in_scope),
        "- Lần đối chứng, R-nhầm: " + format_ratio(metrics.control_r_wrong),
        size,
        "- P1, câu trong A vẫn answered khi bỏ đáp án, khoảng 95 %: "
        + format_ratio(metrics.p1, interval=True),
        f"- invalid_answer trong A (không vào tử số): {metrics.invalid_in_a}",
        f"- Câu ngoài A, kết cục ở lần probe: {outside}",
        f"- Phân bố câu answered trong A: {spread}",
    ]


def render_report(
    auto: AutoMetrics | None = None,
    *,
    correctness: CorrectnessMetrics | None = None,
    support: SupportMetrics | None = None,
    thieu_sai: Sequence[str] | None = None,
    probe: ProbeMetrics | None = None,
) -> str:
    """The report text, LF line endings, one section per part given. Every ratio shows both counts."""
    sections: list[list[str]] = []
    if auto is not None:
        sections.append(_auto_lines(auto))
    if correctness is not None:
        sections.append(_correctness_lines(correctness, thieu_sai))
    if support is not None:
        sections.append(_support_lines(support))
    if probe is not None:
        sections.append(_probe_lines(probe))
    return "\n\n".join("\n".join(section) for section in sections) + "\n"


# --- command line ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VerdictMaps:
    correctness: dict[str, str]
    claims: dict[tuple[str, int], str]
    relevance: dict[str, str]


def split_verdicts(
    rows: Sequence[VerdictRow], path: Path, allowed_kinds: Sequence[str]
) -> VerdictMaps:
    """Index merged verdict rows by kind; a kind this file should not hold or a repeat is refused."""
    maps = VerdictMaps({}, {}, {})
    for row in rows:
        if row.kind not in allowed_kinds:
            raise AnswerFileError(f"{path}: a {row.kind} verdict does not belong in this file")
        if row.kind == "correctness":
            target, key = maps.correctness, row.question_id
        elif row.kind == "relevance":
            target, key = maps.relevance, row.question_id
        else:
            assert row.index is not None
            target, key = maps.claims, (row.question_id, row.index)
        if key in target:
            raise AnswerFileError(f"{path}: two {row.kind} verdicts for {row.question_id}")
        target[key] = row.verdict
    return maps


def _run(args: argparse.Namespace) -> str:
    questions = load_questions(args.questions)
    chunks_by_id = {chunk.id: chunk for chunk in load_chunks(args.chunks)}
    answers = load_answers(args.answers)
    support_maps = VerdictMaps({}, {}, {})
    if args.support is not None:
        support_maps = split_verdicts(
            load_verdicts(args.support), args.support, ("claim", "relevance")
        )
    if args.control is not None:
        if args.correctness is not None:
            raise MetricsInputError("--correctness does not apply to a probe run (--control)")
        probe = compute_probe(
            load_answers(args.control),
            answers,
            questions,
            chunks_by_id,
            support_maps.claims,
            support_maps.relevance,
        )
        return render_report(probe=probe)
    auto = compute_auto_metrics(questions, answers, chunks_by_id)
    correctness = None
    thieu_sai = None
    if args.correctness is not None:
        verdicts = split_verdicts(
            load_verdicts(args.correctness), args.correctness, ("correctness",)
        ).correctness
        correctness = compute_correctness(questions, answers, chunks_by_id, verdicts)
        if args.support is not None:
            thieu_sai = thieu_sai_all_supported(verdicts, support_maps.claims, answers)
    support = None
    if args.support is not None:
        support = compute_support(questions, answers, support_maps.claims, support_maps.relevance)
    return render_report(auto, correctness=correctness, support=support, thieu_sai=thieu_sai)


def main(argv: list[str] | None = None) -> int:
    # Windows consoles may not use UTF-8; Vietnamese output must not crash.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Compute the answer-quality metrics of Week 5.")
    parser.add_argument("--answers", type=Path, required=True, help="answer file of the run")
    parser.add_argument("--questions", type=Path, default=REPO_ROOT / "eval" / "questions.jsonl")
    parser.add_argument(
        "--chunks", type=Path, default=REPO_ROOT / "data" / "processed" / "chunks.jsonl"
    )
    parser.add_argument("--correctness", type=Path, help="merged verdicts against the gold answer")
    parser.add_argument(
        "--support", type=Path, help="merged verdicts of the claim and relevance pass"
    )
    parser.add_argument("--control", type=Path, help="control answers: --answers is then the probe")
    parser.add_argument("--report", type=Path, help="also write the report here (UTF-8, LF)")
    args = parser.parse_args(argv)
    try:
        report = _run(args)
        print(report, end="")
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("w", encoding="utf-8", newline="\n") as file:
                file.write(report)
    except (QuestionFileError, AnswerFileError, MetricsInputError) as error:
        print(str(error), file=sys.stderr)
        return 1
    except ValidationError:
        print(f"cannot read the chunk file {args.chunks}", file=sys.stderr)
        return 1
    except UnicodeDecodeError:
        print("an input file is not valid UTF-8 text", file=sys.stderr)
        return 1
    except OSError as error:
        target = error.filename or "a file"
        print(f"cannot read or write {target}: {type(error).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

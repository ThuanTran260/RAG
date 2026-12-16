import hashlib
import json

import pytest
from pydantic import ValidationError

from app.rag.generate import generate
from eval.answer_rows import (
    LEVELS_BY_KIND,
    AnswerFileError,
    AnswerRow,
    VerdictRow,
    answer_line,
    load_answers,
    load_verdicts,
    sha256_file,
)

DOC = "45-2019-QH14"
D35K1 = f"{DOC}:d35:k1"
D35K2 = f"{DOC}:d35:k2"
NGUOI = "Người lao động có quyền đơn phương chấm dứt hợp đồng lao động."


@pytest.fixture
def make_result(contexts_for, make_fake_llm_client):
    def _make(status="answered"):
        if status == "answered":
            reply = json.dumps(
                {"status": "answered", "claims": [{"text": NGUOI, "sources": ["S1"]}]},
                ensure_ascii=False,
            )
        else:
            reply = json.dumps({"status": "insufficient", "claims": []})
        return generate("Câu hỏi giả lập?", contexts_for([D35K1]), make_fake_llm_client(reply))

    return _make


@pytest.fixture
def make_row(make_result):
    """A valid row of the given outcome; keyword arguments override single fields."""

    def _make(outcome="answered", **overrides):
        fields = {
            "id": "q001",
            "question": "Câu hỏi giả lập?",
            "outcome": outcome,
            "attempts": 1,
            "retry_errors": [],
            "code": None,
            "error": None,
            "retrieved_ids": [D35K1],
            "result": None,
        }
        if outcome in ("answered", "insufficient"):
            fields["result"] = make_result(outcome)
        elif outcome == "invalid_answer":
            fields["code"] = "not_json"
        else:
            fields["error"] = "LLMUnavailableError"
        fields.update(overrides)
        return AnswerRow(**fields)

    return _make


def write_lines(path, rows, *, bom=False, newline="\n"):
    text = "".join(f"{answer_line(row)}{newline}" for row in rows)
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))


# --- AnswerRow ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("outcome", "override"),
    [
        ("answered", {"result": None}),
        ("answered", {"code": "schema"}),
        ("answered", {"error": "LLMUnavailableError"}),
        ("insufficient", {"result": None}),
        ("insufficient", {"error": "LLMUnavailableError"}),
        ("invalid_answer", {"code": None}),
        ("invalid_answer", {"error": "LLMUnavailableError"}),
        ("error", {"error": None}),
        ("error", {"code": "schema"}),
    ],
)
def test_answer_row_requires_fields_that_match_the_outcome(make_row, outcome, override):
    make_row(outcome)  # the untouched row is valid

    with pytest.raises(ValidationError):
        make_row(outcome, **override)


def test_answer_row_rejects_a_result_whose_status_differs_from_the_outcome(make_row, make_result):
    with pytest.raises(ValidationError):
        make_row("answered", result=make_result("insufficient"))
    with pytest.raises(ValidationError):
        make_row("invalid_answer", result=make_result("answered"))
    with pytest.raises(ValidationError):
        make_row("error", result=make_result("answered"))


def test_answer_row_needs_at_least_one_attempt_and_forbids_extra_fields(make_row):
    with pytest.raises(ValidationError):
        make_row("answered", attempts=0)
    with pytest.raises(ValidationError):
        AnswerRow.model_validate({**make_row("error").model_dump(), "surprise": 1})


def test_answer_row_round_trips_a_generation_result_with_vietnamese(make_row):
    row = make_row("answered", retrieved_ids=[D35K1, D35K2])

    line = answer_line(row)

    assert "\n" not in line
    assert "Người" in line
    assert "\\u" not in line
    assert AnswerRow.model_validate_json(line) == row


# --- load_answers ------------------------------------------------------------------------------


def test_load_answers_last_row_wins_for_an_error_row(tmp_path, make_row):
    path = tmp_path / "answers.jsonl"
    write_lines(path, [make_row("error"), make_row("answered", attempts=2)])

    rows = load_answers(path)

    assert list(rows) == ["q001"]
    assert rows["q001"].outcome == "answered"
    assert rows["q001"].attempts == 2


@pytest.mark.parametrize("settled", ["answered", "insufficient", "invalid_answer"])
@pytest.mark.parametrize("second", ["answered", "error"])
def test_load_answers_rejects_a_row_after_a_settled_row(tmp_path, make_row, settled, second):
    path = tmp_path / "answers.jsonl"
    write_lines(path, [make_row(settled), make_row(second)])

    with pytest.raises(AnswerFileError) as raised:
        load_answers(path)

    assert f"{path}:2:" in str(raised.value)
    assert "q001" in str(raised.value)


def test_load_answers_reports_a_truncated_last_line(tmp_path, make_row):
    path = tmp_path / "answers.jsonl"
    complete = answer_line(make_row("answered"))
    cut = answer_line(make_row("answered", id="q002"))[:60]
    path.write_text(f"{complete}\n{cut}", encoding="utf-8", newline="\n")

    with pytest.raises(AnswerFileError) as raised:
        load_answers(path)

    message = str(raised.value)
    assert f"{path}:2:" in message
    # Only field names are reported, never the cut content.
    assert cut[:40] not in message


def test_load_answers_accepts_bom_crlf_and_blank_lines(tmp_path, make_row):
    path = tmp_path / "answers.jsonl"
    rows = [make_row("answered"), make_row("insufficient", id="q002")]
    text = f"\n{answer_line(rows[0])}\r\n\r\n   \r\n{answer_line(rows[1])}\r\n"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))

    loaded = load_answers(path)

    assert loaded == {"q001": rows[0], "q002": rows[1]}


def test_load_answers_reports_the_fields_of_an_invalid_row_without_its_content(tmp_path, make_row):
    path = tmp_path / "answers.jsonl"
    data = make_row("error").model_dump(mode="json")
    data["error"] = None
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    with pytest.raises(AnswerFileError) as raised:
        load_answers(path)

    assert f"{path}:1:" in str(raised.value)
    assert "Câu hỏi giả lập" not in str(raised.value)


# --- load_verdicts and sha256_file ---------------------------------------------------------------


def verdict_line(kind="claim", verdict="ung_ho", index=0):
    row = {
        "question_id": "q001",
        "kind": kind,
        "index": index,
        "verdict": verdict,
        "reason": "lý do",
    }
    return json.dumps(row, ensure_ascii=False)


def test_load_verdicts_reads_every_level_of_every_kind(tmp_path):
    path = tmp_path / "verdicts.jsonl"
    lines = [
        verdict_line(kind, level, 0 if kind == "claim" else None)
        for kind, levels in LEVELS_BY_KIND.items()
        for level in levels
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    verdicts = load_verdicts(path)

    assert [(v.kind, v.verdict) for v in verdicts] == [
        (kind, level) for kind, levels in LEVELS_BY_KIND.items() for level in levels
    ]
    assert verdicts[0].reason == "lý do"


def test_load_verdicts_rejects_a_level_outside_its_kind(tmp_path):
    path = tmp_path / "verdicts.jsonl"
    path.write_text(
        verdict_line("claim", "ung_ho") + "\n" + verdict_line("claim", "dung") + "\n",
        encoding="utf-8",
        newline="\n",
    )

    with pytest.raises(AnswerFileError) as raised:
        load_verdicts(path)

    assert f"{path}:2:" in str(raised.value)


def test_verdict_row_allows_an_index_for_claims_only():
    base = {"question_id": "q001", "verdict": "ung_ho", "reason": "r"}

    VerdictRow(kind="claim", index=0, **base)
    VerdictRow(kind="relevance", index=None, **{**base, "verdict": "dung"})
    VerdictRow(kind="correctness", index=None, **{**base, "verdict": "dung"})
    for kind, index in [("claim", None), ("claim", -1), ("relevance", 0), ("correctness", 1)]:
        with pytest.raises(ValidationError):
            VerdictRow(kind=kind, index=index, **base)
    with pytest.raises(ValidationError):
        VerdictRow(kind="claim", index=0, surprise=1, **base)


@pytest.mark.parametrize(
    "row",
    [
        {"question_id": "q001", "kind": "claim", "index": None, "verdict": "ung_ho", "reason": "r"},
        {"question_id": "q001", "kind": "relevance", "index": 0, "verdict": "dung", "reason": "r"},
        {
            "question_id": "q001",
            "kind": "claim",
            "index": 0,
            "verdict": "ung_ho",
            "reason": "r",
            "extra": 1,
        },
    ],
    ids=["claim without index", "relevance with index", "extra field"],
)
def test_load_verdicts_rejects_an_index_that_does_not_fit_or_an_extra_field(tmp_path, row):
    path = tmp_path / "verdicts.jsonl"
    path.write_text(verdict_line() + "\n" + json.dumps(row) + "\n", encoding="utf-8", newline="\n")

    with pytest.raises(AnswerFileError) as raised:
        load_verdicts(path)

    assert f"{path}:2:" in str(raised.value)


def test_load_verdicts_reports_broken_json_with_its_line(tmp_path):
    path = tmp_path / "verdicts.jsonl"
    path.write_text(verdict_line() + "\n```\n", encoding="utf-8", newline="\n")

    with pytest.raises(AnswerFileError) as raised:
        load_verdicts(path)

    assert f"{path}:2:" in str(raised.value)


def test_sha256_file_is_the_hex_digest_of_the_bytes(tmp_path):
    path = tmp_path / "locked.md"
    data = "Nội dung khóa\r\n".encode()
    path.write_bytes(data)

    assert sha256_file(path) == hashlib.sha256(data).hexdigest()
    assert len(sha256_file(path)) == 64

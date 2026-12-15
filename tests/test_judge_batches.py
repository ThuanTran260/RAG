"""Tests of eval/judge_batches.py, the locked rubric and the two judge briefs.

Everything runs on a fixture of fake answers over real chunk ids; nothing calls Qdrant, the
embedding model or an LLM. The leak tests look at fields, never at substrings of question or claim
text (spec section 9).
"""

import io
import json
import random
import re
import sys
from types import SimpleNamespace

import pytest

from app.rag.generate import CitedSource, Claim, GenerationResult, source_label
from eval import judge_batches
from eval.answer_metrics import Ratio
from eval.answer_rows import (
    LOCKED_FILES,
    AnswerRow,
    VerdictRow,
    answer_line,
    load_verdicts,
    sha256_file,
)
from eval.judge_batches import (
    BATCH_TARGET,
    SPLIT_SEED,
    BuildError,
    MergeError,
    Unit,
    agreement,
    build,
    build_repeat,
    build_units,
    claim_units,
    correctness_unit,
    merge,
    relevance_unit,
    sample_keys,
    split_into_batches,
)
from eval.questions import Question, question_to_json
from eval.run_eval import meta_path
from ingestion.documents import REPO_ROOT

DOC = "45-2019-QH14"
D1 = f"{DOC}:d1"
D3K1 = f"{DOC}:d3:k1"
D12K1 = f"{DOC}:d12:k1"
D12K2 = f"{DOC}:d12:k2"
D12K3 = f"{DOC}:d12:k3"
D35K1 = f"{DOC}:d35:k1"  # the gold chunk that no row ever cites
D35K2 = f"{DOC}:d35:k2"
D36K2 = f"{DOC}:d36:k2"  # cited by q001, but not part of its gold answer

SPEC_PATH = REPO_ROOT / "docs" / "superpowers" / "specs" / "2026-11-29-week5-answer-eval-design.md"
REPO_RULES_NOTICE = (
    "Các quy tắc của repo về trích Điều/Khoản từ `chunks.jsonl` và skill `labour-code-lookup` "
    "không áp dụng cho việc này; bạn không viết số Điều nào."
)
FORBIDDEN_KEYS = {"group", "note", "pair_id", "chunk_id", "source_id", "id"}


def make_question(qid, group, gold_ids=(), pair_id=None, note=""):
    articles = sorted({int(gold.split(":d")[1].split(":")[0]) for gold in gold_ids})
    return Question(
        id=qid,
        group=group,
        pair_id=pair_id,
        question=f"Câu hỏi giả lập của {qid}?",
        gold_ids=list(gold_ids),
        gold_articles=articles,
        note=note,
    )


NOTE = "Ghi chú giả lập không được lộ"
QUESTIONS = [
    make_question("q001", "direct", [D35K1], "p01", NOTE),
    make_question("q002", "paraphrase", [D35K1], "p01", NOTE),
    make_question("q003", "article_ref", [D12K1, D12K2, D12K3], None, NOTE),
    make_question("q004", "article_ref", [D3K1], None, NOTE),
    make_question("q005", "direct", [D12K1], "p02", NOTE),
    make_question("q006", "out_of_scope", note=NOTE),
    make_question("q007", "article_ref", [D1], None, NOTE),
    make_question("q008", "paraphrase", [D12K1], "p02", NOTE),
    make_question("q009", "article_ref", [D12K3], None, NOTE),
    make_question("q010", "article_ref", [D12K3], None, NOTE),
]

SIX_CLAIMS = [
    ("Khẳng định giả lập số 1 [S1, S2].", [D12K1]),
    ("Khẳng định giả lập số 11.", [D12K2]),
    ("Khẳng định giả lập số 12.", [D12K3]),
    ("Khẳng định giả lập số 13.", [D3K1]),
    ("Khẳng định giả lập số 14.", [D1]),
    ("Khẳng định giả lập số 15.", [D36K2]),
]
CLAIMS = {
    "q001": [("Khẳng định giả lập số 2.", [D35K2, D36K2])],
    "q002": [("Khẳng định giả lập số 3.", [D35K2])],
    "q003": [("Khẳng định giả lập số 4.", [D12K2])],
    "q004": [("Khẳng định giả lập số 5.", [D3K1])],
    "q005": SIX_CLAIMS,
    "q006": [("Khẳng định giả lập số 6.", [D35K2, D36K2, D12K1])],
    "q007": [("Khẳng định giả lập số 7.", [D1])],
    "q008": [("Khẳng định giả lập số 8.", [D12K1])],
}


def walk_keys(obj):
    """Every dict key at every depth."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield key
            yield from walk_keys(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from walk_keys(item)


def make_answer_row(qid, chunks_by_id, contexts_for):
    """An answered row (claims from CLAIMS), an insufficient row (q009) or an error row (q010)."""
    if qid == "q010":
        return AnswerRow(
            id=qid,
            question=f"Câu hỏi giả lập của {qid}?",
            outcome="error",
            attempts=4,
            retry_errors=["LLMUnavailableError"] * 4,
            code=None,
            error="LLMUnavailableError",
            retrieved_ids=[],
            result=None,
        )
    specs = CLAIMS.get(qid, [])
    used = list(dict.fromkeys(cid for _, ids in specs for cid in ids))
    source_of = {cid: f"S{number}" for number, cid in enumerate(used, start=1)}
    answered = bool(specs)
    result = GenerationResult(
        status="answered" if answered else "insufficient",
        reason=None if answered else "model_insufficient",
        claims=[Claim(text=text, sources=[source_of[cid] for cid in ids]) for text, ids in specs],
        sources=[
            CitedSource(
                source_id=source_of[cid],
                chunk_id=cid,
                label=source_label(chunks_by_id[cid]),
                article_title=chunks_by_id[cid].article_title,
                text=chunks_by_id[cid].text,
                score=0.5,
            )
            for cid in used
        ],
        unsupported_articles=[],
        requested_model="fake-model",
        response_model="fake-model-resp",
        retrieved=contexts_for(used),
    )
    return AnswerRow(
        id=qid,
        question=f"Câu hỏi giả lập của {qid}?",
        outcome=result.status,
        attempts=1,
        retry_errors=[],
        code=None,
        error=None,
        retrieved_ids=used,
        result=result,
    )


@pytest.fixture
def env(tmp_path, all_chunks, contexts_for):
    """Fake answers beside a run meta that carries the shas of three fake locked files."""
    chunks_by_id = {chunk.id: chunk for chunk in all_chunks}
    answers = {
        question.id: make_answer_row(question.id, chunks_by_id, contexts_for)
        for question in QUESTIONS
    }
    answers_path = tmp_path / "run.jsonl"
    answers_path.write_text(
        "".join(answer_line(row) + "\n" for row in answers.values()),
        encoding="utf-8",
        newline="\n",
    )
    locked_dir = tmp_path / "locked"
    locked_dir.mkdir()
    locked = {}
    for name in ("rubric", "brief_support", "brief_correctness"):
        locked[name] = locked_dir / f"{name}.md"
        locked[name].write_text(f"Nội dung giả lập của {name}.\n", encoding="utf-8", newline="\n")
    meta = {f"{name}_sha256": sha256_file(path) for name, path in locked.items()}
    meta_path(answers_path).write_text(json.dumps(meta), encoding="utf-8")
    return SimpleNamespace(
        tmp_path=tmp_path,
        questions=QUESTIONS,
        answers=answers,
        chunks_by_id=chunks_by_id,
        answers_path=answers_path,
        locked=locked,
    )


def build_pass(env, pass_, name):
    out_dir = env.tmp_path / name
    build(
        pass_,
        env.questions,
        env.answers,
        env.chunks_by_id,
        env.answers_path,
        out_dir,
        locked_files=env.locked,
    )
    return out_dir


def read_batches(out_dir):
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((out_dir / "batches").glob("*.json"))
    }


def read_map(out_dir):
    return json.loads((out_dir / "map.json").read_text(encoding="utf-8"))


def all_units(batches):
    return [unit for batch in batches.values() for unit in batch["units"]]


def units_of_kind(batches, kind):
    return [unit for unit in all_units(batches) if unit["kind"] == kind]


GOOD_LEVEL = {"claim": "ung_ho", "relevance": "dung", "correctness": "dung"}


def write_verdicts(out_dir, *, newline="\n", encoding="utf-8"):
    """Write a valid verdict file for every batch of ``out_dir``."""
    (out_dir / "verdicts").mkdir(exist_ok=True)
    for name, batch in read_batches(out_dir).items():
        rows = [
            {
                "unit_id": unit["unit_id"],
                "verdict": GOOD_LEVEL[unit["kind"]],
                "reason": "Lý do giả lập.",
            }
            for unit in batch["units"]
        ]
        text = newline.join(json.dumps(row, ensure_ascii=False) for row in rows) + newline
        (out_dir / "verdicts" / f"{name}.jsonl").write_text(text, encoding=encoding, newline="")


def run_merge(env, out_dir, pass_, out_name="merged.jsonl"):
    out_path = env.tmp_path / out_name
    count = merge(pass_, out_dir, env.answers_path, out_path, locked_files=env.locked)
    return count, out_path


def row_of(env, qid):
    return env.answers[qid]


def question_of(qid):
    return next(question for question in QUESTIONS if question.id == qid)


# --- leak tests: support pass (by field) -----------------------------------------------------------


def test_support_units_have_exactly_the_allowed_fields(env):
    batches = read_batches(build_pass(env, "support", "support"))

    claims = units_of_kind(batches, "claim")
    relevance = units_of_kind(batches, "relevance")
    assert claims and relevance
    for unit in claims:
        assert set(unit) == {"unit_id", "kind", "question", "claim", "sources"}
        for source in unit["sources"]:
            assert set(source) == {"label", "context_text"}
    for unit in relevance:
        assert set(unit) == {"unit_id", "kind", "question", "claims"}


def test_support_batches_hold_no_gold_group_note_or_pair_keys(env):
    batches = read_batches(build_pass(env, "support", "support"))

    keys = set(walk_keys(list(batches.values())))
    assert not {key for key in keys if key.startswith("gold")}
    assert not keys & FORBIDDEN_KEYS
    # The note text is data of the question file; it must not travel into a batch either.
    assert NOTE not in json.dumps(batches, ensure_ascii=False)


def test_support_sources_hold_only_the_chunks_the_claim_cites(env):
    out_dir = build_pass(env, "support", "support")
    mapping = read_map(out_dir)["units"]

    checked = 0
    for unit in units_of_kind(read_batches(out_dir), "claim"):
        origin = mapping[unit["unit_id"]]
        row = row_of(env, origin["question_id"])
        claim = row.result.claims[origin["index"]]
        cited = {source.source_id: source.chunk_id for source in row.result.sources}
        expected = [env.chunks_by_id[cited[sid]].context_text for sid in claim.sources]
        assert [source["context_text"] for source in unit["sources"]] == expected
        checked += 1
    assert checked == sum(len(specs) for specs in CLAIMS.values())


def test_support_batches_never_carry_an_unrequested_gold_chunk(env):
    batches = read_batches(build_pass(env, "support", "support"))

    carried = {
        source["context_text"]
        for unit in units_of_kind(batches, "claim")
        for source in unit["sources"]
    }
    assert env.chunks_by_id[D35K1].context_text not in carried
    assert env.chunks_by_id[D35K2].context_text in carried  # the cited neighbour does travel


def test_relevance_units_hold_no_chunk_field(env):
    batches = read_batches(build_pass(env, "support", "support"))

    relevance = units_of_kind(batches, "relevance")
    assert len(relevance) == 8  # q001-q008 are answered; q009 insufficient and q010 error are not
    for unit in relevance:
        keys = set(walk_keys(unit))
        assert keys == {"unit_id", "kind", "question", "claims"}
        assert all(isinstance(claim, str) for claim in unit["claims"])


# --- leak tests: correctness pass (by field) -------------------------------------------------------


def test_correctness_units_have_exactly_the_allowed_fields(env):
    batches = read_batches(build_pass(env, "correctness", "correctness"))

    units = all_units(batches)
    assert units
    for unit in units:
        assert set(unit) == {"unit_id", "kind", "question", "answer", "reference"}
        assert unit["kind"] == "correctness"
        assert all(isinstance(text, str) for text in unit["answer"])
        assert all(isinstance(text, str) for text in unit["reference"])


def test_correctness_reference_is_the_gold_chunks_context_text_in_gold_order(env):
    out_dir = build_pass(env, "correctness", "correctness")
    mapping = read_map(out_dir)["units"]
    by_question = {
        mapping[unit["unit_id"]]["question_id"]: unit for unit in all_units(read_batches(out_dir))
    }

    def context(chunk_id):
        return env.chunks_by_id[chunk_id].context_text

    assert by_question["q003"]["reference"] == [context(D12K1), context(D12K2), context(D12K3)]
    assert by_question["q004"]["reference"] == [context(D3K1)]
    assert by_question["q004"]["reference"] != [env.chunks_by_id[D3K1].text]


def test_correctness_units_carry_no_cited_chunk_source_id_or_support_verdict(env):
    out_dir = build_pass(env, "correctness", "correctness")
    batches = read_batches(out_dir)
    mapping = read_map(out_dir)["units"]

    keys = set(walk_keys(list(batches.values())))
    assert not keys & {"chunk_id", "source_id", "verdict", "sources"}
    assert not keys & FORBIDDEN_KEYS
    assert not {key for key in keys if key.startswith("gold")}
    q001 = next(
        unit for unit in all_units(batches) if mapping[unit["unit_id"]]["question_id"] == "q001"
    )
    cited_not_gold = env.chunks_by_id[D36K2].context_text
    assert q001["reference"] == [env.chunks_by_id[D35K1].context_text]
    assert cited_not_gold not in q001["reference"]
    assert cited_not_gold not in json.dumps(batches, ensure_ascii=False)


def test_correctness_answer_strips_source_markers(env):
    question, row = question_of("q005"), row_of(env, "q005")

    unit = correctness_unit(question, row, env.chunks_by_id)

    assert unit.content["answer"][0] == "Khẳng định giả lập số 1."
    assert unit.content["answer"][1:] == [text for text, _ in SIX_CLAIMS[1:]]
    # The other passes keep the claim text as the model wrote it.
    claims = claim_units(question, row, env.chunks_by_id)
    assert claims[0].content["claim"] == "Khẳng định giả lập số 1 [S1, S2]."
    assert relevance_unit(question, row).content["claims"][0] == "Khẳng định giả lập số 1 [S1, S2]."


# --- structure of the batches ----------------------------------------------------------------------


def test_claims_of_one_question_never_share_a_batch(env):
    out_dir = build_pass(env, "support", "support")
    mapping = read_map(out_dir)["units"]

    for name, batch in read_batches(out_dir).items():
        if not name.startswith("claims-"):
            continue
        questions = [mapping[unit["unit_id"]]["question_id"] for unit in batch["units"]]
        assert len(questions) == len(set(questions)), name


def test_relevance_units_live_in_their_own_batch_files(env):
    batches = read_batches(build_pass(env, "support", "support"))

    for name, batch in batches.items():
        kinds = {unit["kind"] for unit in batch["units"]}
        assert len(kinds) == 1, name
        assert name.startswith("relevance-") == (kinds == {"relevance"})
    assert any(name.startswith("relevance-") for name in batches)


def test_pair_members_never_share_a_correctness_batch(env):
    out_dir = build_pass(env, "correctness", "correctness")
    mapping = read_map(out_dir)["units"]
    batch_of = {
        mapping[unit["unit_id"]]["question_id"]: name
        for name, batch in read_batches(out_dir).items()
        for unit in batch["units"]
    }

    assert batch_of["q001"] != batch_of["q002"]  # pair p01
    assert batch_of["q005"] != batch_of["q008"]  # pair p02


def test_six_claim_question_needs_six_batches(env):
    batches = read_batches(build_pass(env, "support", "support"))

    assert len([name for name in batches if name.startswith("claims-")]) >= 6


def test_build_is_deterministic_with_seed_29(env):
    first = build_pass(env, "support", "first")
    second = build_pass(env, "support", "second")

    def snapshot(root):
        return {
            path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(root.rglob("*"))
            if path.is_file()
        }

    assert snapshot(first) == snapshot(second)
    assert read_map(first)["seed"] == SPLIT_SEED == 29
    assert "merged_at" not in read_map(first)


def test_unit_ids_are_opaque_and_unique(env):
    out_dir = build_pass(env, "support", "support")

    ids = [unit["unit_id"] for unit in all_units(read_batches(out_dir))]
    assert len(set(ids)) == len(ids)
    assert all(re.fullmatch(r"u[0-9a-f]{8}", unit_id) for unit_id in ids)
    assert set(read_map(out_dir)["units"]) == set(ids)


def test_map_file_is_outside_the_batches_directory_and_batches_have_no_question_ids(env):
    out_dir = build_pass(env, "support", "support")

    assert (out_dir / "map.json").is_file()
    assert not list((out_dir / "batches").glob("map*"))
    for batch in read_batches(out_dir).values():
        assert "question_id" not in set(walk_keys(batch))
    origin = next(iter(read_map(out_dir)["units"].values()))
    assert set(origin) == {"question_id", "kind", "index"}


def test_map_records_the_shas_of_the_locked_files_and_the_answers(env):
    out_dir = build_pass(env, "support", "support")

    mapping = read_map(out_dir)
    assert mapping["pass"] == "support"
    assert mapping["answers_sha256"] == sha256_file(env.answers_path)
    assert mapping["rubric_sha256"] == sha256_file(env.locked["rubric"])
    assert mapping["brief_support_sha256"] == sha256_file(env.locked["brief_support"])
    assert mapping["brief_correctness_sha256"] == sha256_file(env.locked["brief_correctness"])
    assert sorted(mapping["batches"]) == sorted(read_batches(out_dir))


def test_split_batch_sizes_stay_near_the_target():
    units = [Unit(f"q{number:03d}", "claim", 0, {}) for number in range(100)]

    batches = split_into_batches(units, lambda unit: unit.question_id)

    assert BATCH_TARGET == 40
    assert len(batches) == 3
    assert all(30 <= len(batch) <= 50 for batch in batches)
    assert sorted(unit.question_id for batch in batches for unit in batch) == sorted(
        unit.question_id for unit in units
    )


def test_split_keeps_conflicting_units_apart_and_is_deterministic():
    units = [Unit(f"q{number // 7:03d}", "claim", number % 7, {}) for number in range(70)]

    batches = split_into_batches(units, lambda unit: unit.question_id)

    assert len(batches) >= 7
    for batch in batches:
        keys = [unit.question_id for unit in batch]
        assert len(keys) == len(set(keys))
    assert batches == split_into_batches(units, lambda unit: unit.question_id)
    assert batches != split_into_batches(units, lambda unit: unit.question_id, seed=30)


# --- edge cases from the real text -----------------------------------------------------------------


def test_claim_with_three_sources_keeps_citation_order_and_label(env):
    question, row = question_of("q006"), row_of(env, "q006")

    [unit] = claim_units(question, row, env.chunks_by_id)

    assert [source["label"] for source in unit.content["sources"]] == [
        "Điều 35, khoản 2",
        "Điều 36, khoản 2",
        "Điều 12, khoản 1",
    ]
    assert [source["context_text"] for source in unit.content["sources"]] == [
        env.chunks_by_id[chunk_id].context_text for chunk_id in (D35K2, D36K2, D12K1)
    ]
    assert (unit.question_id, unit.kind, unit.index) == ("q006", "claim", 0)


def test_chunk_without_clauses_has_an_article_only_label(env):
    [unit] = claim_units(question_of("q007"), row_of(env, "q007"), env.chunks_by_id)

    assert unit.content["sources"][0]["label"] == "Điều 1"


def test_context_text_is_taken_from_chunks_not_from_the_cited_text(env):
    [unit] = claim_units(question_of("q004"), row_of(env, "q004"), env.chunks_by_id)
    chunk = env.chunks_by_id[D3K1]

    cited_text = row_of(env, "q004").result.sources[0].text
    assert cited_text == chunk.text
    assert unit.content["sources"][0]["context_text"] == chunk.context_text
    assert chunk.context_text != chunk.text


def test_out_of_scope_answered_gets_claim_and_relevance_but_no_correctness_unit(env):
    support = build_units("support", env.questions, env.answers, env.chunks_by_id)
    correctness = build_units("correctness", env.questions, env.answers, env.chunks_by_id)

    assert set(support) == {"claims", "relevance"}
    assert set(correctness) == {"correctness"}
    assert {unit.question_id for unit in support["claims"]} >= {"q006"}
    assert "q006" in {unit.question_id for unit in support["relevance"]}
    assert "q006" not in {unit.question_id for unit in correctness["correctness"]}
    # Only answered rows are judged: q009 is insufficient and q010 is an error row.
    judged = {unit.question_id for units in support.values() for unit in units}
    assert not judged & {"q009", "q010"}
    assert not {unit.question_id for unit in correctness["correctness"]} & {"q009", "q010"}


def test_build_failure_leaves_no_batch_files(env):
    chunks_without_a_cited_one = {
        chunk_id: chunk for chunk_id, chunk in env.chunks_by_id.items() if chunk_id != D36K2
    }
    out_dir = env.tmp_path / "support"
    before = sorted(path.name for path in env.tmp_path.iterdir())

    with pytest.raises(BuildError):
        build(
            "support",
            env.questions,
            env.answers,
            chunks_without_a_cited_one,
            env.answers_path,
            out_dir,
            locked_files=env.locked,
        )

    assert not out_dir.exists()
    assert sorted(path.name for path in env.tmp_path.iterdir()) == before


def test_build_failure_in_a_nested_out_dir_creates_nothing(env):
    out_dir = env.tmp_path / "deep" / "er" / "support"
    chunks_without_gold = {
        chunk_id: chunk for chunk_id, chunk in env.chunks_by_id.items() if chunk_id != D12K2
    }

    with pytest.raises(BuildError):
        build(
            "correctness",
            env.questions,
            env.answers,
            chunks_without_gold,
            env.answers_path,
            out_dir,
            locked_files=env.locked,
        )

    assert not (env.tmp_path / "deep").exists()


@pytest.mark.parametrize("populated", [False, True])
def test_build_refuses_an_existing_out_dir(env, populated):
    out_dir = env.tmp_path / "support"
    out_dir.mkdir()
    if populated:
        (out_dir / "verdicts").mkdir()
        (out_dir / "verdicts" / "claims-01.jsonl").write_text("keep me\n", encoding="utf-8")
    before = sorted(path.relative_to(out_dir).as_posix() for path in out_dir.rglob("*"))

    with pytest.raises(BuildError):
        build_pass(env, "support", "support")

    assert sorted(path.relative_to(out_dir).as_posix() for path in out_dir.rglob("*")) == before
    if populated:
        assert (out_dir / "verdicts" / "claims-01.jsonl").read_text(encoding="utf-8") == "keep me\n"


@pytest.mark.parametrize("name", ["rubric", "brief_support", "brief_correctness"])
def test_build_refuses_when_a_locked_file_differs_from_the_run_meta(env, name):
    with env.locked[name].open("a", encoding="utf-8") as file:
        file.write("x")

    with pytest.raises(BuildError):
        build_pass(env, "support", "support")
    with pytest.raises(BuildError):
        build_repeat(
            "support",
            [("q001", "claim", 0)],
            env.questions,
            env.answers,
            env.chunks_by_id,
            env.answers_path,
            env.tmp_path / "repeat",
            seed=5,
            locked_files=env.locked,
        )

    assert not (env.tmp_path / "support").exists()
    assert not (env.tmp_path / "repeat").exists()


def test_build_refuses_a_run_without_a_meta_file(env):
    meta_path(env.answers_path).unlink()

    with pytest.raises(BuildError):
        build_pass(env, "support", "support")
    with pytest.raises(BuildError):
        build_repeat(
            "correctness",
            [("q001", "correctness", None)],
            env.questions,
            env.answers,
            env.chunks_by_id,
            env.answers_path,
            env.tmp_path / "repeat",
            seed=7,
            locked_files=env.locked,
        )


def test_units_round_trip_vietnamese_as_utf8_without_escapes(env):
    out_dir = build_pass(env, "support", "support")

    raw = "".join(path.read_text(encoding="utf-8") for path in (out_dir / "batches").glob("*.json"))
    assert "Câu hỏi giả lập" in raw
    assert "Khẳng định giả lập" in raw
    assert "\\u" not in raw
    assert "\r" not in raw
    for path in (out_dir / "batches").glob("*.json"):
        assert b"\r\n" not in path.read_bytes()
    assert "\\u" not in (out_dir / "map.json").read_text(encoding="utf-8")


# --- merge -----------------------------------------------------------------------------------------


def test_merge_writes_sorted_rows_and_a_meta_with_all_three_shas(env):
    out_dir = build_pass(env, "support", "support")
    write_verdicts(out_dir)

    count, out_path = run_merge(env, out_dir, "support")

    rows = load_verdicts(out_path)
    assert count == len(rows) == len(read_map(out_dir)["units"])
    keys = [(row.question_id, row.kind, -1 if row.index is None else row.index) for row in rows]
    assert keys == sorted(keys)
    assert {row.kind for row in rows} == {"claim", "relevance"}
    assert (
        next(row for row in rows if row.question_id == "q005" and row.index == 5).verdict
        == "ung_ho"
    )
    meta = json.loads(meta_path(out_path).read_text(encoding="utf-8"))
    assert meta["pass"] == "support"
    assert meta["answers_sha256"] == sha256_file(env.answers_path)
    assert meta["rubric_sha256"] == sha256_file(env.locked["rubric"])
    assert meta["brief_support_sha256"] == sha256_file(env.locked["brief_support"])
    assert meta["brief_correctness_sha256"] == sha256_file(env.locked["brief_correctness"])
    assert meta["units"] == count
    assert meta["batches"] == len(read_batches(out_dir))
    assert meta["merged_at"]
    assert "Users" not in json.dumps(meta)  # no absolute path of the developer's machine
    assert out_path.read_bytes().count(b"\r") == 0


@pytest.mark.parametrize("case", ["missing", "extra", "duplicate"])
def test_merge_rejects_missing_extra_and_duplicate_unit_ids(env, case):
    out_dir = build_pass(env, "support", "support")
    write_verdicts(out_dir)
    name = "claims-01"
    path = out_dir / "verdicts" / f"{name}.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    extra = json.dumps({"unit_id": "u00000000", "verdict": "ung_ho", "reason": "Lý do."})
    if case == "missing":
        lines = lines[1:]
    elif case == "extra":
        lines = [*lines, extra]
    else:
        lines = [*lines, lines[0]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")

    with pytest.raises(MergeError) as caught:
        run_merge(env, out_dir, "support")

    assert any(name in problem for problem in caught.value.problems)
    assert not (env.tmp_path / "merged.jsonl").exists()


@pytest.mark.parametrize(
    ("pass_", "kind", "wrong"),
    [
        ("support", "claim", "thieu"),
        ("support", "relevance", "ung_ho"),
        ("correctness", "correctness", "ung_ho"),
    ],
)
def test_merge_rejects_a_level_outside_the_kind(env, pass_, kind, wrong):
    out_dir = build_pass(env, pass_, pass_)
    write_verdicts(out_dir)
    batches = read_batches(out_dir)
    name = next(name for name, batch in batches.items() if batch["units"][0]["kind"] == kind)
    path = out_dir / "verdicts" / f"{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["verdict"] = wrong
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )

    with pytest.raises(MergeError) as caught:
        run_merge(env, out_dir, pass_)

    assert any(f"{name}.jsonl:1:" in problem for problem in caught.value.problems)


def test_merge_accepts_bom_and_crlf_but_rejects_code_fences(env):
    out_dir = build_pass(env, "support", "support")
    write_verdicts(out_dir, newline="\r\n", encoding="utf-8-sig")
    count, _ = run_merge(env, out_dir, "support")
    assert count == len(read_map(out_dir)["units"])

    name = "relevance-01"
    path = out_dir / "verdicts" / f"{name}.jsonl"
    body = path.read_text(encoding="utf-8-sig")
    path.write_text(f"```json\r\n{body}```\r\n", encoding="utf-8", newline="")

    with pytest.raises(MergeError) as caught:
        run_merge(env, out_dir, "support", out_name="fenced.jsonl")

    assert any(
        f"{name}.jsonl:1:" in problem and "code fence" in problem
        for problem in caught.value.problems
    )
    assert not (env.tmp_path / "fenced.jsonl").exists()


def test_merge_rejects_broken_json_and_foreign_keys(env):
    out_dir = build_pass(env, "correctness", "correctness")
    write_verdicts(out_dir)
    first, second = sorted(read_batches(out_dir))
    (out_dir / "verdicts" / f"{first}.jsonl").write_text("{not json\n", encoding="utf-8")
    rows = [
        json.loads(line)
        for line in (out_dir / "verdicts" / f"{second}.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    rows[0]["note"] = "thừa"
    (out_dir / "verdicts" / f"{second}.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )

    with pytest.raises(MergeError) as caught:
        run_merge(env, out_dir, "correctness")

    problems = caught.value.problems
    assert any(f"{first}.jsonl:1:" in problem for problem in problems)
    assert any(f"{second}.jsonl:1:" in problem for problem in problems)


def test_merge_rejects_a_verdict_file_without_a_batch_and_a_batch_without_a_verdict(env):
    out_dir = build_pass(env, "correctness", "correctness")
    write_verdicts(out_dir)
    (out_dir / "verdicts" / "correctness-02.jsonl").rename(out_dir / "verdicts" / "stray-09.jsonl")

    with pytest.raises(MergeError) as caught:
        run_merge(env, out_dir, "correctness")

    problems = " | ".join(caught.value.problems)
    assert "stray-09" in problems
    assert "correctness-02" in problems


@pytest.mark.parametrize("name", ["rubric", "brief_support", "brief_correctness"])
def test_merge_rejects_when_the_rubric_or_a_brief_changed_after_build(env, name):
    out_dir = build_pass(env, "support", "support")
    write_verdicts(out_dir)
    with env.locked[name].open("a", encoding="utf-8") as file:
        file.write("x")

    with pytest.raises(MergeError) as caught:
        run_merge(env, out_dir, "support")

    assert any(name in problem for problem in caught.value.problems)
    assert not (env.tmp_path / "merged.jsonl").exists()


def test_merge_rejects_when_the_answers_file_changed_after_build(env):
    out_dir = build_pass(env, "support", "support")
    write_verdicts(out_dir)
    with env.answers_path.open("a", encoding="utf-8") as file:
        file.write("\n")

    with pytest.raises(MergeError) as caught:
        run_merge(env, out_dir, "support")

    assert any("answers" in problem for problem in caught.value.problems)


def test_merge_rejects_a_directory_built_for_the_other_pass(env):
    out_dir = build_pass(env, "support", "support")
    write_verdicts(out_dir)

    with pytest.raises(MergeError):
        run_merge(env, out_dir, "correctness")


def test_merge_reports_every_problem_and_writes_nothing_on_failure(env):
    out_dir = build_pass(env, "support", "support")
    write_verdicts(out_dir)
    claims = out_dir / "verdicts" / "claims-01.jsonl"
    claims.write_text(
        "\n".join(claims.read_text(encoding="utf-8").splitlines()[1:]) + "\n", encoding="utf-8"
    )
    relevance = out_dir / "verdicts" / "relevance-01.jsonl"
    with relevance.open("a", encoding="utf-8") as file:
        file.write('{"unit_id": "u00000000", "verdict": "dung", "reason": "x"}\n')
    with env.locked["rubric"].open("a", encoding="utf-8") as file:
        file.write("x")

    with pytest.raises(MergeError) as caught:
        run_merge(env, out_dir, "support")

    assert len(caught.value.problems) >= 3
    assert not (env.tmp_path / "merged.jsonl").exists()
    assert not meta_path(env.tmp_path / "merged.jsonl").exists()


# --- repeat sample ---------------------------------------------------------------------------------


def verdict_row(qid, kind, index, verdict):
    return VerdictRow(question_id=qid, kind=kind, index=index, verdict=verdict, reason="x")


def test_sample_keys_sorts_then_samples_with_the_seed():
    qids = [f"q{number:03d}" for number in range(1, 31)]
    questions = [make_question(qid, "article_ref", [D12K1]) for qid in qids]
    rows = [
        verdict_row(qid, "claim", index, "ung_ho") for qid in reversed(qids) for index in (1, 0)
    ]
    keys = sorted((qid, "claim", index) for qid in qids for index in (0, 1))

    sampled = sample_keys(rows, questions, kind="claim", n=20, seed=5)

    assert sampled == random.Random(5).sample(keys, 20)
    assert sampled == sample_keys(list(reversed(rows)), questions, kind="claim", n=20, seed=5)


def test_correctness_sample_takes_every_question_of_the_pass():
    questions = [make_question(f"q{number:03d}", "article_ref", [D12K1]) for number in range(1, 26)]
    rows = [verdict_row(question.id, "correctness", None, "dung") for question in questions]
    keys = sorted((question.id, "correctness", None) for question in questions)

    sampled = sample_keys(rows, questions, kind="correctness", n=20, seed=7)

    assert sampled == random.Random(7).sample(keys, 20)


def test_support_sample_only_takes_in_scope_claims():
    questions = [
        make_question("q001", "direct", [D12K1], "p01"),
        make_question("q002", "article_ref", [D12K1]),
        make_question("q003", "out_of_scope"),
    ]
    rows = [
        verdict_row("q001", "claim", 0, "ung_ho"),
        verdict_row("q002", "claim", 0, "mot_phan"),
        verdict_row("q003", "claim", 0, "ung_ho"),  # an answered out-of-scope question
        verdict_row("q001", "relevance", None, "dung"),
    ]

    sampled = sample_keys(rows, questions, kind="claim", n=2, seed=5)

    assert sorted(sampled) == [("q001", "claim", 0), ("q002", "claim", 0)]
    with pytest.raises(BuildError):
        sample_keys(rows, questions, kind="claim", n=3, seed=5)


def repeat_dir(env, name, keys, *, seed, avoid=(), pass_="support"):
    out_dir = env.tmp_path / name
    build_repeat(
        pass_,
        keys,
        env.questions,
        env.answers,
        env.chunks_by_id,
        env.answers_path,
        out_dir,
        seed=seed,
        avoid_ids=avoid,
        locked_files=env.locked,
    )
    return out_dir


def test_build_repeat_makes_one_batch_with_fresh_unit_ids(env):
    first = build_pass(env, "support", "first")
    first_ids = set(read_map(first)["units"])
    keys = [("q001", "claim", 0), ("q005", "claim", 0), ("q005", "claim", 3), ("q003", "claim", 0)]

    repeat = repeat_dir(env, "repeat", keys, seed=5, avoid=first_ids)

    batches = read_batches(repeat)
    assert len(batches) == 1  # two claims of q005 share this batch on purpose
    ids = [unit["unit_id"] for unit in all_units(batches)]
    assert len(ids) == 4
    assert not set(ids) & first_ids
    assert all(re.fullmatch(r"u[0-9a-f]{8}", unit_id) for unit_id in ids)
    assert ids == [
        unit["unit_id"]
        for unit in all_units(read_batches(repeat_dir(env, "again", keys, seed=5, avoid=first_ids)))
    ]
    origins = [read_map(repeat)["units"][unit_id] for unit_id in ids]
    assert [(o["question_id"], o["kind"], o["index"]) for o in origins] == keys
    # The same fields as in the first pass.
    assert {unit["kind"] for unit in all_units(batches)} == {"claim"}
    assert set(all_units(batches)[0]) == {"unit_id", "kind", "question", "claim", "sources"}


def test_build_repeat_redraws_an_id_that_the_first_pass_used(env):
    keys = [("q001", "claim", 0), ("q002", "claim", 0)]
    plain = repeat_dir(env, "plain", keys, seed=5)
    drawn = {unit["unit_id"] for unit in all_units(read_batches(plain))}

    avoiding = repeat_dir(env, "avoiding", keys, seed=5, avoid=drawn)

    redrawn = {unit["unit_id"] for unit in all_units(read_batches(avoiding))}
    assert len(redrawn) == 2
    assert not redrawn & drawn


def test_build_repeat_for_correctness_uses_the_correctness_unit(env):
    keys = [("q003", "correctness", None), ("q001", "correctness", None)]

    repeat = repeat_dir(env, "repeat", keys, seed=7, pass_="correctness")

    [batch] = read_batches(repeat).values()
    assert [set(unit) for unit in batch["units"]] == [
        {"unit_id", "kind", "question", "answer", "reference"}
    ] * 2


def test_build_repeat_rejects_a_key_that_cannot_be_built(env):
    for keys in ([("q009", "claim", 0)], [("q001", "claim", 4)], [("q999", "claim", 0)]):
        with pytest.raises(BuildError):
            repeat_dir(env, "repeat", keys, seed=5)
        assert not (env.tmp_path / "repeat").exists()


def test_agreement_counts_equal_levels():
    first = [verdict_row(f"q{n:03d}", "claim", 0, "ung_ho") for n in range(1, 21)]
    repeat = [
        verdict_row(row.question_id, "claim", 0, "ung_ho" if number % 5 else "mot_phan")
        for number, row in enumerate(first)
    ]

    assert agreement(first, repeat) == Ratio(16, 20)
    with pytest.raises(BuildError):
        agreement(first[:5], repeat)


def write_verdict_file(path, rows):
    path.write_text("".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8")


def test_agreement_command_writes_the_k_over_n_line_to_its_out_file(tmp_path, capsys):
    first = [verdict_row(f"q{n:03d}", "correctness", None, "dung") for n in range(1, 21)]
    repeat = [
        verdict_row(row.question_id, "correctness", None, "dung" if number < 17 else "thieu")
        for number, row in enumerate(first)
    ]
    first_path, repeat_path, out = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "k.txt"
    write_verdict_file(first_path, first)
    write_verdict_file(repeat_path, repeat)

    code = judge_batches.main(
        ["agreement", "--first", str(first_path), "--repeat", str(repeat_path), "--out", str(out)]
    )

    assert code == 0
    written = out.read_text(encoding="utf-8")
    assert re.search(r"\b17/20\b", written)
    assert re.search(r"\b17/20\b", capsys.readouterr().out)
    assert b"\r" not in out.read_bytes()


# --- the command line ------------------------------------------------------------------------------


def write_question_file(path):
    path.write_text("".join(question_to_json(q) + "\n" for q in QUESTIONS), encoding="utf-8")
    return path


def test_cli_builds_merges_and_samples_end_to_end(env, monkeypatch, capsys):
    monkeypatch.setattr(judge_batches, "LOCKED_FILES", env.locked)
    questions = write_question_file(env.tmp_path / "questions.jsonl")
    out_dir = env.tmp_path / "cli-support"

    assert (
        judge_batches.main(
            [
                "build", "--pass", "support", "--answers", str(env.answers_path),
                "--out-dir", str(out_dir), "--questions", str(questions),
            ]
        )
        == 0
    )  # fmt: skip
    write_verdicts(out_dir)
    merged = env.tmp_path / "cli-merged.jsonl"
    assert (
        judge_batches.main(
            [
                "merge", "--pass", "support", "--answers", str(env.answers_path),
                "--dir", str(out_dir), "--out", str(merged),
            ]
        )
        == 0
    )  # fmt: skip
    repeat = env.tmp_path / "cli-repeat"
    assert (
        judge_batches.main(
            [
                "sample", "--pass", "support", "--answers", str(env.answers_path),
                "--first", str(merged), "--first-map", str(out_dir / "map.json"),
                "--seed", "5", "--n", "4", "--out-dir", str(repeat),
                "--questions", str(questions),
            ]
        )
        == 0
    )  # fmt: skip

    capsys.readouterr()
    [batch] = read_batches(repeat).values()
    assert len(batch["units"]) == 4
    assert {unit["kind"] for unit in batch["units"]} == {"claim"}
    assert not {unit["unit_id"] for unit in batch["units"]} & set(read_map(out_dir)["units"])
    # q006 is out of scope: its claim never enters the repeat sample.
    origins = read_map(repeat)["units"].values()
    assert "q006" not in {origin["question_id"] for origin in origins}


def test_sample_refuses_a_first_map_of_another_pass_or_run(env, monkeypatch, capsys):
    monkeypatch.setattr(judge_batches, "LOCKED_FILES", env.locked)
    questions = write_question_file(env.tmp_path / "questions.jsonl")
    support = build_pass(env, "support", "support")
    write_verdicts(support)
    _, merged = run_merge(env, support, "support")
    correctness = build_pass(env, "correctness", "correctness")

    def sample(map_path, out_name):
        return judge_batches.main(
            [
                "sample", "--pass", "support", "--answers", str(env.answers_path),
                "--first", str(merged), "--first-map", str(map_path),
                "--seed", "5", "--n", "4", "--out-dir", str(env.tmp_path / out_name),
                "--questions", str(questions),
            ]
        )  # fmt: skip

    assert sample(correctness / "map.json", "wrong-pass") == 1
    other = json.loads((support / "map.json").read_text(encoding="utf-8"))
    other["answers_sha256"] = "0" * 64
    (env.tmp_path / "other-map.json").write_text(json.dumps(other), encoding="utf-8")
    assert sample(env.tmp_path / "other-map.json", "wrong-run") == 1
    assert sample(support / "map.json", "right") == 0

    capsys.readouterr()
    assert not (env.tmp_path / "wrong-pass").exists()
    assert not (env.tmp_path / "wrong-run").exists()


def test_cli_reports_each_merge_problem_on_its_own_line_and_exits_1(env, monkeypatch, capsys):
    monkeypatch.setattr(judge_batches, "LOCKED_FILES", env.locked)
    out_dir = build_pass(env, "support", "support")

    code = judge_batches.main(
        [
            "merge", "--pass", "support", "--answers", str(env.answers_path),
            "--dir", str(out_dir), "--out", str(env.tmp_path / "merged.jsonl"),
        ]
    )  # fmt: skip

    captured = capsys.readouterr()
    assert code == 1
    assert "Traceback" not in captured.err
    lines = [line for line in captured.err.splitlines() if line.strip()]
    assert len(lines) == len(read_batches(out_dir))
    assert not (env.tmp_path / "merged.jsonl").exists()


def test_main_prints_vietnamese_on_a_cp1252_console(env, monkeypatch):
    monkeypatch.setattr(judge_batches, "LOCKED_FILES", env.locked)
    questions = write_question_file(env.tmp_path / "questions.jsonl")
    console_out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    console_err = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console_out)
    monkeypatch.setattr(sys, "stderr", console_err)
    first = [verdict_row(f"q{n:03d}", "correctness", None, "dung") for n in range(1, 21)]
    first_path, out = env.tmp_path / "a.jsonl", env.tmp_path / "k.txt"
    write_verdict_file(first_path, first)

    built = judge_batches.main(
        [
            "build", "--pass", "support", "--answers", str(env.answers_path),
            "--out-dir", str(env.tmp_path / "support"), "--questions", str(questions),
        ]
    )  # fmt: skip
    agreed = judge_batches.main(
        ["agreement", "--first", str(first_path), "--repeat", str(first_path), "--out", str(out)]
    )
    failed = judge_batches.main(
        [
            "merge", "--pass", "support", "--answers", str(env.answers_path),
            "--dir", str(env.tmp_path / "missing"), "--out", str(env.tmp_path / "m.jsonl"),
        ]
    )  # fmt: skip

    console_out.flush()
    console_err.flush()
    shown = console_out.buffer.getvalue().decode("utf-8")
    assert (built, agreed, failed) == (0, 0, 1)
    assert "cùng mức" in shown  # "mức" has a letter that cp1252 cannot encode
    assert "Đã tạo" in shown
    assert console_err.buffer.getvalue().decode("utf-8").strip()
    assert "mức" in out.read_text(encoding="utf-8")


# --- the locked documents --------------------------------------------------------------------------


def read_locked(name):
    return LOCKED_FILES[name].read_text(encoding="utf-8")


def spec_block(start, end):
    """The stripped spec lines from the one that starts with ``start`` to the one with ``end``."""
    lines = [line.strip() for line in SPEC_PATH.read_text(encoding="utf-8").splitlines()]
    first = next(number for number, line in enumerate(lines) if line.startswith(start))
    last = next(
        number for number, line in enumerate(lines) if number >= first and line.startswith(end)
    )
    return [line for line in lines[first : last + 1] if line]


def test_rubric_keeps_the_spec_criteria_verbatim():
    text = read_locked("rubric")

    assert (
        "Chỉ dùng chữ trong chunk. Không dùng hiểu biết riêng về luật, "
        "kể cả khi khẳng định đúng với luật ngoài đời." in text
    )
    assert "Chỉ dùng chữ trong đáp án, không dùng hiểu biết riêng về luật." in text
    for level in ("ung_ho", "mot_phan", "khong_ung_ho", "dung", "lac_de", "thieu", "sai"):
        assert f"`{level}`" in text
    # Every line of the three criteria blocks of the spec (6.2, 6.3, 6.7) is in the rubric as is.
    blocks = [
        spec_block("- **`ung_ho`:**", "- Chỉ dùng chữ trong chunk."),
        spec_block("- **`dung`:** các khẳng định", "- **`lac_de`:**"),
        spec_block("- **`dung`:** câu trả lời", "- Chỉ dùng chữ trong đáp án"),
    ]
    assert [len(block) for block in blocks] == [8, 3, 5]
    criteria = [line.strip() for line in text.splitlines() if line.strip() and line[0] != "#"]
    assert criteria == [line for block in blocks for line in block]


def test_briefs_name_only_the_allowed_files_and_levels():
    support, correctness = read_locked("brief_support"), read_locked("brief_correctness")

    assert "questions.jsonl" not in support
    assert "questions.jsonl" not in correctness
    assert "ung_ho" in support
    assert "thieu" not in support
    assert "thieu" in correctness
    assert "ung_ho" not in correctness
    assert "eval/rubric.md" in support
    assert "eval/rubric.md" in correctness
    assert "eval/judge_brief_support.md" in support
    assert "eval/judge_brief_correctness.md" in correctness


def test_briefs_contain_no_batch_specific_paths():
    for name in ("brief_support", "brief_correctness"):
        text = read_locked(name)
        assert ".cache" not in text
        assert "batches" not in text
        assert "verdicts/" not in text


def test_briefs_carry_the_tool_allow_list_and_the_repo_rules_notice():
    support, correctness = read_locked("brief_support"), read_locked("brief_correctness")

    for text in (support, correctness):
        assert REPO_RULES_NOTICE in text
        assert "`orca `" in text
        assert "`Skill`" in text
        assert "`orchestration`" in text
        assert "orca skills get" in text
        assert "worker_done" in text
        assert "```" not in text  # a worker must not learn to wrap its verdict file in a fence
    assert any("`reference`" in line and "đáp án" in line for line in correctness.splitlines())
    assert any(
        "`sources[*].context_text`" in line and "chunk" in line for line in support.splitlines()
    )

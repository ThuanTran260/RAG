"""Judge batches of the Week 5 answer evaluation: build, merge, repeat sample and agreement.

    uv run python -m eval.judge_batches build --pass support|correctness --answers A --out-dir D
    uv run python -m eval.judge_batches merge --pass P --answers A --dir D --out V
    uv run python -m eval.judge_batches sample --pass P --answers A --first V --first-map M
        --seed N --n 20 --out-dir D
    uv run python -m eval.judge_batches agreement --first V --repeat V2 --out TXT

``build`` turns the answers of a run into judge units and cuts them into batches of about 40.
A worker of Opus reads one batch and writes one verdict file; ``merge`` validates the verdict
files and writes the merged verdict file that ``eval.answer_metrics`` reads.

The two passes are kept apart by structure (spec 9). A support unit holds a question, one claim and
the ``context_text`` of the chunks that claim cites; a correctness unit holds a question, the claim
texts and the ``context_text`` of the gold chunks. No unit holds a gold id, a group, a note, a pair,
a chunk id, a source id or a verdict of the other pass. The table that maps a ``unit_id`` back to
its question lives in ``map.json``, outside the ``batches/`` directory the workers read.

The rubric and the two briefs are locked from the first run (spec 8.4): ``build`` refuses when a
sha256 differs from the one in the run meta, and ``merge`` refuses when one differs from the one in
``map.json``.
"""

import argparse
import json
import os
import random
import re
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from eval.answer_metrics import Ratio
from eval.answer_rows import (
    LEVELS_BY_KIND,
    LOCKED_FILES,
    AnswerFileError,
    AnswerRow,
    Kind,
    Pass,
    VerdictRow,
    load_answers,
    load_verdicts,
    sha256_file,
)
from eval.questions import Question, QuestionFileError, load_questions
from eval.run_eval import meta_path
from ingestion.documents import REPO_ROOT
from ingestion.index import load_chunks
from ingestion.models import Chunk

SPLIT_SEED = 29
BATCH_TARGET = 40
PASSES: tuple[Pass, ...] = ("support", "correctness")
# Spec 6.7: the answer a correctness worker reads has no [S#] markers.
SOURCE_MARKER = re.compile(r"\s*\[S\d+(?:,\s*S\d+)*\]")
VERDICT_KEYS = {"unit_id", "verdict", "reason"}
SHOWN_IDS = 5  # unit ids named in one merge problem


class BuildError(ValueError):
    """The batches cannot be built; the message is one line."""


class MergeError(ValueError):
    """The verdict files cannot be merged; ``problems`` lists every one of them."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = list(problems)


@dataclass(frozen=True)
class Unit:
    """One thing to judge. ``content`` holds exactly the fields a worker sees, without the id."""

    question_id: str
    kind: Kind
    index: int | None
    content: dict


# --- units -----------------------------------------------------------------------------------------


def _answered_result(question: Question, row: AnswerRow):
    if row.outcome != "answered" or row.result is None:
        raise BuildError(f"{question.id}: only an answered row can be judged ({row.outcome})")
    return row.result


def _chunk(chunks_by_id: Mapping[str, Chunk], chunk_id: str, where: str) -> Chunk:
    chunk = chunks_by_id.get(chunk_id)
    if chunk is None:
        raise BuildError(f"{where}: chunk {chunk_id} is not in the chunk file")
    return chunk


def claim_units(
    question: Question, row: AnswerRow, chunks_by_id: Mapping[str, Chunk]
) -> list[Unit]:
    """One unit per claim: the claim and the chunks it cites, in citation order.

    ``context_text`` comes from the chunk file, not from ``CitedSource.text``: the model that wrote
    the answer saw ``context_text`` (spec 6.1).
    """
    result = _answered_result(question, row)
    cited = {source.source_id: source for source in result.sources}
    units = []
    for index, claim in enumerate(result.claims):
        sources = []
        for source_id in claim.sources:
            source = cited.get(source_id)
            if source is None:
                raise BuildError(f"{question.id}: claim {index} cites {source_id}, not in sources")
            chunk = _chunk(chunks_by_id, source.chunk_id, question.id)
            sources.append({"label": source.label, "context_text": chunk.context_text})
        content = {
            "kind": "claim",
            "question": question.question,
            "claim": claim.text,
            "sources": sources,
        }
        units.append(Unit(question.id, "claim", index, content))
    return units


def relevance_unit(question: Question, row: AnswerRow) -> Unit:
    """The answer-relevance unit: the question and every claim, no chunk."""
    result = _answered_result(question, row)
    content = {
        "kind": "relevance",
        "question": question.question,
        "claims": [claim.text for claim in result.claims],
    }
    return Unit(question.id, "relevance", None, content)


def correctness_unit(question: Question, row: AnswerRow, chunks_by_id: Mapping[str, Chunk]) -> Unit:
    """The answer-correctness unit: the claim texts and the gold chunks, nothing that was cited."""
    result = _answered_result(question, row)
    if not question.gold_ids:
        raise BuildError(f"{question.id}: a question without gold ids has no correctness unit")
    content = {
        "kind": "correctness",
        "question": question.question,
        "answer": [SOURCE_MARKER.sub("", claim.text) for claim in result.claims],
        "reference": [
            _chunk(chunks_by_id, gold_id, question.id).context_text for gold_id in question.gold_ids
        ],
    }
    return Unit(question.id, "correctness", None, content)


def build_units(
    pass_: Pass,
    questions: Sequence[Question],
    answers: Mapping[str, AnswerRow],
    chunks_by_id: Mapping[str, Chunk],
) -> dict[str, list[Unit]]:
    """The units of a pass by batch group: claims and relevance, or correctness.

    Every ``answered`` row gets claim and relevance units, out-of-scope ones too (spec 6.1); only
    the in-scope ones get a correctness unit (spec 6.7).
    """
    if pass_ == "support":
        groups: dict[str, list[Unit]] = {"claims": [], "relevance": []}
    elif pass_ == "correctness":
        groups = {"correctness": []}
    else:
        raise BuildError(f"unknown pass {pass_!r}")
    known = {question.id for question in questions}
    unknown = sorted(set(answers) - known)
    if unknown:
        raise BuildError(f"answers for questions the question file lacks: {', '.join(unknown[:5])}")
    for question in questions:
        row = answers.get(question.id)
        if row is None or row.outcome != "answered":
            continue
        if pass_ == "support":
            groups["claims"].extend(claim_units(question, row, chunks_by_id))
            groups["relevance"].append(relevance_unit(question, row))
        elif question.group != "out_of_scope":
            groups["correctness"].append(correctness_unit(question, row, chunks_by_id))
    return groups


# --- batches ---------------------------------------------------------------------------------------


def split_into_batches(
    units: Sequence[Unit],
    conflict_key: Callable[[Unit], str],
    *,
    seed: int = SPLIT_SEED,
    target: int = BATCH_TARGET,
) -> list[list[Unit]]:
    """Shuffle with the seed, then deal the units out so that no batch holds two of one key."""
    ordered = sorted(units, key=lambda u: (u.question_id, u.index if u.index is not None else -1))
    random.Random(seed).shuffle(ordered)
    if not ordered:
        return []
    keys = Counter(conflict_key(unit) for unit in ordered)
    batches: list[list[Unit]] = [
        [] for _ in range(max(-(-len(ordered) // target), max(keys.values())))
    ]
    for unit in ordered:
        # the least-filled batch without the same conflict key; ties go to the lowest index
        free = [b for b in batches if all(conflict_key(x) != conflict_key(unit) for x in b)]
        min(free, key=len).append(unit)
    return batches


def _conflict_key(pass_: Pass, questions: Sequence[Question]) -> Callable[[Unit], str]:
    """Support: one question never twice in a batch. Correctness: a pair never twice."""
    if pass_ == "correctness":
        pair_of = {question.id: question.pair_id for question in questions}
        return lambda unit: pair_of.get(unit.question_id) or unit.question_id
    return lambda unit: unit.question_id


def _draw_id(rng: random.Random, taken: set[str]) -> str:
    while True:
        unit_id = f"u{rng.getrandbits(32):08x}"
        if unit_id not in taken:
            taken.add(unit_id)
            return unit_id


def _name_and_identify(
    groups: Mapping[str, Sequence[Sequence[Unit]]], seed: int, avoid_ids: Collection[str]
) -> dict[str, list[tuple[str, Unit]]]:
    """Name each batch ``<group>-NN`` and give each unit an opaque id, after the shuffle."""
    rng = random.Random(seed)
    taken = set(avoid_ids)
    named: dict[str, list[tuple[str, Unit]]] = {}
    for group, batches in groups.items():
        for number, batch in enumerate(batches, start=1):
            named[f"{group}-{number:02d}"] = [(_draw_id(rng, taken), unit) for unit in batch]
    return named


def _digests(locked_files: Mapping[str, Path]) -> dict[str, str]:
    """``<name>_sha256`` -> sha256 of each locked file, the keys the run meta uses."""
    digests = {}
    for name, path in locked_files.items():
        try:
            digests[f"{name}_sha256"] = sha256_file(path)
        except OSError as error:
            raise BuildError(
                f"cannot read the locked file {path}: {type(error).__name__}"
            ) from None
    return digests


def _check_locked_against_the_run(
    answers_path: Path, locked_files: Mapping[str, Path]
) -> dict[str, str]:
    """Refuse when a locked file is not the one the answers were run with (spec 8.4)."""
    sidecar = meta_path(answers_path)
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise BuildError(f"cannot read the run meta {sidecar}: {type(error).__name__}") from None
    if not isinstance(meta, dict):
        raise BuildError(f"the run meta {sidecar} is not a JSON object")
    digests = _digests(locked_files)
    changed = [key.removesuffix("_sha256") for key, sha in digests.items() if meta.get(key) != sha]
    if changed:
        raise BuildError(
            f"{', '.join(changed)} differ(s) from the sha256 in {sidecar.name}; "
            "the rubric and the briefs are locked from the first run"
        )
    return digests


def _dump(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def _write_text(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        file.write(text)


def _write_directory(
    out_dir: Path,
    *,
    pass_: Pass,
    seed: int,
    answers_path: Path,
    digests: Mapping[str, str],
    named: Mapping[str, Sequence[tuple[str, Unit]]],
    repeat: bool = False,
) -> list[Path]:
    """Write ``batches/``, an empty ``verdicts/`` and ``map.json`` beside ``out_dir``, then rename."""
    mapping: dict = {
        "pass": pass_,
        "seed": seed,
        "answers_sha256": sha256_file(answers_path),
        **digests,
        "batches": {name: [unit_id for unit_id, _ in items] for name, items in named.items()},
        "units": {
            unit_id: {"question_id": unit.question_id, "kind": unit.kind, "index": unit.index}
            for items in named.values()
            for unit_id, unit in items
        },
    }
    if repeat:
        mapping["repeat"] = True
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"{out_dir.name}.tmp-", dir=out_dir.parent))
    try:
        (staging / "batches").mkdir()
        (staging / "verdicts").mkdir()
        for name, items in named.items():
            batch = {
                "batch": name,
                "pass": pass_,
                "units": [{"unit_id": unit_id, **unit.content} for unit_id, unit in items],
            }
            _write_text(staging / "batches" / f"{name}.json", _dump(batch))
        _write_text(staging / "map.json", _dump(mapping))
        staging.rename(out_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return [out_dir / "batches" / f"{name}.json" for name in named]


def build(
    pass_: Pass,
    questions: Sequence[Question],
    answers: Mapping[str, AnswerRow],
    chunks_by_id: Mapping[str, Chunk],
    answers_path: Path,
    out_dir: Path,
    *,
    locked_files: Mapping[str, Path] = LOCKED_FILES,
) -> list[Path]:
    """Build the batches of a pass into a new ``out_dir``; nothing is left behind on failure."""
    if out_dir.exists():
        raise BuildError(f"{out_dir} already exists; build into a new directory")
    digests = _check_locked_against_the_run(answers_path, locked_files)
    groups = build_units(pass_, questions, answers, chunks_by_id)
    conflict_key = _conflict_key(pass_, questions)
    split = {
        group: split_into_batches(units, conflict_key, seed=SPLIT_SEED, target=BATCH_TARGET)
        for group, units in groups.items()
    }
    if not any(split.values()):
        raise BuildError("the answer file has no unit to judge in this pass")
    named = _name_and_identify(split, SPLIT_SEED, ())
    return _write_directory(
        out_dir,
        pass_=pass_,
        seed=SPLIT_SEED,
        answers_path=answers_path,
        digests=digests,
        named=named,
    )


# --- merge -----------------------------------------------------------------------------------------


def _read_map(out_dir: Path) -> dict:
    path = out_dir / "map.json"
    try:
        mapping = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise MergeError([f"cannot read {path}: {type(error).__name__}"]) from None
    if not isinstance(mapping, dict) or not {"pass", "batches", "units"} <= set(mapping):
        raise MergeError([f"{path} is not a map file of judge_batches"])
    return mapping


def _read_verdict_file(
    path: Path,
    batch: str,
    unit_ids: Collection[str],
    origin: Mapping[str, Mapping],
    problems: list[str],
) -> dict[str, tuple[str, str]]:
    """The valid verdicts of one file by unit id; every problem is added to ``problems``."""
    found: dict[str, tuple[str, str]] = {}
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        problems.append(f"{path}: not valid UTF-8 text")
        return found
    for number, raw in enumerate(text.split("\n"), start=1):
        line = raw.strip()
        if not line:
            continue
        where = f"{path}:{number}"
        if line.startswith("```"):
            problems.append(f"{where}: a code fence is not allowed; the file is bare JSON lines")
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as error:
            problems.append(f"{where}: invalid JSON ({error.msg})")
            continue
        if not isinstance(data, dict) or set(data) != VERDICT_KEYS:
            problems.append(f"{where}: each line needs exactly the keys unit_id, verdict, reason")
            continue
        unit_id, verdict, reason = data["unit_id"], data["verdict"], data["reason"]
        if not all(isinstance(value, str) for value in (unit_id, verdict, reason)):
            problems.append(f"{where}: unit_id, verdict and reason must be strings")
        elif unit_id in found:
            problems.append(f"{where}: duplicate unit_id {unit_id} in batch {batch}")
        elif unit_id not in unit_ids:
            problems.append(f"{where}: unit_id {unit_id} is not in batch {batch}")
        elif verdict not in LEVELS_BY_KIND[origin[unit_id]["kind"]]:
            problems.append(f"{where}: level not allowed for kind {origin[unit_id]['kind']}")
        else:
            found[unit_id] = (verdict, reason)
    return found


def _display_path(path: Path) -> str:
    """Repo-relative when the file is in the repo, else its name; no machine path in a meta."""
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def merge(
    pass_: Pass,
    out_dir: Path,
    answers_path: Path,
    out_path: Path,
    *,
    locked_files: Mapping[str, Path] = LOCKED_FILES,
) -> int:
    """Validate every verdict file of ``out_dir`` and write the merged file; returns the count.

    Every problem is collected before anything is written, and nothing is written when there is one.
    """
    mapping = _read_map(out_dir)
    if mapping["pass"] != pass_:
        raise MergeError([f"{out_dir} was built for the pass {mapping['pass']!r}, not {pass_!r}"])
    problems: list[str] = []
    for name, path in locked_files.items():
        try:
            current = sha256_file(path)
        except OSError as error:
            problems.append(f"cannot read the locked file {path}: {type(error).__name__}")
            continue
        if current != mapping.get(f"{name}_sha256"):
            problems.append(f"{name} changed since build: its sha256 differs from map.json")
    try:
        if sha256_file(answers_path) != mapping.get("answers_sha256"):
            problems.append(
                "the answers file changed since build: its sha256 differs from map.json"
            )
    except OSError as error:
        problems.append(f"cannot read the answers file {answers_path}: {type(error).__name__}")

    expected: dict[str, list[str]] = mapping["batches"]
    origin: dict[str, dict] = mapping["units"]
    files = {path.stem: path for path in sorted((out_dir / "verdicts").glob("*.jsonl"))}
    for name in sorted(set(files) - set(expected)):
        problems.append(f"{files[name]}: no batch of this name in map.json")
    verdicts: dict[str, tuple[str, str]] = {}
    for name, unit_ids in expected.items():
        path = files.get(name)
        if path is None:
            problems.append(f"{name}: the batch has no verdict file")
            continue
        found = _read_verdict_file(path, name, set(unit_ids), origin, problems)
        missing = [unit_id for unit_id in unit_ids if unit_id not in found]
        if missing:
            shown = ", ".join(missing[:SHOWN_IDS]) + (", ..." if len(missing) > SHOWN_IDS else "")
            problems.append(f"{name}: {len(missing)} unit_id(s) have no verdict: {shown}")
        verdicts.update(found)
    if problems:
        raise MergeError(problems)

    rows = sorted(
        (
            VerdictRow(
                question_id=origin[unit_id]["question_id"],
                kind=origin[unit_id]["kind"],
                index=origin[unit_id]["index"],
                verdict=verdict,
                reason=reason,
            )
            for unit_id, (verdict, reason) in verdicts.items()
        ),
        key=lambda row: (row.question_id, row.kind, -1 if row.index is None else row.index),
    )
    meta = {
        "pass": pass_,
        "answers": _display_path(answers_path),
        "answers_sha256": mapping["answers_sha256"],
        **{
            key: mapping[key]
            for key in mapping
            if key.endswith("_sha256") and key != "answers_sha256"
        },
        "units": len(rows),
        "batches": len(expected),
        "merged_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = meta_path(out_path)
    staged = [
        (
            out_path.with_name(out_path.name + ".tmp"),
            "".join(row.model_dump_json() + "\n" for row in rows),
        ),
        (sidecar.with_name(sidecar.name + ".tmp"), _dump(meta)),
    ]
    for path, text in staged:
        _write_text(path, text)
    for (path, _), target in zip(staged, (out_path, sidecar)):
        os.replace(path, target)
    return len(rows)


# --- repeat sample ---------------------------------------------------------------------------------


def sample_keys(
    verdict_rows: Sequence[VerdictRow],
    questions: Sequence[Question],
    *,
    kind: Kind,
    n: int,
    seed: int,
) -> list[tuple[str, Kind, int | None]]:
    """``n`` keys drawn with the seed from the sorted keys of the verdicts of one kind (spec 6.5).

    Claim verdicts count only for in-scope questions (spec 6.4); correctness verdicts all do.
    """
    in_scope = {question.id for question in questions if question.group != "out_of_scope"}
    keys = sorted(
        {
            (row.question_id, row.kind, row.index)
            for row in verdict_rows
            if row.kind == kind and (kind != "claim" or row.question_id in in_scope)
        }
    )
    if n > len(keys):
        raise BuildError(f"cannot sample {n} of {len(keys)} {kind} verdicts")
    return random.Random(seed).sample(keys, n)


def build_repeat(
    pass_: Pass,
    keys: Sequence[tuple[str, Kind, int | None]],
    questions: Sequence[Question],
    answers: Mapping[str, AnswerRow],
    chunks_by_id: Mapping[str, Chunk],
    answers_path: Path,
    out_dir: Path,
    *,
    seed: int,
    avoid_ids: Collection[str] = (),
    locked_files: Mapping[str, Path] = LOCKED_FILES,
) -> list[Path]:
    """One batch with the units of ``keys``, for one fresh worker (spec 6.5, 6.7).

    Two claims of one question may share this batch: it only measures the stability of the judge.
    Unit ids come from ``random.Random(seed)`` and skip ``avoid_ids``, the ids of the first pass.
    """
    if out_dir.exists():
        raise BuildError(f"{out_dir} already exists; build into a new directory")
    digests = _check_locked_against_the_run(answers_path, locked_files)
    if not keys:
        raise BuildError("no key to repeat")
    if len(set(keys)) != len(keys):
        raise BuildError("a key to repeat is listed twice")
    by_id = {question.id: question for question in questions}
    allowed = {"support": ("claim", "relevance"), "correctness": ("correctness",)}.get(pass_)
    if allowed is None:
        raise BuildError(f"unknown pass {pass_!r}")
    units = []
    for question_id, kind, index in keys:
        question, row = by_id.get(question_id), answers.get(question_id)
        if question is None or row is None:
            raise BuildError(f"{question_id}: no question or no answer row for this key")
        if kind not in allowed:
            raise BuildError(f"{question_id}: a {kind} verdict does not belong to the {pass_} pass")
        if kind == "claim":
            claims = claim_units(question, row, chunks_by_id)
            if index is None or not 0 <= index < len(claims):
                raise BuildError(f"{question_id}: no claim {index}")
            units.append(claims[index])
        elif kind == "relevance":
            units.append(relevance_unit(question, row))
        else:
            units.append(correctness_unit(question, row, chunks_by_id))
    named = _name_and_identify({"repeat": [units]}, seed, avoid_ids)
    return _write_directory(
        out_dir,
        pass_=pass_,
        seed=seed,
        answers_path=answers_path,
        digests=digests,
        named=named,
        repeat=True,
    )


def agreement(first: Sequence[VerdictRow], repeat: Sequence[VerdictRow]) -> Ratio:
    """How many repeat verdicts have the level of the first pass, over the repeat verdicts."""
    levels = {(row.question_id, row.kind, row.index): row.verdict for row in first}
    same = 0
    for row in repeat:
        key = (row.question_id, row.kind, row.index)
        if key not in levels:
            raise BuildError(
                f"the repeat verdict of {row.question_id} ({row.kind}) has no first one"
            )
        same += levels[key] == row.verdict
    return Ratio(same, len(repeat))


# --- command line ----------------------------------------------------------------------------------


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and merge the judge batches of Week 5.")
    commands = parser.add_subparsers(dest="command", required=True)

    def common(command: argparse.ArgumentParser, *, inputs: bool) -> None:
        command.add_argument("--pass", dest="pass_", choices=PASSES, required=True)
        command.add_argument("--answers", type=Path, required=True, help="answer file of the run")
        if inputs:
            command.add_argument(
                "--questions", type=Path, default=REPO_ROOT / "eval" / "questions.jsonl"
            )
            command.add_argument(
                "--chunks", type=Path, default=REPO_ROOT / "data" / "processed" / "chunks.jsonl"
            )

    build_cmd = commands.add_parser("build", help="cut the units of a pass into batches")
    common(build_cmd, inputs=True)
    build_cmd.add_argument("--out-dir", type=Path, required=True, help="a directory that is new")

    merge_cmd = commands.add_parser("merge", help="validate the verdict files and merge them")
    common(merge_cmd, inputs=False)
    merge_cmd.add_argument("--dir", type=Path, required=True, help="the out-dir of build")
    merge_cmd.add_argument("--out", type=Path, required=True, help="merged verdict file")

    sample_cmd = commands.add_parser("sample", help="build the batch of a repeat judging")
    common(sample_cmd, inputs=True)
    sample_cmd.add_argument("--first", type=Path, required=True, help="merged verdicts of the pass")
    sample_cmd.add_argument("--first-map", type=Path, required=True, help="map.json of the pass")
    sample_cmd.add_argument("--seed", type=int, required=True)
    sample_cmd.add_argument("--n", type=int, default=20)
    sample_cmd.add_argument("--out-dir", type=Path, required=True, help="a directory that is new")

    agreement_cmd = commands.add_parser("agreement", help="count the equal levels of two passes")
    agreement_cmd.add_argument("--first", type=Path, required=True)
    agreement_cmd.add_argument("--repeat", type=Path, required=True)
    agreement_cmd.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def _load_inputs(args: argparse.Namespace):
    questions = load_questions(args.questions)
    chunks_by_id = {chunk.id: chunk for chunk in load_chunks(args.chunks)}
    return questions, load_answers(args.answers), chunks_by_id


def _run(args: argparse.Namespace) -> None:
    if args.command == "build":
        questions, answers, chunks_by_id = _load_inputs(args)
        paths = build(
            args.pass_,
            questions,
            answers,
            chunks_by_id,
            args.answers,
            args.out_dir,
            locked_files=LOCKED_FILES,
        )
        units = sum(len(unit_ids) for unit_ids in _read_map(args.out_dir)["batches"].values())
        print(
            f"Đã tạo {len(paths)} batch ({units} đơn vị) cho lượt {args.pass_} trong {args.out_dir}"
        )
        for path in paths:
            print(path)
    elif args.command == "merge":
        count = merge(args.pass_, args.dir, args.answers, args.out, locked_files=LOCKED_FILES)
        print(f"Đã gộp {count} verdict vào {args.out}")
    elif args.command == "sample":
        questions, answers, chunks_by_id = _load_inputs(args)
        kind: Kind = "claim" if args.pass_ == "support" else "correctness"
        keys = sample_keys(
            load_verdicts(args.first), questions, kind=kind, n=args.n, seed=args.seed
        )
        try:
            first_map = json.loads(args.first_map.read_text(encoding="utf-8-sig"))
            first_ids = set(first_map["units"])
            map_pass, map_answers = first_map["pass"], first_map["answers_sha256"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise BuildError(
                f"cannot read the map {args.first_map}: {type(error).__name__}"
            ) from None
        if map_pass != args.pass_ or map_answers != sha256_file(args.answers):
            raise BuildError(
                f"the map {args.first_map} is not the map of the {args.pass_} pass of this run"
            )
        paths = build_repeat(
            args.pass_,
            keys,
            questions,
            answers,
            chunks_by_id,
            args.answers,
            args.out_dir,
            seed=args.seed,
            avoid_ids=first_ids,
            locked_files=LOCKED_FILES,
        )
        print(f"Đã tạo batch chấm lặp {len(keys)} đơn vị: {paths[0]}")
    else:
        ratio = agreement(load_verdicts(args.first), load_verdicts(args.repeat))
        line = f"{ratio.num}/{ratio.den} cùng mức"
        print(line)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        _write_text(args.out, line + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    # Windows consoles may not use UTF-8; Vietnamese output must not crash.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    args = _parse(argv)
    try:
        _run(args)
    except MergeError as error:
        for problem in error.problems:
            print(problem, file=sys.stderr)
        return 1
    except (BuildError, AnswerFileError, QuestionFileError) as error:
        print(str(error), file=sys.stderr)
        return 1
    except ValidationError:
        print("cannot read the chunk file: a line is not a chunk", file=sys.stderr)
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

"""Run ask over the question set and keep one answer line per question (Week 5 spec 5.1, 8.1-8.5).

    uv run python -m eval.run_answers --out eval/answers/<date>-<run>.jsonl
        [--questions PATH] [--drop-gold-articles] [--phase1-meta PATH] [--control-meta PATH]

Every question goes through the three calls of ``app.rag.ask``: prepare_query, retrieve, generate.
The answer file is only appended to, so a run that died can be resumed: only the questions without
a line, or whose line is ``error``, run again. A ``.meta.json`` beside the file records the setup.

Exit codes: 0 every question has a settled outcome; 1 the run stopped or a gate refused it;
2 the pass is done (or the invocation limit is reached) but ``error`` lines remain.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import tomllib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from pydantic import ValidationError
from qdrant_client.http.exceptions import UnexpectedResponse

from app.core.config import Settings, get_settings
from app.rag.article_refs import article_refs
from app.rag.ask import settings_error_line
from app.rag.embedder import EmbeddingModelUnavailableError
from app.rag.generate import AnswerValidationError, generate
from app.rag.llm import (
    LLMBadResponseError,
    LLMClient,
    LLMError,
    LLMRateLimitError,
    LLMUnavailableError,
    build_llm_client,
)
from app.rag.prompts import GenerationInputError
from app.rag.retriever import (
    CollectionNotIndexedError,
    InvalidCollectionDataError,
    InvalidQueryError,
    RetrievedChunk,
    default_retriever,
    prepare_query,
    retrieve,
)
from app.rag.store import QdrantUnavailableError, qdrant_errors, rejection_message
from eval.answer_rows import (
    LOCKED_FILES,
    AnswerFileError,
    AnswerRow,
    Outcome,
    answer_line,
    load_answers,
    sha256_file,
)
from eval.questions import Question, QuestionFileError, load_questions
from eval.run_eval import meta_path, questions_digest
from ingestion.documents import REPO_ROOT

ASK_K = 5
PROBE_RETRIEVE_K = 30
PROBE_KEPT = 5
RETRY_WAITS = (5, 20, 60)  # seconds to wait before retry 1, 2 and 3
MAX_RESUMES = 3  # invocations after the first one while error lines remain
RETRYABLE = (LLMRateLimitError, LLMUnavailableError, LLMBadResponseError)
# Setup, infrastructure or code problems: they stop the whole run and write no line.
STOPPING = (
    InvalidQueryError,
    QdrantUnavailableError,
    CollectionNotIndexedError,
    InvalidCollectionDataError,
    EmbeddingModelUnavailableError,
    GenerationInputError,
)

MODE_NORMAL = "normal"
MODE_PROBE = "drop-gold-articles"
SHIPPED_RETRIEVAL_MODE = "dense"
SHIPPED_LLM_MODEL = "gemini-3.5-flash-lite"
PACKAGE_NAMES = ("torch", "sentence-transformers", "qdrant-client", "google-genai")
OUTCOMES: tuple[Outcome, ...] = ("answered", "insufficient", "invalid_answer", "error")

# What git must find unchanged and committed before the first question (spec 8.2).
CLEAN_TREE_PATHSPECS = (
    "app",
    "ingestion",
    "eval/*.py",
    "pyproject.toml",
    "uv.lock",
    "eval/rubric.md",
    "eval/judge_brief_support.md",
    "eval/judge_brief_correctness.md",
)
# Where phase 2 may not differ from phase 1 (spec 8.5).
PHASE2_FROZEN_PATHS = ("app/rag", "app/core", "ingestion", "data/processed")
PHASE2_META_FIELDS = (
    "retrieval_mode",
    "article_promotion",
    "collection",
    "collection_points",
    "requested_model",
    "packages",
    "rubric_sha256",
    "brief_support_sha256",
    "brief_correctness_sha256",
)
# The meta fields that must agree before a run is resumed: rows of one file must come from one
# setup, and the meta records the setup of the first invocation (spec 8.1).
RESUME_META_FIELDS = ("commit", "questions_digest", "mode", *PHASE2_META_FIELDS)

RunGit = Callable[[list[str]], str]


class RunStopped(RuntimeError):
    """The run cannot go on; the message is one line and no line was written for the question."""


class InvocationLimitError(RunStopped):
    """Error lines remain after the first run and the allowed resumes: the user must decide."""


@dataclass(frozen=True)
class RunReport:
    ran: int  # lines written by this invocation
    outcomes: dict[str, int]  # over every line of the file
    error_ids: list[str]
    invocations: int = 1  # invocations recorded in the meta, this one included


@dataclass
class RunContext:
    retrieve: Callable[[str, int], Sequence[RetrievedChunk]]
    llm: LLMClient
    meta_base: dict
    sleep: Callable[[float], None] = time.sleep
    drop_gold_articles: bool = False


# --- one question --------------------------------------------------------------------------------


def answer_question(
    question: Question,
    retrieve: Callable[[str, int], Sequence[RetrievedChunk]],
    client: LLMClient,
    *,
    drop_gold_articles: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> AnswerRow:
    """The three calls of ask for one question; retries around generate only.

    The probe retrieves PROBE_RETRIEVE_K chunks, drops those of the gold articles and keeps the
    first PROBE_KEPT. Errors that stop the run propagate; the others become the row.
    """
    k = PROBE_RETRIEVE_K if drop_gold_articles else ASK_K
    query = prepare_query(question.question, k)
    contexts = list(retrieve(query, k))
    dropped_ids: list[str] = []
    if drop_gold_articles:
        gold = set(question.gold_articles)
        dropped_ids = [c.chunk.id for c in contexts if c.chunk.article in gold]
        contexts = [c for c in contexts if c.chunk.article not in gold][:PROBE_KEPT]
    retrieved_ids = [c.chunk.id for c in contexts]

    attempts = 0
    retry_errors: list[str] = []
    while True:
        attempts += 1
        try:
            result = generate(query, contexts, client)
        except RETRYABLE as error:
            retry_errors.append(type(error).__name__)
            if attempts > len(RETRY_WAITS):
                return AnswerRow(
                    id=question.id,
                    question=question.question,
                    outcome="error",
                    attempts=attempts,
                    retry_errors=retry_errors,
                    code=None,
                    error=type(error).__name__,
                    retrieved_ids=retrieved_ids,
                    dropped_ids=dropped_ids,
                    result=None,
                )
            sleep(RETRY_WAITS[attempts - 1])
            continue
        except AnswerValidationError as error:
            return AnswerRow(
                id=question.id,
                question=question.question,
                outcome="invalid_answer",
                attempts=attempts,
                retry_errors=retry_errors,
                code=error.code,
                error=None,
                retrieved_ids=retrieved_ids,
                dropped_ids=dropped_ids,
                result=None,
            )
        return AnswerRow(
            id=question.id,
            question=question.question,
            outcome=result.status,
            attempts=attempts,
            retry_errors=retry_errors,
            code=None,
            error=None,
            retrieved_ids=retrieved_ids,
            dropped_ids=dropped_ids,
            result=result,
        )


def _stop_line(question_id: str, error: Exception) -> str:
    if isinstance(error, UnexpectedResponse):
        text = rejection_message(error, searching=True)
    elif isinstance(error, LLMError):
        text = f"LLM: {error}"
    else:
        text = str(error)
    return f"stopped at {question_id}: {' '.join(text.split())}"


# --- gates ---------------------------------------------------------------------------------------


def check_shipped_settings(settings: Settings) -> list[str]:
    """One line per setting that differs from the configuration the demo ships."""
    problems: list[str] = []
    if settings.retrieval_mode != SHIPPED_RETRIEVAL_MODE:
        problems.append(
            f"RETRIEVAL_MODE is {settings.retrieval_mode}, the shipped value is "
            f"{SHIPPED_RETRIEVAL_MODE}"
        )
    if settings.article_promotion is not True:
        problems.append("ARTICLE_PROMOTION is off, the shipped value is on")
    if settings.llm_model != SHIPPED_LLM_MODEL:
        problems.append(
            f"LLM_MODEL is {settings.llm_model}, the shipped value is {SHIPPED_LLM_MODEL}"
        )
    return problems


def check_clean_tree(run_git: RunGit, extra_paths: Sequence[str] = ()) -> list[str]:
    """One line per uncommitted or untracked path among the files that shape a run.

    ``extra_paths`` are repo-relative paths checked as well, such as the question file.
    """
    status = run_git(["status", "--porcelain", "--", *CLEAN_TREE_PATHSPECS, *extra_paths])
    return [f"uncommitted change: {line.rstrip()}" for line in status.splitlines() if line.strip()]


def repo_relative(path: Path) -> str | None:
    """The path relative to the repository with forward slashes, or None when it lies outside."""
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return None


def check_locked_files(locked_files: Mapping[str, Path] = LOCKED_FILES) -> list[str]:
    """One line per rubric or brief file that does not exist (spec 8.4 commits them first)."""
    return [
        f"missing file {path} ({name}); commit it before the first run"
        for name, path in locked_files.items()
        if not path.is_file()
    ]


def _locked_packages(lock_text: str) -> list[tuple[str, str]]:
    """(name, version) of every package in a uv.lock, except the project itself."""
    pairs = []
    for package in tomllib.loads(lock_text).get("package", []):
        source = package.get("source", {})
        if "virtual" in source or "editable" in source:
            continue
        pairs.append((package["name"], package["version"]))
    return pairs


def lock_regressions(old_lock: str, new_lock: str) -> list[str]:
    """ "name version" of each package of the old lock that the new lock no longer has."""
    kept = set(_locked_packages(new_lock))
    return [
        f"{name} {version}"
        for name, version in _locked_packages(old_lock)
        if (name, version) not in kept
    ]


def check_phase2_conditions(
    phase1_meta: Mapping, current_meta: Mapping, run_git: RunGit
) -> list[str]:
    """The three conditions of spec 8.5 for a phase 2 run; one line per violation."""
    commit = phase1_meta.get("commit")
    if not isinstance(commit, str) or not commit:
        return ["the phase 1 meta has no commit"]
    problems: list[str] = []
    changed = run_git(["diff", "--name-only", commit, "--", *PHASE2_FROZEN_PATHS])
    problems += [
        f"changed since phase 1: {line.strip()}" for line in changed.splitlines() if line.strip()
    ]
    old_lock = run_git(["show", f"{commit}:uv.lock"])
    new_lock = run_git(["show", "HEAD:uv.lock"])
    problems += [f"uv.lock lost package {pair}" for pair in lock_regressions(old_lock, new_lock)]
    problems += [
        f"meta field {field} differs from phase 1"
        for field in PHASE2_META_FIELDS
        if phase1_meta.get(field) != current_meta.get(field)
    ]
    return problems


def check_control_meta(control_meta: Mapping, commit: str, digest: str) -> list[str]:
    """The control run is a normal run of the same questions, on the same commit (spec 7.3, 8.5)."""
    problems = []
    if control_meta.get("commit") != commit:
        problems.append("the control run was made on another commit than this probe run")
    if control_meta.get("mode") != MODE_NORMAL:
        problems.append("the control run is not a normal run (mode is not normal)")
    if control_meta.get("questions_digest") != digest:
        problems.append("the control run used other questions than this probe run")
    return problems


# --- meta ----------------------------------------------------------------------------------------


def build_meta(
    settings: Settings,
    *,
    commit: str,
    questions_path: Path,
    mode: str,
    points: int,
    packages: Mapping[str, str],
    locked_files: Mapping[str, Path] = LOCKED_FILES,
) -> dict:
    """The meta of a run. Every field is listed by hand: never a dump of the settings (the key)."""
    probe = mode == MODE_PROBE
    return {
        "commit": commit,
        "mode": mode,
        "retrieval_mode": settings.retrieval_mode,
        "article_promotion": settings.article_promotion,
        "collection": settings.retrieval_collection_name,
        "collection_points": points,
        "k": ASK_K,
        "retrieve_k": PROBE_RETRIEVE_K if probe else None,
        "kept": PROBE_KEPT if probe else None,
        "requested_model": settings.llm_model,
        "response_models": [],
        "packages": dict(packages),
        "questions_digest": questions_digest(questions_path),
        "rubric_sha256": sha256_file(locked_files["rubric"]),
        "brief_support_sha256": sha256_file(locked_files["brief_support"]),
        "brief_correctness_sha256": sha256_file(locked_files["brief_correctness"]),
        "invocations": [],
        "outcomes": {},
        "phase2_violations": None,
    }


def _write_meta(path: Path, meta: Mapping) -> None:
    """Write through a .tmp file, so a failure never leaves a half-written meta."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _read_meta(path: Path) -> dict:
    try:
        meta = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise RunStopped(f"cannot read the meta file {path}: {type(error).__name__}") from None
    if not isinstance(meta, dict):
        raise RunStopped(f"the meta file {path} is not a JSON object")
    return meta


def _open_meta(out: Path, existing: Mapping[str, AnswerRow], meta_base: dict) -> dict:
    """The meta to continue: a fresh one, or the file's own after the resume checks."""
    sidecar = meta_path(out)
    if not sidecar.exists():
        if existing:
            raise RunStopped(f"{out} has answers but {sidecar} is missing; cannot resume")
        return json.loads(json.dumps(meta_base))
    meta = _read_meta(sidecar)
    for field in RESUME_META_FIELDS:
        if meta.get(field) != meta_base.get(field):
            raise RunStopped(f"cannot resume {out}: {field} differs from the first run")
    if (meta.get("phase2_violations") is None) != (meta_base.get("phase2_violations") is None):
        raise RunStopped(
            f"cannot resume {out}: --phase1-meta was given in only one of the invocations"
        )
    invocations = meta.get("invocations")
    if not isinstance(invocations, list):
        raise RunStopped(f"the meta file {sidecar} has no invocations list")
    if any(row.outcome == "error" for row in existing.values()) and len(invocations) >= (
        1 + MAX_RESUMES
    ):
        raise InvocationLimitError(
            f"{out} still has error lines after {len(invocations)} invocations: "
            "báo người dùng, đừng chạy tiếp"
        )
    return meta


# --- the run -------------------------------------------------------------------------------------


def pending_questions(
    questions: Sequence[Question], existing: Mapping[str, AnswerRow]
) -> list[Question]:
    """The questions without a line, or whose line is ``error``; settled ones never run again."""
    return [q for q in questions if q.id not in existing or existing[q.id].outcome == "error"]


def _with_history(row: AnswerRow, superseded: AnswerRow | None) -> AnswerRow:
    """Carry the failed attempts of an earlier ``error`` row of the same id into the new row.

    The last row of an id then holds the whole retry history, so the report counts the questions
    that needed a retry from the last rows alone.
    """
    if superseded is None:
        return row
    return row.model_copy(
        update={
            "attempts": superseded.attempts + row.attempts,
            "retry_errors": [*superseded.retry_errors, *row.retry_errors],
        }
    )


def _refuse_probe_questions_naming_articles(pending: Sequence[Question]) -> None:
    """The probe's unpromoted top 30 holds only if no question names an article (spec 7.1)."""
    naming = [q.id for q in pending if article_refs(prepare_query(q.question, PROBE_RETRIEVE_K))]
    if naming:
        raise RunStopped(
            f"probe questions must not name an article, but these do: {', '.join(naming)}"
        )


def wait(seconds: float) -> None:
    """The pause between retries; main reads it at call time so tests can replace it."""
    time.sleep(seconds)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _finish_meta(out: Path, meta: dict, ran: int) -> dict[str, int]:
    """Fill the last invocation, the outcome counts and the response models; write the meta."""
    rows = load_answers(out) if out.exists() else {}
    counts = Counter(row.outcome for row in rows.values())
    outcomes = {name: counts.get(name, 0) for name in OUTCOMES}
    models = set(meta.get("response_models", []))
    models.update(
        row.result.response_model
        for row in rows.values()
        if row.result is not None and row.result.response_model
    )
    meta["response_models"] = sorted(models)
    meta["outcomes"] = outcomes
    meta["invocations"][-1].update({"finished": _now(), "ran": ran})
    _write_meta(meta_path(out), meta)
    return outcomes


def run_questions(questions: Sequence[Question], out: Path, ctx: RunContext) -> RunReport:
    """Run the pending questions, appending one flushed line per question to ``out``."""
    existing = load_answers(out) if out.exists() else {}
    pending = pending_questions(questions, existing)
    if ctx.drop_gold_articles:
        _refuse_probe_questions_naming_articles(pending)
    meta = _open_meta(out, existing, ctx.meta_base)
    meta["invocations"].append({"started": _now(), "finished": None, "ran": 0})
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_meta(meta_path(out), meta)

    ran = 0
    # A hand-edited file may lack its last line break; appending would glue two JSON objects.
    needs_break = out.exists() and out.read_bytes()[-1:] not in (b"", b"\n")
    try:
        with out.open("a", encoding="utf-8", newline="\n") as file:
            if needs_break:
                file.write("\n")
            for question in pending:
                try:
                    row = answer_question(
                        question,
                        ctx.retrieve,
                        ctx.llm,
                        drop_gold_articles=ctx.drop_gold_articles,
                        sleep=ctx.sleep,
                    )
                except (*STOPPING, UnexpectedResponse, LLMError) as error:
                    raise RunStopped(_stop_line(question.id, error)) from None
                row = _with_history(row, existing.get(question.id))
                file.write(answer_line(row) + "\n")
                file.flush()
                ran += 1
    finally:
        outcomes = _finish_meta(out, meta, ran)
    error_ids = [row_id for row_id, row in load_answers(out).items() if row.outcome == "error"]
    return RunReport(ran, outcomes, error_ids, len(meta["invocations"]))


# --- command line --------------------------------------------------------------------------------


def git(args: list[str]) -> str:
    """Run git in the repository and return its stdout."""
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        raise RunStopped(f"cannot run: git {args[0]}") from None
    return done.stdout


def installed_packages() -> dict[str, str]:
    versions = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            raise RunStopped(f"package {name} is not installed") from None
    return versions


def _prepare(args: argparse.Namespace) -> tuple[list[Question], RunContext] | int:
    """Load the inputs and pass every gate; an int is the exit code of a refusal."""
    questions = load_questions(args.questions)
    if not questions:
        print(f"no questions in {args.questions}", file=sys.stderr)
        return 1
    try:
        settings = get_settings()
    except ValidationError as error:
        print(settings_error_line(error), file=sys.stderr)
        return 1
    relative = repo_relative(args.questions)  # a file outside the repository cannot be committed
    violations = [
        *check_shipped_settings(settings),
        *check_locked_files(LOCKED_FILES),
        *check_clean_tree(git, [relative] if relative else []),
    ]
    commit = git(["rev-parse", "HEAD"]).strip()
    if args.control_meta is not None:
        if not args.drop_gold_articles:
            violations.append("--control-meta belongs to a probe run: add --drop-gold-articles")
        violations += check_control_meta(
            _read_meta(args.control_meta), commit, questions_digest(args.questions)
        )
    if violations:
        for line in violations:
            print(line, file=sys.stderr)
        return 1

    llm = build_llm_client(settings)  # a missing key stops here, before Qdrant is called
    with qdrant_errors():
        points = (
            default_retriever().client.count(settings.retrieval_collection_name, exact=True).count
        )
    mode = MODE_PROBE if args.drop_gold_articles else MODE_NORMAL
    meta_base = build_meta(
        settings,
        commit=commit,
        questions_path=args.questions,
        mode=mode,
        points=points,
        packages=installed_packages(),
        locked_files=LOCKED_FILES,
    )
    if args.phase1_meta is not None:
        violations = check_phase2_conditions(_read_meta(args.phase1_meta), meta_base, git)
        if violations:
            for line in violations:
                print(line, file=sys.stderr)
            return 1
        meta_base["phase2_violations"] = []
    ctx = RunContext(
        retrieve, llm, meta_base, sleep=wait, drop_gold_articles=args.drop_gold_articles
    )
    return questions, ctx


def _run(args: argparse.Namespace) -> int:
    prepared = _prepare(args)
    if isinstance(prepared, int):
        return prepared
    questions, ctx = prepared
    report = run_questions(questions, args.out, ctx)
    counts = ", ".join(f"{name} {count}" for name, count in report.outcomes.items())
    print(f"Đã chạy {report.ran} câu. Kết cục của cả file: {counts}.")
    if report.error_ids:
        listed = f"Còn {len(report.error_ids)} câu lỗi: {', '.join(report.error_ids)}."
        if report.invocations >= 1 + MAX_RESUMES:
            # The next invocation would be refused, so do not suggest it.
            print(f"{listed} Đã chạy {report.invocations} lần: báo người dùng, đừng chạy tiếp.")
        else:
            print(f"{listed} Chạy lại đúng lệnh này để thử lại các câu đó.")
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    # Windows consoles may not use UTF-8; Vietnamese output must not crash.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Run ask over the question set, resumably.")
    parser.add_argument("--out", type=Path, required=True, help="answer file (JSONL), appended to")
    parser.add_argument("--questions", type=Path, default=REPO_ROOT / "eval" / "questions.jsonl")
    parser.add_argument(
        "--drop-gold-articles",
        action="store_true",
        help="probe: retrieve 30, drop the chunks of the gold articles, keep 5",
    )
    parser.add_argument("--phase1-meta", type=Path, help="meta of the phase 1 run (spec 8.5 gate)")
    parser.add_argument("--control-meta", type=Path, help="meta of the control run of the probe")
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except InvocationLimitError as error:
        print(str(error), file=sys.stderr)
        return 2
    except (RunStopped, QuestionFileError, AnswerFileError, *STOPPING) as error:
        print(str(error), file=sys.stderr)
        return 1
    except UnexpectedResponse as error:
        print(rejection_message(error, searching=True), file=sys.stderr)
        return 1
    except LLMError as error:
        print(f"LLM: {error}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"cannot read or write a file: {type(error).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Schema of the answer file and of the verdict file of the Week 5 answer evaluation.

An answer file holds one JSON object per line, one per question, appended as the run goes. A line
for an id replaces an earlier ``error`` line of the same id; any line after a settled one is
refused. Files are read with ``utf-8-sig`` (a BOM from a Windows tool is harmless).
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.rag.generate import GenerationResult
from ingestion.documents import REPO_ROOT

Outcome = Literal["answered", "insufficient", "invalid_answer", "error"]
Kind = Literal["claim", "relevance", "correctness"]
Pass = Literal["support", "correctness"]

SETTLED_OUTCOMES: tuple[Outcome, ...] = ("answered", "insufficient", "invalid_answer")

LEVELS_BY_KIND: dict[Kind, tuple[str, ...]] = {
    "claim": ("ung_ho", "mot_phan", "khong_ung_ho"),
    "relevance": ("dung", "mot_phan", "lac_de"),
    "correctness": ("dung", "thieu", "sai"),
}

# The rubric and the two judge briefs are committed before the first run and never edited after it.
LOCKED_FILES: dict[str, Path] = {
    "rubric": REPO_ROOT / "eval" / "rubric.md",
    "brief_support": REPO_ROOT / "eval" / "judge_brief_support.md",
    "brief_correctness": REPO_ROOT / "eval" / "judge_brief_correctness.md",
}


class AnswerFileError(ValueError):
    """An answer or verdict file breaks a rule; the message is "{path}:{line}: {reason}"."""


class AnswerRow(BaseModel):
    """What one question produced, as the answer file stores it."""

    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    outcome: Outcome
    # Calls of generate, retries included; a rerun of an ``error`` id adds to the earlier row's.
    attempts: int = Field(ge=1)
    retry_errors: list[str]  # class name of the error of each failed attempt, earlier runs too
    code: str | None  # AnswerValidationError.code, for invalid_answer only
    error: str | None  # class name of the LLMError left after the retries, for error only
    retrieved_ids: list[str]  # chunk ids given to generate, in order
    dropped_ids: list[str] = []  # chunks left out by the drop-gold-articles probe
    result: GenerationResult | None

    @model_validator(mode="after")
    def _fields_match_the_outcome(self) -> Self:
        if self.outcome in ("answered", "insufficient"):
            if self.result is None or self.result.status != self.outcome:
                raise ValueError(f"outcome {self.outcome} needs a result with the same status")
            if self.code is not None or self.error is not None:
                raise ValueError(f"outcome {self.outcome} has no code and no error")
        elif self.outcome == "invalid_answer":
            if self.code is None:
                raise ValueError("outcome invalid_answer needs a code")
            if self.result is not None or self.error is not None:
                raise ValueError("outcome invalid_answer has no result and no error")
        else:
            if self.error is None:
                raise ValueError("outcome error needs an error")
            if self.result is not None or self.code is not None:
                raise ValueError("outcome error has no result and no code")
        return self


class VerdictRow(BaseModel):
    """One merged verdict of a judge worker; ``index`` is the claim number, for claims only."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    kind: Kind
    index: int | None
    verdict: str
    reason: str

    @model_validator(mode="after")
    def _index_matches_the_kind(self) -> Self:
        if self.kind == "claim":
            if self.index is None or self.index < 0:
                raise ValueError("a claim verdict needs an index of 0 or more")
        elif self.index is not None:
            raise ValueError(f"a {self.kind} verdict has no index")
        return self


def _fail(path: Path, line: int, reason: str) -> AnswerFileError:
    return AnswerFileError(f"{path}:{line}: {reason}")


def _invalid_fields(error: ValidationError) -> str:
    """Name the failing fields only: a line can be very long and may hold chunk text."""
    names = sorted(
        {
            f"{'.'.join(str(part) for part in item['loc']) or 'line'} ({item['type']})"
            for item in error.errors(include_input=False)
        }
    )
    return ", ".join(names)


def answer_line(row: AnswerRow) -> str:
    """One JSON line without the line break; Vietnamese stays as is (no \\u escapes)."""
    return row.model_dump_json()


def load_answers(path: Path) -> dict[str, AnswerRow]:
    """Read an answer file; the last line of an id wins, but only over an ``error`` line."""
    rows: dict[str, AnswerRow] = {}
    with path.open(encoding="utf-8-sig") as lines:
        for number, raw in enumerate(lines, start=1):
            if not raw.strip():
                continue
            try:
                row = AnswerRow.model_validate_json(raw)
            except ValidationError as error:
                # A process that died while writing leaves a cut line, which lands here.
                raise _fail(path, number, f"not an answer row: {_invalid_fields(error)}") from None
            earlier = rows.get(row.id)
            if earlier is not None and earlier.outcome in SETTLED_OUTCOMES:
                raise _fail(path, number, f"{row.id} already has a settled row ({earlier.outcome})")
            rows[row.id] = row
    return rows


def load_verdicts(path: Path) -> list[VerdictRow]:
    """Read a merged verdict file; every level must belong to the kind of its row."""
    verdicts: list[VerdictRow] = []
    with path.open(encoding="utf-8-sig") as lines:
        for number, raw in enumerate(lines, start=1):
            if not raw.strip():
                continue
            try:
                data = json.loads(raw)
                row = VerdictRow.model_validate(data)
            except json.JSONDecodeError as error:
                raise _fail(path, number, f"invalid JSON ({error.msg})") from None
            except ValidationError as error:
                raise _fail(path, number, f"not a verdict row: {_invalid_fields(error)}") from None
            if row.verdict not in LEVELS_BY_KIND[row.kind]:
                raise _fail(path, number, f"level not allowed for kind {row.kind}")
            verdicts.append(row)
    return verdicts


def sha256_file(path: Path) -> str:
    """The full hex sha256 of the file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locked_digests(locked_files: Mapping[str, Path]) -> dict[str, str]:
    """name -> sha256 of each locked file."""
    return {name: sha256_file(path) for name, path in locked_files.items()}

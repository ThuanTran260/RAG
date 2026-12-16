"""Guards for the Week 5 prose in README.md and eval/results.md."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
RESULTS = ROOT / "eval" / "results.md"

FORBIDDEN = ("đã xác minh", "chính xác 100")
HEADING = "## Chất lượng câu trả lời"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def _readme_section() -> str:
    text = _read(README)
    match = re.search(rf"^{re.escape(HEADING)}\s*$", text, flags=re.MULTILINE)
    assert match is not None, f"README.md has no {HEADING!r} section"
    rest = text[match.end() :]
    following = re.search(r"^## ", rest, flags=re.MULTILINE)
    return rest[: following.start()] if following else rest


def test_docs_avoid_the_forbidden_verification_phrases():
    for path in (README, RESULTS):
        text = _read(path).casefold()
        for phrase in FORBIDDEN:
            assert phrase not in text, f"{path.name} contains {phrase!r}"


def test_readme_answer_table_leads_with_m5_and_names_both_caveats():
    section = _readme_section()
    assert "M5" in section and "M4" in section
    assert section.index("M5") < section.index("M4")
    assert "Opus chấm so với đáp án; trích đúng Điều đo tự động" in section
    assert "chưa đo" in section
    assert "lạc quan" in section
    assert "ít nhất một nguồn thuộc Điều đáp án" in section
    for metric in ("M2:", "M3:", "P1:"):
        assert re.search(rf"^\|.*{metric}.*chưa đo", section, flags=re.MULTILINE), metric
    # Context relevance is measured automatically (spec 5.7), so its row is a number.
    rows = [
        line
        for line in section.splitlines()
        if line.startswith("|") and "Ngữ cảnh có liên quan" in line
    ]
    assert len(rows) == 1
    assert "chưa đo" not in rows[0]
    assert "102/102 = 1,000" in rows[0]

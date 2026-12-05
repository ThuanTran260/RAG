"""Print Labour Code chunks from data/processed/chunks.jsonl.

Usage (from the repo root):
    python .claude/skills/labour-code-lookup/lookup.py 35            # every chunk of Điều 35
    python .claude/skills/labour-code-lookup/lookup.py d35:k1        # one chunk (short id)
    python .claude/skills/labour-code-lookup/lookup.py 45-2019-QH14:d35:k1
    python .claude/skills/labour-code-lookup/lookup.py --grep "báo trước"
    python .claude/skills/labour-code-lookup/lookup.py --json d139:k1  # raw record for fixtures

Standard library only, so it also runs under `python -I`.
Exit codes: 0 found, 1 nothing matched, 2 usage error,
3 chunks.jsonl holds a document other than the Labour Code.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CHUNKS = REPO_ROOT / "data" / "processed" / "chunks.jsonl"
ID_PREFIX = "45-2019-QH14:"
DOC_ID = ID_PREFIX.removesuffix(":")
EXIT_OTHER_DOCUMENT = 3


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def load_chunks() -> list[dict]:
    with CHUNKS.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def check_single_document(chunks: list[dict]) -> None:
    """Exit with code 3 if any chunk belongs to a document other than the Labour Code.

    Queries such as `35` match on the article number alone, so a second document
    would silently mix its Điều 35 into the output.
    """
    others = sorted({ascii(c.get("doc_id")) for c in chunks if c.get("doc_id") != DOC_ID})
    if others:
        print(
            f"unexpected doc_id values in chunks.jsonl: {', '.join(others)}; "
            f"lookup.py only knows the Labour Code ({DOC_ID}) "
            "and needs a document option first",
            file=sys.stderr,
        )
        sys.exit(EXIT_OTHER_DOCUMENT)


def select(chunks: list[dict], query: str) -> list[dict]:
    query = nfc(query.strip())
    if query.isdigit():
        return [c for c in chunks if c["article"] == int(query)]
    full_id = query if query.startswith(ID_PREFIX) else ID_PREFIX + query
    return [c for c in chunks if c["id"] == full_id]


def grep(chunks: list[dict], needle: str) -> list[dict]:
    needle = nfc(needle).casefold()
    return [c for c in chunks if needle in nfc(c["text"]).casefold()]


def show(chunk: dict) -> str:
    # repr() for article/clause makes the JSON type visible: 1 vs "1" vs None.
    return (
        f"id: {chunk['id']}\n"
        f"article: {chunk['article']!r}  clause: {chunk['clause']!r}  "
        f"article_title: {chunk['article_title']}\n"
        f"text:\n{chunk['text']}\n"
    )


def main(argv: list[str] | None = None) -> int:
    # Windows consoles may default to cp1252; never crash on Vietnamese text.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query", nargs="?", help="article number or chunk id")
    parser.add_argument("--grep", help="case-insensitive substring of the clause text")
    parser.add_argument("--json", action="store_true", help="print raw JSON records")
    args = parser.parse_args(argv)
    if (args.query is None) == (args.grep is None):
        parser.error("give exactly one of: QUERY or --grep TEXT")

    chunks = load_chunks()
    check_single_document(chunks)
    found = grep(chunks, args.grep) if args.grep else select(chunks, args.query)
    if not found:
        what = args.grep if args.grep else args.query
        print(f"no chunk matches {what!r} (articles are 1-220)", file=sys.stderr)
        return 1

    for chunk in found:
        if args.json:
            print(json.dumps(chunk, ensure_ascii=False))
        elif args.grep:
            snippet = chunk["text"].replace("\n", " ")[:160]
            print(f"{chunk['id']}  [{chunk['article_title']}]  {snippet}")
        else:
            print(show(chunk))
    print(
        f"({len(found)} chunk(s) from {CHUNKS.relative_to(REPO_ROOT).as_posix()})", file=sys.stderr
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

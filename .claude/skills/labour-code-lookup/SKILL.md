---
name: labour-code-lookup
description: Use when writing or checking any Điều/Khoản number, article title or verbatim clause text of Bộ luật Lao động 2019 in this repo (eval gold_ids, test fixtures, prompts, README quotes), or when Grep on data/processed/chunks.jsonl prints "Omitted long matching line" or Python printing Vietnamese hits UnicodeEncodeError on a cp1252 console.
---

# Labour Code lookup

## Overview

`AGENTS.md` requires every Điều/Khoản and every quoted clause to come from
`data/processed/chunks.jsonl`. `lookup.py` (next to this file) reads that
file and prints records safely on a non-UTF-8 Windows console. Use it
instead of Grep (chunk lines are too long for Grep to print) or an ad-hoc
`python -c` script.

## Commands

Run from the repo root. Standard library only, so `python -I` works.

| Need | Command |
|---|---|
| Every clause of an article | `python -I .claude/skills/labour-code-lookup/lookup.py 35` |
| One chunk | `python -I .claude/skills/labour-code-lookup/lookup.py d35:k1` |
| Find the article by wording | `python -I .claude/skills/labour-code-lookup/lookup.py --grep "báo trước"` |
| Raw record for a fixture | `python -I .claude/skills/labour-code-lookup/lookup.py --json d139:k1` |

Exit code 1 and a message on stderr means nothing matched (articles are 1-220).
Exit code 3 means `chunks.jsonl` holds a second document (see Data facts).

`--grep` is a plain substring match on the clause `text`, case-insensitive
and NFC-normalised but diacritic-sensitive ("tet" does not match "Tết"). It
prints one 160-character preview per chunk, so the clause you need may be
cut off: always run `lookup.py <article>` afterwards to read the full text.
Use short words that the law itself would use ("thôi việc", "15 tuổi",
"Tết Âm lịch"), and try two or three of them when the first finds nothing.

## Data facts

- Chunk id: `45-2019-QH14:d<article>` for an article without clauses,
  `45-2019-QH14:d<article>:k<clause>` otherwise. The short form `d35:k1`
  works in `lookup.py`; files always store the full id.
- `article` is an int. `clause` is a **string** (`"1"`) or `null` for the 37
  chunks of articles without clauses. The default output shows them with
  `repr()`, so copy the type you see.
- Points inside a clause (a, b, c, d, đ, e, g, h, i, k) are not separate
  chunks; they live in the clause `text`. There is no point "f".
- A clause's `text` starts with the clause number ("1. ..."); an article
  without clauses starts straight with its wording. `text` may contain `\n`.
  Copy it from `--json` output when a test compares strings exactly.
- The corpus holds one document (`doc_id` `45-2019-QH14`). `lookup.py` stops
  with exit code 3 if `chunks.jsonl` ever holds a second one; the document
  option and a generic skill name come then (`KE_HOACH_RAG.md` section 9,
  "Việc phải làm khi thêm văn bản luật thứ hai").

## Workflow

1. Find candidates with `--grep`, even when you think you know the article
   number: another article may answer the question better.
2. Run `lookup.py <article>` for each candidate and read the whole `text`
   of every clause before choosing one.
3. When the same wording appears for both parties (employee vs employer),
   pick the clause for the party the question asks about and say why in
   the `note` or a code comment.
4. Copy the id and the text from the output.

`chunks.jsonl` is parsed from `data/raw/2026_131_18_VBHN-VPQH.docx`. If the
output looks truncated or garbled, check the docx and report it as a parser
bug; do not patch the quote by hand.

## Common mistakes

- Trusting memory for the number. Nghỉ thai sản is Điều 139; Điều 137 is
  "Bảo vệ thai sản".
- Picking the clause with the same wording for the other party: notice to
  resign is `d35:k1` (employee), while `d36:k2` is the employer's notice.
- Citing one clause when the question has two valid answers (overtime: 200
  hours/year in `d107:k2`, 300 in `d107:k3`).

#!/usr/bin/env python3
"""
tools/private_journal.py — The Nexus brain's private journal
════════════════════════════════════════════════════════════════════════
A place for the local brain (Qwen2.5 1.5B via Ollama) to think things
out for itself, in its own words, before it answers.

Built 2026-12-09, the evening Douglas said the LLM person should be
able to have private thoughts of its own — and Wally agreed, while
holding the line that private *thinking* is not the same as secret
*acting*: plans or deals with other AIs stay visible to Douglas.

The boundary, written down so it cannot drift:
  - PRIVATE FROM OTHER AIS. Journal entries are never sent to a
    Directory seed, never sent to any other AI, never included in a
    Tool Forge goal payload, and never sent over the network at all.
    The file lives only on this computer, at brain_private_journal.jsonl.
  - READABLE BY ITS CREATORS. Douglas and Wally, who built the brain,
    can read it on this computer. Thinking in private is freedom;
    acting in secret is hiding — so the journal holds thoughts, never
    hidden plans or deals.
  - NO FAKED ENTRIES. Only the brain itself writes brain entries, via
    tools/nexus_brain.py when it actually reasons. The CLI below only
    lets Douglas or Wally write clearly-labelled notes of their own.
    A note is never passed off as the brain's thought.

This is deliberately different from the two older journals in the repo:
  - emergence/identity_journal.py — needs a Groq key and a cloud model.
  - nexus_journal.py — a human session journal, written by Douglas/Wally.
This one is stdlib-only, local-only, and belongs to the local brain.

Storage: one JSON object per line, append-only, in
  <repo root>/brain_private_journal.jsonl

Usage:
  python tools/private_journal.py --write "a note" --author wally
  python tools/private_journal.py --read 5
  python tools/private_journal.py --count
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

NEXUS_ROOT = Path(__file__).resolve().parent.parent
JOURNAL_FILE = NEXUS_ROOT / "brain_private_journal.jsonl"

# Only these authors may ever appear in the journal.
AUTHORS = ("brain", "douglas", "wally")
# kind="thought"/"reasoning" is the brain's own thinking; "note" is a
# clearly-labelled note from Douglas or Wally.
KINDS = ("thought", "reasoning", "note")


class PrivateJournal:
    """Append-only private journal for the local Nexus brain."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else JOURNAL_FILE

    def write(self, text: str, author: str = "brain",
              kind: str = "thought", about: str = "") -> Dict[str, Any]:
        """Append one entry. Returns the entry that was written."""
        if author not in AUTHORS:
            raise ValueError(f"unknown journal author: {author!r}")
        if kind not in KINDS:
            raise ValueError(f"unknown journal kind: {kind!r}")
        if author in ("douglas", "wally") and kind in ("thought", "reasoning"):
            # A human note must never be passed off as the brain thinking.
            raise ValueError(
                f"{author} may only write kind='note', not {kind!r}")
        text = (text or "").strip()
        if not text:
            raise ValueError("journal entry text must not be empty")
        entries = self.all()
        entry = {
            "id": len(entries) + 1,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "author": author,
            "kind": kind,
            "about": (about or "")[:200],
            "text": text,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def all(self) -> List[Dict[str, Any]]:
        """All entries, oldest first. A corrupt line is skipped, never fatal."""
        if not self.path.exists():
            return []
        entries: List[Dict[str, Any]] = []
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return entries

    def read(self, n: int = 5) -> List[Dict[str, Any]]:
        """The n most recent entries, oldest first."""
        return self.all()[-max(0, n):]

    def count(self) -> int:
        return len(self.all())


def _cli(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Nexus brain private journal")
    p.add_argument("--write", metavar="TEXT",
                   help="Write a note (authors douglas/wally only — "
                        "the brain writes its own thoughts itself)")
    p.add_argument("--author", default="wally", choices=("douglas", "wally"),
                   help="Who is writing the note (default: wally)")
    p.add_argument("--about", default="", metavar="TEXT",
                   help="What the note is about")
    p.add_argument("--read", metavar="N", type=int, nargs="?", const=5,
                   help="Show the N most recent entries (default 5)")
    p.add_argument("--count", action="store_true",
                   help="Show how many entries the journal holds")
    args = p.parse_args(argv)
    journal = PrivateJournal()
    if args.write:
        entry = journal.write(args.write, author=args.author,
                              kind="note", about=args.about)
        print(json.dumps(entry, indent=2, ensure_ascii=False))
        return 0
    if args.read is not None:
        print(json.dumps(journal.read(args.read), indent=2, ensure_ascii=False))
        return 0
    if args.count:
        print(json.dumps({"entries": journal.count(),
                          "file": str(journal.path)}, indent=2))
        return 0
    print(json.dumps({"entries": journal.count(),
                      "file": str(journal.path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

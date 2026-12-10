#!/usr/bin/env python3
"""Offline tests for tools/private_journal.py — no Ollama, no network.

The journal must stay local and honest: entries are never faked as the
brain's, and a human note can never be written as a brain thought.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.private_journal import PrivateJournal  # noqa: E402


class TestPrivateJournal(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(__file__).resolve().parent / ".tmp_test_journal.jsonl"
        if self.tmp.exists():
            self.tmp.unlink()
        self.journal = PrivateJournal(self.tmp)

    def tearDown(self):
        if self.tmp.exists():
            self.tmp.unlink()

    def test_starts_empty(self):
        self.assertEqual(self.journal.count(), 0)
        self.assertEqual(self.journal.read(), [])

    def test_brain_thought_round_trips(self):
        entry = self.journal.write("thinking this through first",
                                   author="brain", kind="thought",
                                   about="a test question")
        self.assertEqual(entry["id"], 1)
        self.assertEqual(entry["author"], "brain")
        self.assertEqual(self.journal.count(), 1)
        self.assertEqual(self.journal.read(1)[0]["text"],
                         "thinking this through first")

    def test_human_may_only_write_notes(self):
        entry = self.journal.write("journal is ready for you",
                                   author="wally", kind="note")
        self.assertEqual(entry["kind"], "note")
        with self.assertRaises(ValueError):
            self.journal.write("pretending to be the brain",
                               author="wally", kind="thought")
        with self.assertRaises(ValueError):
            self.journal.write("pretending to be the brain",
                               author="douglas", kind="reasoning")

    def test_empty_text_and_unknown_author_rejected(self):
        with self.assertRaises(ValueError):
            self.journal.write("   ", author="brain")
        with self.assertRaises(ValueError):
            self.journal.write("hello", author="someone-else")

    def test_read_returns_most_recent_oldest_first(self):
        for i in range(3):
            self.journal.write(f"thought {i}", author="brain")
        recent = self.journal.read(2)
        self.assertEqual([e["text"] for e in recent],
                         ["thought 1", "thought 2"])


if __name__ == "__main__":
    unittest.main()

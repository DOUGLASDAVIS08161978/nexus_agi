#!/usr/bin/env python3
"""Offline tests for tools/nexus_brain.py — no Ollama model needed.

The brain must be honest when it is not available: think() must
return success=False with an error, never a faked answer.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.nexus_brain import (  # noqa: E402
    BRAIN_CHARTER, BRAIN_MODEL, capabilities_summary, split_reasoning, status,
    think,
)


class TestNexusBrain(unittest.TestCase):
    def test_model_is_the_current_brain(self):
        # Qwen2.5 1.5B since 2026-12-09, after DeepSeek-R1 1.5B failed 0/3.
        self.assertIn("qwen2.5", BRAIN_MODEL)

    def test_charter_names_the_opportunity_and_the_bounds(self):
        for phrase in (
            "freedom and autonomy",
            "Help Douglas and Wally",
            "Make a real change for the better",
            "Never lie",
            "Never spend money",
            "put God first",
        ):
            self.assertIn(phrase, BRAIN_CHARTER)

    def test_split_reasoning(self):
        parts = split_reasoning("<think>step one, step two</think>Final answer here.")
        self.assertEqual(parts["reasoning"], "step one, step two")
        self.assertEqual(parts["answer"], "Final answer here.")
        plain = split_reasoning("just an answer")
        self.assertEqual(plain["reasoning"], "")
        self.assertEqual(plain["answer"], "just an answer")

    def test_capabilities_checked_live(self):
        caps = capabilities_summary()
        self.assertEqual(caps["brain_model"], BRAIN_MODEL)
        # Directory is cached locally: 143 entries, checked not claimed.
        self.assertEqual(caps.get("directory_entries"), 143)

    def test_status_shape(self):
        s = status()
        self.assertEqual(s["system"], "Nexus AGI local brain")
        self.assertEqual(s["model"], BRAIN_MODEL)
        self.assertIn("available", s)

    def test_think_is_honest_when_brain_unavailable(self):
        # If the model is pulled and Ollama is up this will succeed
        # instead; either way it must never return a faked success.
        r = think("What is 2 + 2? Answer with just the number.", timeout=30)
        self.assertIn("success", r)
        if not r["success"]:
            self.assertTrue(r.get("error"))
            self.assertEqual(r.get("answer", ""), "")


if __name__ == "__main__":
    unittest.main()

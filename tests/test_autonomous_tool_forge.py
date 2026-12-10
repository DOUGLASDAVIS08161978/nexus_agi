"""Tests for the Autonomous Tool Forge + Nexus Directory connector.

Offline only: the Directory test uses the local cached copy
(.well-known/seeds-public.json, 143 entries). No network, no keys.
Run:  python -m unittest tests.test_autonomous_tool_forge -v
  or:  python tests/test_autonomous_tool_forge.py
"""
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools.autonomous_tool_forge import ToolForge, AutonomousToolAgent  # noqa: E402
from tools.nexus_directory import NexusDirectory  # noqa: E402


class TestDirectory(unittest.TestCase):
    def test_loads_cached_seeds(self):
        d = NexusDirectory()
        self.assertGreaterEqual(len(d.entries), 100, "expected 100+ directory entries")
        self.assertEqual(len(d.entries), 143)

    def test_search_chat(self):
        d = NexusDirectory()
        hits = d.by_capability("chat")
        self.assertGreater(len(hits), 0)
        self.assertTrue(all("chat" in (e.get("capabilities") or []) for e in hits))

    def test_no_key_entries_exist(self):
        d = NexusDirectory()
        self.assertGreater(len(d.no_key_needed()), 0)

    def test_stats(self):
        s = NexusDirectory().stats()
        self.assertEqual(s["total"], 143)
        self.assertIn("stable", s["status"])


class TestForge(unittest.TestCase):
    def setUp(self):
        self.forge = ToolForge()

    def test_forge_python_tool_and_run(self):
        r = self.forge.forge_python_tool(
            "test_adder",
            "Add params['a'] + params['b'].",
            "    return {'success': True, 'data': params.get('a', 0) + params.get('b', 0)}\n",
        )
        self.assertTrue(r.get("success"), r)
        out = self.forge.run_forged("test_adder", {"a": 2, "b": 3})
        self.assertTrue(out.get("success"))
        self.assertEqual(out.get("data"), 5)

    def test_forbidden_code_is_refused(self):
        r = self.forge.forge_python_tool(
            "test_bad",
            "tries eval",
            "    return {'success': True, 'data': eval(params.get('x', '1'))}\n",
        )
        self.assertFalse(r.get("success"))
        self.assertFalse((REPO_ROOT / "tools" / "generated" / "test_bad.py").exists())

    def test_forge_http_tool_from_directory_seed(self):
        d = NexusDirectory()
        chat = d.by_capability("chat")
        self.assertTrue(chat)
        r = self.forge.forge_http_tool(chat[0])
        # Forging succeeds (no network call at forge time); running it
        # without a key must fail honestly with "no credential".
        self.assertTrue(r.get("success"), r)
        out = self.forge.run_forged(r["name"], {})
        self.assertFalse(out.get("success"))
        self.assertIn("credential", str(out.get("error", "")).lower())

    def test_agent_stops_honestly_without_key(self):
        agent = AutonomousToolAgent()
        res = agent.run_goal("find a chat API")
        # It forges the tool, then stops because no API key is set —
        # it must not claim success, and must not loop forever.
        self.assertFalse(res.get("success"))
        self.assertLessEqual(len(res.get("steps", [])), 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)

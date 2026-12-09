"""Tests for the bounded declarative autonomous tool runtime."""
import tempfile
import unittest
from pathlib import Path

from tools.safe_tool_runtime import SafeToolRuntime, ToolRuntimeError


class SafeToolRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.runtime = SafeToolRuntime(str(Path(self.tmp.name) / "runtime.sqlite3"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_create_and_autonomously_select_and_run_pipeline(self):
        self.runtime.create_tool({
            "name": "text_summary",
            "description": "count words in text and return its lowercase form",
            "inputs": {"text": "string"},
            "steps": [
                {"id": "count", "op": "text.words", "args": {"text": {"$input": "text"}}},
                {"id": "normalized", "op": "text.lower", "args": {"text": {"$input": "text"}}},
            ],
            "output": {"words": {"$step": "count"}, "normalized": {"$step": "normalized"}},
        })
        result = self.runtime.autonomous_use("please count words and lowercase this text", {"text": "Hello Nexus"})
        self.assertEqual(result["tool"], "text_summary")
        self.assertEqual(result["result"], {"words": 2, "normalized": "hello nexus"})
        self.assertEqual(self.runtime.get_tool("text_summary")["run_count"], 1)
        self.assertEqual(self.runtime.recent_runs()[0]["status"], "success")

    def test_rejects_unknown_operations_and_malformed_references(self):
        base = {"name": "bad_tool", "description": "bad", "inputs": {},
                "steps": [{"id": "one", "op": "python.exec", "args": {}}],
                "output": {"$step": "one"}}
        with self.assertRaises(ToolRuntimeError):
            self.runtime.create_tool(base)
        base["steps"][0] = {"id": "one", "op": "math.sum", "args": {"items": {"$step": "later"}}}
        with self.assertRaises(ToolRuntimeError):
            self.runtime.create_tool(base)

    def test_rejects_duplicate_names_and_wrong_input_types(self):
        spec = {"name": "word_count", "description": "count words", "inputs": {"text": "string"},
                "steps": [{"id": "count", "op": "text.words", "args": {"text": {"$input": "text"}}}],
                "output": {"$step": "count"}}
        self.runtime.create_tool(spec)
        with self.assertRaises(ToolRuntimeError):
            self.runtime.create_tool(spec)
        with self.assertRaises(ToolRuntimeError):
            self.runtime.run_tool("word_count", {"text": ["not", "text"]})

    def test_math_operations_and_empty_mean_error_are_audited(self):
        self.runtime.create_tool({"name": "average_values", "description": "calculate mean", "inputs": {"values": "array"},
            "steps": [{"id": "avg", "op": "math.mean", "args": {"items": {"$input": "values"}}}],
            "output": {"$step": "avg"}})
        self.assertEqual(self.runtime.run_tool("average_values", {"values": [2, 4, 6]}), 4.0)
        with self.assertRaises(ToolRuntimeError):
            self.runtime.run_tool("average_values", {"values": []})
        self.assertEqual(self.runtime.recent_runs()[0]["status"], "error")

    def test_no_tool_match_and_bounded_history(self):
        with self.assertRaises(ToolRuntimeError):
            self.runtime.autonomous_use("do something unrelated", {})
        with self.assertRaises(ToolRuntimeError):
            self.runtime.recent_runs(0)
        self.assertFalse(self.runtime.status()["arbitrary_code_execution"])


if __name__ == "__main__":
    unittest.main()

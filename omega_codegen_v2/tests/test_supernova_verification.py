"""Deterministic adversarial checks for OMEGA's patch and evidence boundaries."""
import json
import tempfile
import unittest
from pathlib import Path

from omega_codegen_v2 import EventMemory, IntegrityError, PatchPolicy, PolicyError

PATCH = """diff --git a/src/example.py b/src/example.py
index 1111111..2222222 100644
--- a/src/example.py
+++ b/src/example.py
@@ -1 +1 @@
-old
+new
"""

class SupernovaVerificationTests(unittest.TestCase):
    def test_hash_chain_rejects_reordered_records(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "events.jsonl"
            m = EventMemory(p)
            m.append("a", {"v": 1})
            m.append("b", {"v": 2})
            rows = p.read_text().splitlines()
            p.write_text("\n".join(reversed(rows)) + "\n")
            with self.assertRaises(IntegrityError):
                m.verify()

    def test_hash_chain_rejects_checkpoint_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "events.jsonl"
            m = EventMemory(p)
            m.append("a", {"v": 1})
            head = m.head
            head.write_text(json.dumps({"seq": 0, "hash": "0" * 64}) + "\n")
            with self.assertRaises(IntegrityError):
                m.verify()

    def test_policy_rejects_absolute_path(self):
        policy = PatchPolicy(["src"])
        with self.assertRaises(PolicyError):
            policy.validate(PATCH.replace("src/example.py", "/etc/passwd"))

    def test_policy_rejects_unlisted_path(self):
        policy = PatchPolicy(["src"])
        with self.assertRaises(PolicyError):
            policy.validate(PATCH.replace("src/example.py", "tests/test.py"))

    def test_policy_rejects_symlink_mode(self):
        policy = PatchPolicy(["src"])
        symlink = PATCH.replace("index 1111111..2222222 100644", "new file mode 120000\nindex 1111111..2222222 100644")
        with self.assertRaises(PolicyError):
            policy.validate(symlink)

    def test_policy_rejects_rename(self):
        policy = PatchPolicy(["src"])
        with self.assertRaises(PolicyError):
            policy.validate(PATCH + "rename from src/a.py\nrename to src/b.py\n")

    def test_policy_rejects_binary_patch(self):
        policy = PatchPolicy(["src"])
        with self.assertRaises(PolicyError):
            policy.validate(PATCH + "GIT binary patch\nliteral 1\nA")

    def test_policy_rejects_empty_and_oversized_patch(self):
        policy = PatchPolicy(["src"])
        with self.assertRaises(PolicyError):
            policy.validate("")
        with self.assertRaises(PolicyError):
            policy.validate(PATCH + (" " * 200_001))

if __name__ == "__main__":
    unittest.main()

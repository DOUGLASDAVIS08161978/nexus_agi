import tempfile
import unittest
from pathlib import Path

from omega_codegen_v2.supernova.mutation_lab import (
    Mutation, MutationCampaign, MutationError,
)


class MutationCampaignTests(unittest.TestCase):
    def test_killed_and_survived_are_counted_separately(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "policy.py").write_text("ALLOW = True\n", encoding="utf-8")
            campaign = MutationCampaign(root)
            mutants = [
                Mutation("m-kill", "policy.py", "ALLOW = True", "ALLOW = False", "invert"),
                Mutation("m-survive", "policy.py", "ALLOW = True", "ALLOW = False", "invert"),
            ]
            results = campaign.run(mutants, lambda _root, m: 1 if m.mutation_id == "m-kill" else 0)
            report = campaign.summarize(results)
            self.assertEqual(report["killed"], 1)
            self.assertEqual(report["survived"], 1)
            self.assertEqual(report["mutation_score"], 0.5)
            self.assertEqual((root / "policy.py").read_text(), "ALLOW = True\n")

    def test_runner_exception_is_infrastructure_not_kill(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.py").write_text("x = 1\n", encoding="utf-8")
            mutation = Mutation("m1", "a.py", "x = 1", "x = 2", "change")
            result = MutationCampaign(root).run([mutation], lambda *_: (_ for _ in ()).throw(RuntimeError("docker down")))[0]
            self.assertEqual(result.status, "infrastructure_error")
            self.assertIsNone(MutationCampaign.summarize([result])["mutation_score"])

    def test_rejects_path_traversal_and_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.py").write_text("x = 1")
            campaign = MutationCampaign(root)
            bad = Mutation("bad", "../outside", "x", "y", "bad path")
            with self.assertRaises(MutationError):
                campaign.run([bad], lambda *_: 1)
            outside = root.parent / "outside-omega"
            outside.write_text("x = 1")
            try:
                (root / "link.py").symlink_to(outside)
                linked = Mutation("link", "link.py", "x = 1", "x = 2", "link")
                with self.assertRaises(MutationError):
                    campaign.run([linked], lambda *_: 1)
            finally:
                outside.unlink(missing_ok=True)

    def test_requires_unique_exact_anchor(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.py").write_text("x = 1\nx = 1\n")
            m = Mutation("m1", "a.py", "x = 1", "x = 2", "ambiguous")
            with self.assertRaises(MutationError):
                MutationCampaign(root).run([m], lambda *_: 1)


if __name__ == "__main__":
    unittest.main()

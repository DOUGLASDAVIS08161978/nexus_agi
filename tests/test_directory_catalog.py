"""Tests for safe directory seed staging and reviewed local dispatch."""
import tempfile
import unittest
from pathlib import Path

from nexus_agi.directory_catalog import DirectoryCatalog, DirectoryError
from nexus_agi.governed_capability_router import GovernedCapabilityRouter


class DirectoryCatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.catalog = DirectoryCatalog(str(root / "directory.sqlite3"))
        self.router = GovernedCapabilityRouter(str(root / "router.sqlite3"))
        self.router.register("local_search", "search local approved documents", {"query": "string"},
                             "read_only", lambda args: {"matches": [args["query"]]})

    def tearDown(self):
        self.tmp.cleanup()

    def sample(self):
        return [{"id": "agi://service/example/search:v1", "name": "Example Search",
                 "endpoint": "https://api.example.org/v1/search", "capabilities": ["search", "retrieval"],
                 "status": "stable", "docs": "https://docs.example.org", "provider": {"name": "Example"},
                 "auth": {"header": "secret metadata should not be stored"}}]

    def test_import_stage_search_then_review_and_local_dispatch(self):
        report = self.catalog.import_document(self.sample())
        self.assertEqual(report, {"entries_seen": 1, "entries_staged": 1})
        entry = self.catalog.search("search retrieval")
        self.assertEqual(entry[0]["state"], "pending_review")
        with self.assertRaises(DirectoryError):
            self.catalog.dispatch_approved(self.router, entry[0]["id"], {"query": "test"})
        self.catalog.approve(entry[0]["id"], "operator", "local_search")
        result = self.catalog.dispatch_approved(self.router, entry[0]["id"], {"query": "test"})
        self.assertEqual(result["result"], {"matches": ["test"]})
        self.assertNotIn("auth", entry[0])

    def test_changed_metadata_reverts_approval(self):
        self.catalog.import_document(self.sample())
        entry_id = self.catalog.list_entries()[0]["id"]
        self.catalog.approve(entry_id, "operator", "local_search")
        changed = self.sample()
        changed[0]["notes"] = "updated description"
        self.catalog.import_document(changed)
        self.assertEqual(self.catalog.list_entries()[0]["state"], "pending_review")

    def test_rejects_http_local_and_private_endpoints(self):
        for url in ("http://api.example.org", "https://localhost/a", "https://127.0.0.1/a", "https://10.1.2.3/a"):
            entry = self.sample()
            entry[0]["endpoint"] = url
            with self.assertRaises(DirectoryError):
                self.catalog.import_document(entry)

    def test_rejects_bad_document_and_bad_limits(self):
        with self.assertRaises(DirectoryError):
            self.catalog.import_document("not json")
        with self.assertRaises(DirectoryError):
            self.catalog.list_entries(limit=0)


if __name__ == "__main__":
    unittest.main()

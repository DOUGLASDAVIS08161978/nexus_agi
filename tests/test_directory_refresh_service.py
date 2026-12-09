"""Offline tests for fixed-source directory refresh orchestration."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nexus_agi.directory_catalog import DirectoryCatalog
from nexus_agi.directory_refresh_service import DirectoryRefreshService


class FakeResponse:
    def __init__(self, body, url="https://nexus-agi.com/.well-known/seeds-public.json"):
        self.body = body
        self.url = url
    def __enter__(self): return self
    def __exit__(self, *_args): return False
    def geturl(self): return self.url
    def read(self, limit=-1): return self.body[:limit]


class DirectoryRefreshServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.catalog = DirectoryCatalog(str(Path(self.tmp.name) / "directory.sqlite3"))
        self.payload = b'[{"id":"agi://service/example/search:v1","name":"Example Search","endpoint":"https://api.example.org/search","capabilities":["search"],"status":"stable"}]'

    def tearDown(self):
        self.tmp.cleanup()

    @patch("nexus_agi.directory_catalog.urllib.request.urlopen")
    def test_service_fetches_fixed_seed_and_stages_only_pending_records(self, open_url):
        open_url.return_value = FakeResponse(self.payload)
        service = DirectoryRefreshService(self.catalog, interval_seconds=60, max_cycles=1)
        status = service.run()
        self.assertEqual(open_url.call_count, 1)
        self.assertEqual(status["cycles"], 1)
        self.assertEqual(status["successes"], 1)
        self.assertEqual(status["last_refresh"]["entries_staged"], 1)
        self.assertEqual(self.catalog.list_entries()[0]["state"], "pending_review")
        self.assertFalse(status["remote_endpoint_execution"])

    @patch("nexus_agi.directory_catalog.urllib.request.urlopen")
    def test_stop_event_stops_before_fetch(self, open_url):
        import threading
        stop = threading.Event()
        stop.set()
        service = DirectoryRefreshService(self.catalog, stop_event=stop)
        status = service.run()
        open_url.assert_not_called()
        self.assertEqual(status["cycles"], 0)

    @patch("nexus_agi.directory_catalog.urllib.request.urlopen")
    def test_official_fetch_failure_is_counted_by_service(self, open_url):
        open_url.side_effect = OSError("offline")
        service = DirectoryRefreshService(self.catalog, interval_seconds=1, max_cycles=1)
        status = service.run()
        self.assertEqual(status["failures"], 1)
        self.assertIsNotNone(status["last_error"])
        self.assertEqual(self.catalog.list_entries(), [])


if __name__ == "__main__":
    unittest.main()

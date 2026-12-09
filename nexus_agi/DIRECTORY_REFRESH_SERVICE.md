# Automated directory refresh

`DirectoryRefreshService` periodically refreshes the fixed public seed URL and
stages validated records in the local SQLite catalog. Refresh is opt-in: the
application must construct and run the service, and can call `stop()` at any
time. It has no hidden background thread or self-start behavior.

```python
from nexus_agi import DirectoryCatalog, DirectoryRefreshService

catalog = DirectoryCatalog("~/.nexus_agi/directory.sqlite3")
service = DirectoryRefreshService(catalog, interval_seconds=3600, max_cycles=None)
try:
    service.run()  # initial refresh is immediate; later refreshes are hourly
finally:
    service.stop()
```

Automation applies only to discovery and local metadata staging. New or changed
entries remain `pending_review`; approval must map them to an already registered
local capability. Nexus does not execute directory-provided URLs, load plugins,
or send credentials. Seed metadata is informational and may be incorrect or
stale. For persistence across host restarts, an administrator can opt into a
standard process supervisor with a documented restart policy; this package does
not install or configure one automatically.

Test with no network access:

```bash
python -m unittest tests.test_directory_catalog tests.test_directory_refresh_service
```

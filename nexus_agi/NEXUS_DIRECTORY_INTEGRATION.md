# Nexus AGI Directory integration (reviewed metadata only)

This integration uses the attached public `.well-known/seeds-public.json`
format to discover service metadata. It validates HTTPS URLs and basic entry
shapes, caps document size, stores only selected descriptive fields (not auth
headers, credentials, or arbitrary metadata), and marks new or changed entries
`pending_review`.

**Discovery is not trust.** Seed records may be inaccurate or stale. The module
does not execute remote endpoint URLs, send credentials, or dynamically install
code. After a human reviews a record, it must be mapped to a capability already
registered in `GovernedCapabilityRouter`; calls still use that local executor
and its risk-based approval checks. This avoids turning a public metadata feed
into an arbitrary network-call mechanism or SSRF primitive.

```python
import tempfile
from nexus_agi.directory_catalog import DirectoryCatalog
from nexus_agi.governed_capability_router import GovernedCapabilityRouter

catalog = DirectoryCatalog("~/.nexus_agi/directory.sqlite3")
router = GovernedCapabilityRouter()
report = catalog.fetch_official_seeds()  # only fixed official HTTPS seed URL
matches = catalog.search("text generation with tool calling")

# Review the provider, endpoint, terms, scopes, quotas and data handling before:
# catalog.approve(matches[0]["id"], reviewer="operator", local_capability="approved_local_tool")
# catalog.dispatch_approved(router, matches[0]["id"], {"prompt": "..."})
```

`fetch_official_seeds()` fetches only `https://nexus-agi.com/.well-known/seeds-public.json`
with a bounded timeout and response size. Arbitrary new directory documents can
be imported from local JSON for review. Approval records are revoked automatically
when imported metadata changes. The seed project says some entries may be
incorrect; re-check current provider docs, authentication, rate limits, privacy,
terms, and endpoint availability manually.

This work is original integration code, not copied seed-directory source. The
upstream directory README states MIT licensing; its repository also says entries
are not audited and users must validate them. Consult the live upstream license
and policies before redistributing any of its data.

Offline tests:

```bash
python -m unittest tests.test_directory_catalog
```

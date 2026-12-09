# Governed capability routing

This small original module combines general design patterns observed in reviewed
public agent documentation: declared contracts, typed routing proposals, explicit
risk grants, and persistent audit decisions. No upstream source snippets have
been copied. Project-level search cannot exhaustively inspect every GitHub repo
or file, and repository labels do not establish technical quality.

`GovernedCapabilityRouter` routes a request to a registered local capability,
checks its exact input contract, and returns a typed proposal before doing
anything. Registered functions must be trusted application code: this router is
not a process sandbox. Risk tiers `consequential` and `external_effect` require
`approved=True`; production callers must derive that flag only from an
authenticated human or authorization policy, never directly from model output.
Denied, failed, unmatched, and executed requests are recorded in SQLite.

```python
from nexus_agi.governed_capability_router import GovernedCapabilityRouter

router = GovernedCapabilityRouter()
router.register(
    "word_count", "count words in text", {"text": "string"}, "read_only",
    lambda args: {"words": len(args["text"].split())},
)
proposal = router.route("count words in this text", {"text": "hello there"})
result = router.dispatch("count words in this text", {"text": "hello there"})
```

This feature is inspired at the architectural level by the MIT-licensed
[NPC-Worldwide/npcpy](https://github.com/NPC-Worldwide/npcpy) examples of typed
decisions and agent tools, and the MIT-licensed
[miuuyy/Octopus-SI-OS](https://github.com/miuuyy/Octopus-SI-OS) documentation of
declared tool contracts, grants, and durable audit records. It is independently
implemented; consult each upstream repository for its full license and terms.

Run offline tests with:

```bash
python -m unittest tests.test_governed_capability_router
```

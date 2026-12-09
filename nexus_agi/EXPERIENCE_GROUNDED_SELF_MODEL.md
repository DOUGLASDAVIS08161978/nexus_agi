# Experience-grounded operational self-model

Nexus can maintain a persistent record of events and a transparent ledger of
revisable opinions, beliefs, preferences, and self-model propositions. This is
an operational memory-and-belief-revision component: **it does not create or
prove consciousness, sentience, subjective experience, or independent agency**.

```python
from nexus_agi.experience_grounded_self_model import ExperienceGroundedSelfModel

model = ExperienceGroundedSelfModel()  # ~/.nexus_agi/self_model.sqlite3
experience_id = model.record_experience(
    "A parser rejected malformed input before execution.",
    source="local_test_run",
    details={"test": "bad_input", "outcome": "rejected"},
)
belief = model.form_belief(
    "Early validation improves parser safety.",
    [experience_id],
    category="opinion",
    rationale="A recorded test supports validating before execution.",
    confidence=0.6,
)
model.add_evidence(
    belief["id"], experience_id, "supports", reliability=0.85,
    note="The invalid input was rejected before reaching the parser core.",
)
print(model.get_belief(belief["id"]))
print(model.reflection())
```

Experiences carry a source label and structured details. Claims require explicit
citations to existing experience IDs. Evidence is explicitly labeled as
supporting, refuting, or contextual and updates confidence through a documented
log-odds rule. The stored score is a bookkeeping estimate, not objective truth;
independence and reliability are supplied by the caller and must be considered.
Claims can be retired without deleting their history. There is no autonomous
claim generation in this module: a reviewed caller supplies candidate claims
and rationale, while this component preserves provenance and revises confidence.

The `reflection()` response explicitly describes the model as an operational
self-model and does not report subjective feelings or claim sentience. Do not
use these scores as a substitute for human judgment in high-impact decisions.

Offline tests:

```bash
python -m unittest tests.test_experience_grounded_self_model
```

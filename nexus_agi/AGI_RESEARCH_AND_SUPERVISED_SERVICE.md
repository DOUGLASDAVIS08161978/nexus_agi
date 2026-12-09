# AGI research review and supervised service operation

A keyword search for `AGI` is broad and cannot enumerate or review every GitHub
repository/file; search results are incomplete and change over time. A recent
search returned 20 of 11,417 repository results. Rather than copying arbitrary
snippets, Nexus adds a small original supervised service loop using general
patterns also found in agent frameworks: explicit task callbacks, bounded
intervals, health/status reporting, capped retry backoff, and operator shutdown.

This review inspected public project metadata and documentation for
[SuperAGI](https://github.com/TransformerOptimus/SuperAGI),
[AGiXT](https://github.com/Josh-XT/AGiXT), and
[Future AGI](https://github.com/future-agi/future-agi). Their reported licenses
are respectively MIT, MIT, and Apache-2.0. No upstream source files or code
snippets are copied into this feature. The integration here is independently
written. See each project for its current license and complete implementation.

## Run explicitly while the host is available

```python
from nexus_agi import ServiceConfig, SupervisedServiceLoop

# Supply an approved, finite unit of work; do not generate arbitrary tasks here.
loop = SupervisedServiceLoop(
    cycle=my_reviewed_cycle,
    config=ServiceConfig(
        interval_seconds=60,
        max_cycles=None,       # continue only until stop() or process shutdown
        max_backoff_seconds=300,
    ),
)
try:
    final_status = loop.run()  # blocks the current thread
finally:
    loop.stop()
```

The loop does not auto-launch, hide itself, evade shutdown, restart its process,
or claim guaranteed 24/7 availability. Use a standard administrator-managed
process supervisor (for example systemd or a container orchestrator) if restart
on host failure is desired; configure a clear stop/restart policy and least
privilege. The loop itself honors `stop()`/`threading.Event`, serializes cycles,
provides optional `max_cycles`, and caps backoff after failures. It does not
perform work unless the caller explicitly supplies a cycle callback and starts
it.

Offline test command:

```bash
python -m unittest tests.test_supervised_service
```

"""Adapter joining bounded OMEGA experiments to existing Nexus services.

Pass already-constructed Nexus components. This module never creates an
unbounded agent, executes generated code, or bypasses ARIA approval gates.
"""
from __future__ import annotations
from pathlib import Path
from .research_vm import GlobalWorkspace, run_experiment


class NexusOmegaBridge:
    def __init__(self, controller, aria_system, journal_path: str | Path = ":memory:"):
        self.controller = controller
        self.aria_system = aria_system
        self.journal_path = journal_path
        self.workspace = GlobalWorkspace()

    def run_research_cycle(self) -> dict:
        report = run_experiment(self.journal_path)
        self.workspace.select([
            {"name": "prediction_error", "salience": 0.9},
            {"name": "memory_retrieval", "salience": 0.6},
            {"name": "risk_review", "salience": 0.8},
        ])

        # The repository's ARIAAdaptiveSystem exposes its SQLiteARIAStore as
        # _store; record_event is append-only and does not approve proposals.
        store = getattr(self.aria_system, "_store", None)
        record_event = getattr(store, "record_event", None)
        if callable(record_event):
            record_event("omega_research_cycle", {
                "experiment": report["experiment"],
                "selected_correction": report["selected_correction"],
                "shift_alarm": report["shift_alarm"],
                "journal_sha256": report["journal"]["sha256"],
            })
            report["nexus_aria_journal"] = "event_recorded"
        else:
            report["nexus_aria_journal"] = "not_available_on_supplied_instance"

        # MetacognitiveOptimizer exposes an inspectable architecture snapshot.
        inspect_architecture = getattr(
            self.controller, "inspect_cognitive_architecture", None
        )
        if callable(inspect_architecture):
            architecture = inspect_architecture()
            report["nexus_metacognition"] = {
                "available": True,
                "workspace_cycle": architecture.get("global_workspace", {}).get("cycle"),
                "strange_loop_depth": architecture.get("strange_loop", {}).get("recursion_depth"),
                "iit_proxy_label": architecture.get("iit_inspired_proxy", {}).get("measure"),
            }
        else:
            report["nexus_metacognition"] = {"available": False}

        report["workspace_broadcasts_total"] = self.workspace.broadcasts
        return report

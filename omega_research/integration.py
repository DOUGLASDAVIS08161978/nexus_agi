"""Small adapter joining OMEGA experiments to existing Nexus AGI services.

Pass already-constructed Nexus components; this module does not create an
unbounded agent, execute generated code, or bypass ARIA approval gates.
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
            {"name":"prediction_error","salience":0.9},
            {"name":"memory_retrieval","salience":0.6},
            {"name":"risk_review","salience":0.8},
        ])
        # Use the existing ARIA event journal when exposed by the repository's
        # ARIAAdaptiveSystem. No state-changing proposal is auto-approved.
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
        report["nexus_controller"] = type(self.controller).__name__
        report["workspace_broadcasts_total"] = self.workspace.broadcasts
        return report

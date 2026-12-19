"""OMEGA research modules integrated with Nexus AGI."""
from .integration import NexusOmegaBridge
from .research_vm import run_experiment

__all__ = ["NexusOmegaBridge", "run_experiment"]

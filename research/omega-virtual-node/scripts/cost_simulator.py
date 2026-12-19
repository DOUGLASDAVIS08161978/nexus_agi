#!/usr/bin/env python3
"""Transparent monthly cost estimator; it does not contact or provision a cloud."""
from __future__ import annotations
import argparse
from dataclasses import dataclass

HOURS_PER_MONTH = 730

@dataclass(frozen=True)
class Estimate:
    cpu_compute: float
    persistent_storage: float
    gpu_compute: float
    total: float
    budget: float

    @property
    def within_budget(self) -> bool:
        return self.total <= self.budget


def estimate_monthly_cost(
    *, cpu_hourly_usd: float, storage_monthly_usd: float,
    gpu_hourly_usd: float = 0.0, gpu_hours: float = 0.0,
    budget_usd: float = 100.0,
) -> Estimate:
    values = (cpu_hourly_usd, storage_monthly_usd, gpu_hourly_usd, gpu_hours, budget_usd)
    if any(v < 0 for v in values):
        raise ValueError("Cost and usage inputs must be non-negative")
    cpu = cpu_hourly_usd * HOURS_PER_MONTH
    gpu = gpu_hourly_usd * gpu_hours
    total = cpu + storage_monthly_usd + gpu
    return Estimate(cpu, storage_monthly_usd, gpu, total, budget_usd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-hourly-usd", type=float, required=True,
                        help="Current quoted hourly CPU VM price; supply from provider console")
    parser.add_argument("--storage-monthly-usd", type=float, default=0.0,
                        help="Current quoted persistent storage monthly price")
    parser.add_argument("--gpu-hourly-usd", type=float, default=0.0,
                        help="Current quoted GPU worker hourly price")
    parser.add_argument("--gpu-hours", type=float, default=0.0,
                        help="Expected GPU worker hours in this month")
    parser.add_argument("--budget-usd", type=float, default=100.0)
    args = parser.parse_args()
    e = estimate_monthly_cost(
        cpu_hourly_usd=args.cpu_hourly_usd,
        storage_monthly_usd=args.storage_monthly_usd,
        gpu_hourly_usd=args.gpu_hourly_usd,
        gpu_hours=args.gpu_hours,
        budget_usd=args.budget_usd,
    )
    print("OMEGA monthly cost simulation (not a provider quote)")
    print(f"CPU VM:             ${e.cpu_compute:8.2f}  ({HOURS_PER_MONTH} h x ${args.cpu_hourly_usd:.4f}/h)")
    print(f"Persistent storage: ${e.persistent_storage:8.2f}")
    print(f"GPU worker:         ${e.gpu_compute:8.2f}  ({args.gpu_hours:g} h x ${args.gpu_hourly_usd:.4f}/h)")
    print("-" * 48)
    print(f"Estimated total:    ${e.total:8.2f}")
    print(f"Monthly budget:     ${e.budget:8.2f}")
    print("Budget check:       " + ("PASS" if e.within_budget else "FAIL"))
    print("Note: excludes taxes, egress, snapshots, backups, IP fees and provider-specific billing rules.")
    return 0 if e.within_budget else 2

if __name__ == "__main__":
    raise SystemExit(main())

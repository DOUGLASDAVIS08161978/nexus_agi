"""Bounded mutation campaigns for independent evaluator validation.

This module never executes generated code itself. A caller supplies an isolated
runner (for example, a disposable container runner) and receives a disposable
workspace containing exactly one controlled mutation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Callable, Iterable
import hashlib
import json
import shutil
import time


class MutationError(ValueError):
    pass


@dataclass(frozen=True)
class Mutation:
    mutation_id: str
    path: str
    before: str
    after: str
    rationale: str


@dataclass
class MutationResult:
    mutation_id: str
    path: str
    status: str
    duration_seconds: float
    detail: str = ""


def _safe_relative_path(raw: str) -> PurePosixPath:
    p = PurePosixPath(raw)
    if p.is_absolute() or not p.parts or any(x in ("", ".", "..") for x in p.parts):
        raise MutationError(f"unsafe mutation path: {raw!r}")
    if "\\" in raw or "\x00" in raw:
        raise MutationError("path contains a forbidden character")
    return p


def _copy_tree_without_links(source: Path, target: Path, *, max_files: int, max_bytes: int) -> None:
    count = 0
    total = 0
    for item in source.rglob("*"):
        rel = item.relative_to(source)
        if any(part in {".git", ".venv", "__pycache__", "node_modules"} for part in rel.parts):
            continue
        if item.is_symlink():
            raise MutationError(f"symlink encountered in source tree: {rel}")
        if item.is_file():
            count += 1
            total += item.stat().st_size
            if count > max_files or total > max_bytes:
                raise MutationError("source tree exceeds configured copy limits")
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, dest)


class MutationCampaign:
    """Run one mutation at a time through a caller-provided isolated evaluator."""

    def __init__(self, workspace: str | Path, *, max_files: int = 5000,
                 max_bytes: int = 100_000_000):
        self.workspace = Path(workspace).resolve(strict=True)
        if not self.workspace.is_dir():
            raise MutationError("workspace must be a directory")
        self.max_files = max_files
        self.max_bytes = max_bytes

    def run(self, mutations: Iterable[Mutation],
            isolated_runner: Callable[[Path, Mutation], int]) -> list[MutationResult]:
        results: list[MutationResult] = []
        seen: set[str] = set()
        for mutation in mutations:
            if not mutation.mutation_id or mutation.mutation_id in seen:
                raise MutationError("mutation IDs must be non-empty and unique")
            seen.add(mutation.mutation_id)
            rel = _safe_relative_path(mutation.path)
            source_file = self.workspace.joinpath(*rel.parts)
            if source_file.is_symlink() or not source_file.is_file():
                raise MutationError(f"mutation target must be a regular file: {mutation.path}")
            original = source_file.read_text(encoding="utf-8")
            if not mutation.before or original.count(mutation.before) != 1:
                raise MutationError("mutation anchor must occur exactly once")
            started = time.monotonic()
            with TemporaryDirectory(prefix="omega-mutant-") as temp:
                root = Path(temp)
                _copy_tree_without_links(self.workspace, root,
                                         max_files=self.max_files, max_bytes=self.max_bytes)
                target = root.joinpath(*rel.parts)
                content = target.read_text(encoding="utf-8")
                target.write_text(content.replace(mutation.before, mutation.after, 1),
                                  encoding="utf-8")
                try:
                    exit_code = isolated_runner(root, mutation)
                    status = "killed" if exit_code != 0 else "survived"
                    detail = f"isolated runner exit code: {exit_code}"
                except Exception as exc:  # infrastructure is not a model/test failure
                    status = "infrastructure_error"
                    detail = f"{type(exc).__name__}: {exc}"
            results.append(MutationResult(
                mutation_id=mutation.mutation_id, path=mutation.path, status=status,
                duration_seconds=round(time.monotonic() - started, 6), detail=detail
            ))
        return results

    @staticmethod
    def summarize(results: Iterable[MutationResult]) -> dict:
        rows = list(results)
        valid = [r for r in rows if r.status in {"killed", "survived"}]
        killed = sum(r.status == "killed" for r in valid)
        return {
            "schema_version": 1,
            "mutants_total": len(rows),
            "valid_mutants": len(valid),
            "killed": killed,
            "survived": sum(r.status == "survived" for r in valid),
            "infrastructure_errors": sum(r.status == "infrastructure_error" for r in rows),
            "mutation_score": (killed / len(valid)) if valid else None,
            "results": [asdict(r) for r in rows],
        }

    @staticmethod
    def write_report(report: dict, destination: str | Path) -> Path:
        out = Path(destination)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(report, sort_keys=True, indent=2) + "\n"
        out.write_text(payload, encoding="utf-8")
        return out

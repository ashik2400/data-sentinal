"""Phase 7: trusted local run storage and SQLite checkpoint lifecycle."""
from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver

from src.config import AppConfig
from src.data_io import (
    FrozenInputs, InputManifest, RunPaths, canonical_json_hash, load_contract,
    load_csv, load_references, validate_identifier, verify_frozen_inputs,
)
from src.tools import RunContext


class PersistenceError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def controlled_path(root: Path, relative: str) -> Path:
    """Reject traversal and symlinks within the application-owned run."""
    root = Path(root).absolute()
    parts = Path(relative)
    if root.is_symlink() or parts.is_absolute() or ".." in parts.parts:
        raise PersistenceError("Unsafe artifact path")
    path = root
    for part in parts.parts:
        path = path / part
        if path.is_symlink():
            raise PersistenceError("Symlink in artifact path")
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_bytes(path: Path, data: bytes, *, immutable: bool = False) -> None:
    """Atomic replacement. For immutable writes, replay must match exactly.

    The caller holds the per-run lock; no concurrent writers are supported.
    """
    if path.is_symlink():
        raise PersistenceError("Symlink artifact")
    if immutable and path.exists():
        if path.read_bytes() != data:
            raise PersistenceError("Existing immutable artifact differs")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".stage-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path: Path, value: Any, *, immutable: bool = False) -> None:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     indent=2, allow_nan=False).encode("utf-8")
    atomic_bytes(path, raw, immutable=immutable)


@contextmanager
def run_lock(root: Path):
    """Cross-process exclusive lock (including Windows).
    
    A hard process kill can leave a lock. Remove it manually only after
    confirming no runner owns the incident.
    """
    path = controlled_path(root, ".runner.lock")
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise PersistenceError("Run already locked; check for a live runner") from exc
    try:
        with os.fdopen(fd, "w") as out:
            out.write(f"{os.getpid()} {utc_now()}\n")
        yield
    finally:
        path.unlink()


@contextmanager
def open_checkpointer(root: Path):
    with SqliteSaver.from_conn_string(str(controlled_path(root, "checkpoint.sqlite"))) as saver:
        yield saver


def load_frozen(root: Path) -> FrozenInputs:
    root = Path(root).absolute()
    validate_identifier(root.name)
    path = lambda name: controlled_path(root, name)
    paths = RunPaths(root.name, root, path("inputs"), path("inputs/references"),
                     path("artifacts"), path("outputs"), path("manifest.json"),
                     path("inputs/dataset.csv"), path("inputs/contract.json"))
    manifest = InputManifest(**read_json(paths.manifest))
    if manifest.run_id != root.name:
        raise PersistenceError("Run manifest identity mismatch")
    contract = load_contract(paths.contract)
    refs = {}
    for rule in contract.references:
        validate_identifier(rule.id)
        refs[rule.id] = path(f"inputs/references/{rule.id}.csv")
    frozen = FrozenInputs(paths, manifest, load_csv(paths.dataset), contract,
                          load_references(contract, refs))
    verify_frozen_inputs(frozen)
    return frozen


def settings_identity(config: AppConfig) -> str:
    return canonical_json_hash({
        "runtime": config.runtime.model_dump(mode="json"),
        "data": config.data.model_dump(mode="json"),
        "repair": config.repair.model_dump(mode="json"),
    })


def evidence_index(context: RunContext) -> dict[str, dict[str, str]]:
    """Store digests and IDs only in checkpoints, never full evidence rows."""
    registry = context.evidence
    with registry._lock:
        return {key: {"sha256": canonical_json_hash(record)}
                for key, record in registry._records.items()}


def restore_evidence(context: RunContext, index: dict[str, dict[str, str]]) -> None:
    """Rehydrate the trusted Phase 3 registry from checkpoint-bound artifacts.

    The Registry's current API exposes get/register but not import/export.
    This adapter deliberately uses its private record map at this boundary.
    """
    if context.artifact_dir is None:
        raise PersistenceError("Durable evidence requires an artifact directory")
    registry = context.evidence
    for eid, entry in index.items():
        if not isinstance(eid, str) or len(eid) != 67 or not eid.startswith("ev_"):
            raise PersistenceError("Malformed evidence ID")
        if any(c not in "0123456789abcdef" for c in eid[3:]):
            raise PersistenceError("Malformed evidence digest")
        path = controlled_path(context.artifact_dir, f"evidence/{eid}.json")
        record = read_json(path)
        if canonical_json_hash(record) != entry["sha256"]:
            raise PersistenceError("Evidence artifact differs from checkpoint")
        with registry._lock:
            existing = registry._records.get(eid)
            if existing is not None and existing != record:
                raise PersistenceError("Conflicting restored evidence")
            registry._records[eid] = record
            # get() verifies content ID, run/input identity and artifact equality.
            registry.get(eid)


class Trace:
    """Local redacted node and tool-attempt events; no prompts or raw cells."""
    def __init__(self, root: Path, run_id: str):
        self.path = controlled_path(root, "trace.jsonl")
        self.run_id = run_id
        self._lock = RLock()

    def emit(self, node: str, event_type: str, **fields: Any) -> None:
        record = dict(run_id=self.run_id, thread_id=self.run_id,
                      event_id=uuid4().hex, timestamp=utc_now(),
                      node=node, event_type=event_type, **fields)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as out:
                out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

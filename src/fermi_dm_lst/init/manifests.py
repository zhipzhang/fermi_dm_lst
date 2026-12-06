"""JSON manifest schemas, portable path helpers, and atomic writes for Stage 1."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
VALID_STATUSES = frozenset({"pending", "completed", "failed"})


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_manifest_path(path: Path | str, output_dir: Path) -> str:
    """Convert a path to POSIX string, relative to ``output_dir`` when inside it."""
    raw_str = str(path)
    at_prefix = raw_str.startswith("@")
    clean_path = Path(raw_str[1:] if at_prefix else raw_str).expanduser().resolve()
    resolved_output = output_dir.expanduser().resolve()
    try:
        formatted = clean_path.relative_to(resolved_output).as_posix()
    except ValueError:
        formatted = clean_path.as_posix()
    return f"@{formatted}" if at_prefix else formatted


def from_manifest_path(raw: str, output_dir: Path) -> Path:
    """Resolve a manifest path string back to an absolute Path (stripping optional ``@``)."""
    clean_raw = raw[1:] if raw.startswith("@") else raw
    candidate = Path(clean_raw)
    if candidate.is_absolute():
        return candidate
    return (output_dir.expanduser().resolve() / candidate).resolve()


def file_fingerprint(path: Path) -> dict[str, int]:
    """Return content-change provenance metadata ``{"size", "mtime_ns"}`` for ``path``."""
    st = path.stat()
    return {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


class LockContentionError(RuntimeError):
    """Raised when another ``fermi-dm-lst init`` process holds an exclusive lock."""


@contextmanager
def exclusive_lock(lock_path: Path) -> Iterator[None]:
    """Acquire a non-blocking POSIX ``flock`` lock on ``lock_path``."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LockContentionError(
                f"Another 'fermi-dm-lst init' process is already running for {lock_path.parent}."
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _validate_schema_version(raw_version: Any, manifest_label: str) -> int:
    if (
        isinstance(raw_version, bool)
        or not isinstance(raw_version, int)
        or raw_version != SCHEMA_VERSION
    ):
        raise ValueError(
            f"Unsupported {manifest_label} schema_version: {raw_version!r} "
            f"(expected integer {SCHEMA_VERSION})."
        )
    return raw_version


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via a sibling temporary file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically serialize a mapping as pretty-printed JSON."""
    serialized = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    atomic_write_text(path, serialized)


@dataclass
class CommandRecord:
    """Execution record for a single Fermitools invocation."""

    tool: str
    params: dict[str, Any]
    command: str
    status: str
    returncode: int | None
    started_at: str | None
    finished_at: str | None
    elapsed_sec: float | None
    log_path: str | None

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid command status {self.status!r}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CommandRecord:
        return cls(
            tool=str(data["tool"]),
            params=dict(data.get("params", {})),
            command=str(data["command"]),
            status=str(data["status"]),
            returncode=data.get("returncode"),
            started_at=data.get("started_at"),
            finished_at=data.get("finished_at"),
            elapsed_sec=data.get("elapsed_sec"),
            log_path=data.get("log_path"),
        )


@dataclass
class ExtractManifest:
    """Per-target extraction deliverable and provenance manifest."""

    target: dict[str, Any]
    time_range: dict[str, Any]
    params: dict[str, Any]
    inputs: dict[str, Any]
    outputs: dict[str, Any]
    status: str
    error: str | None = None
    commands: list[CommandRecord] = field(default_factory=list)
    updated_at: str = field(default_factory=utc_now_iso)
    schema_version: int = SCHEMA_VERSION
    stage: str = "init.extract"

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid extract manifest status {self.status!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "stage": self.stage,
            "updated_at": self.updated_at,
            "target": dict(self.target),
            "time_range": dict(self.time_range),
            "params": dict(self.params),
            "inputs": dict(self.inputs),
            "outputs": dict(self.outputs),
            "status": self.status,
            "error": self.error,
            "commands": [cmd.to_dict() for cmd in self.commands],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExtractManifest:
        version = _validate_schema_version(data.get("schema_version"), "extract manifest")
        stage = data.get("stage")
        if stage != "init.extract":
            raise ValueError(
                f"Unexpected extract manifest stage: {stage!r} (expected 'init.extract')."
            )
        raw_error = data.get("error")
        return cls(
            schema_version=version,
            stage=stage,
            updated_at=str(data["updated_at"]),
            target=dict(data["target"]),
            time_range=dict(data["time_range"]),
            params=dict(data["params"]),
            inputs=dict(data["inputs"]),
            outputs=dict(data["outputs"]),
            status=str(data["status"]),
            error=str(raw_error) if raw_error is not None else None,
            commands=[CommandRecord.from_dict(c) for c in data.get("commands", [])],
        )


@dataclass
class ChunkRecord:
    """Single time-chunk livetime cube entry in ``ltcube_manifest.json``."""

    chunk_id: str
    index: int
    path: str
    tstart_met: float
    tend_met: float
    tstart_utc: str
    tend_utc: str
    is_full_window: bool
    status: str
    params: dict[str, Any]
    error: str | None = None
    commands: list[CommandRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid chunk status {self.status!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "index": self.index,
            "path": self.path,
            "tstart_met": self.tstart_met,
            "tend_met": self.tend_met,
            "tstart_utc": self.tstart_utc,
            "tend_utc": self.tend_utc,
            "is_full_window": self.is_full_window,
            "status": self.status,
            "error": self.error,
            "params": dict(self.params),
            "commands": [cmd.to_dict() for cmd in self.commands],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChunkRecord:
        raw_error = data.get("error")
        return cls(
            chunk_id=str(data["chunk_id"]),
            index=int(data["index"]),
            path=str(data["path"]),
            tstart_met=float(data["tstart_met"]),
            tend_met=float(data["tend_met"]),
            tstart_utc=str(data["tstart_utc"]),
            tend_utc=str(data["tend_utc"]),
            is_full_window=bool(data["is_full_window"]),
            status=str(data["status"]),
            error=str(raw_error) if raw_error is not None else None,
            params=dict(data.get("params", {})),
            commands=[CommandRecord.from_dict(c) for c in data.get("commands", [])],
        )


@dataclass
class FullLtcubeRecord:
    """Merged full-mission livetime cube status and ``gtltsum`` command record."""

    path: str
    status: str
    n_chunks: int
    command: CommandRecord | None = None
    chunk_list_path: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid full_ltcube status {self.status!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "status": self.status,
            "n_chunks": self.n_chunks,
            "command": self.command.to_dict() if self.command is not None else None,
            "chunk_list_path": self.chunk_list_path,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FullLtcubeRecord:
        raw_cmd = data.get("command")
        raw_chunk_list = data.get("chunk_list_path")
        raw_error = data.get("error")
        return cls(
            path=str(data["path"]),
            status=str(data["status"]),
            n_chunks=int(data["n_chunks"]),
            command=CommandRecord.from_dict(raw_cmd) if raw_cmd is not None else None,
            chunk_list_path=str(raw_chunk_list) if raw_chunk_list is not None else None,
            error=str(raw_error) if raw_error is not None else None,
        )


@dataclass
class LtcubeManifest:
    """Unified JSON manifest tracking all chunk ltcubes and ``ltcube_full.fits``."""

    inputs: dict[str, Any]
    params: dict[str, Any]
    time_range: dict[str, Any]
    full_ltcube: FullLtcubeRecord
    chunks: list[ChunkRecord]
    updated_at: str = field(default_factory=utc_now_iso)
    schema_version: int = SCHEMA_VERSION
    stage: str = "init.ltcube"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "stage": self.stage,
            "updated_at": self.updated_at,
            "inputs": dict(self.inputs),
            "params": dict(self.params),
            "time_range": dict(self.time_range),
            "full_ltcube": self.full_ltcube.to_dict(),
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LtcubeManifest:
        version = _validate_schema_version(data.get("schema_version"), "ltcube manifest")
        stage = data.get("stage")
        if stage != "init.ltcube":
            raise ValueError(
                f"Unexpected ltcube manifest stage: {stage!r} (expected 'init.ltcube')."
            )
        return cls(
            schema_version=version,
            stage=stage,
            updated_at=str(data["updated_at"]),
            inputs=dict(data["inputs"]),
            params=dict(data["params"]),
            time_range=dict(data["time_range"]),
            full_ltcube=FullLtcubeRecord.from_dict(data["full_ltcube"]),
            chunks=[ChunkRecord.from_dict(chunk) for chunk in data.get("chunks", [])],
        )


def read_extract_manifest(path: Path) -> ExtractManifest:
    """Load an ``extract_manifest.json`` file."""
    return ExtractManifest.from_dict(json.loads(path.read_text(encoding="utf-8")))


def write_extract_manifest(path: Path, manifest: ExtractManifest) -> None:
    """Atomically write an ``extract_manifest.json`` file."""
    manifest.updated_at = utc_now_iso()
    atomic_write_json(path, manifest.to_dict())


def read_ltcube_manifest(path: Path) -> LtcubeManifest:
    """Load an ``ltcube_manifest.json`` file."""
    return LtcubeManifest.from_dict(json.loads(path.read_text(encoding="utf-8")))


def write_ltcube_manifest(path: Path, manifest: LtcubeManifest) -> None:
    """Atomically write an ``ltcube_manifest.json`` file."""
    manifest.updated_at = utc_now_iso()
    atomic_write_json(path, manifest.to_dict())

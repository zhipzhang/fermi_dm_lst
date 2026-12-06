"""Safe subprocess wrapper around Fermitools ``GtApp`` with isolated ``PFILES``."""

from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import manifests
from .manifests import CommandRecord, to_manifest_path, utc_now_iso

_PATH_PARAM_KEYS = frozenset({"infile", "infile1", "infile2", "outfile", "evfile", "scfile"})
_SENTINEL_PATH_VALUES = frozenset({"", "none", "default", "INDEF"})


class FermitoolsExecutionError(RuntimeError):
    """Raised when a Fermitools subprocess exits non-zero or fails validation."""

    def __init__(self, message: str, record: manifests.CommandRecord) -> None:
        super().__init__(message)
        self.record = record


def build_isolated_pfiles(
    writable_dir: Path,
    base_pfiles: str | None = None,
    conda_prefix: str | None = None,
    fermi_dir: str | None = None,
) -> str:
    """Build an isolated ``PFILES`` string ``<writable_dir>;<syspfiles>``."""
    raw = os.environ.get("PFILES", "") if base_pfiles is None else base_pfiles
    sys_part = ""
    if ";" in raw:
        sys_part = raw.split(";", 1)[1].strip()
    elif raw.strip():
        parts = [part for part in raw.split(":") if part and part != "." and "syspfiles" in part]
        sys_part = ":".join(parts)

    if not sys_part:
        candidates: list[Path] = []
        eff_fermi_dir = os.environ.get("FERMI_DIR", "") if fermi_dir is None else fermi_dir
        if eff_fermi_dir:
            candidates.append(Path(eff_fermi_dir) / "syspfiles")
        eff_conda_prefix = (
            os.environ.get("CONDA_PREFIX", "") if conda_prefix is None else conda_prefix
        )
        if eff_conda_prefix:
            candidates.append(Path(eff_conda_prefix) / "share" / "fermitools" / "syspfiles")
        for candidate in candidates:
            if candidate.is_dir():
                sys_part = str(candidate)
                break

    return f"{writable_dir};{sys_part}" if sys_part else str(writable_dir)


@contextmanager
def isolated_pfiles_env(tool_name: str) -> Iterator[dict[str, str]]:
    """Temporarily point ``PFILES`` to a fresh per-invocation writable directory."""
    old_pfiles = os.environ.get("PFILES")
    with tempfile.TemporaryDirectory(prefix=f"fermi_pfiles_{tool_name}_") as tmp_dir:
        pfiles_value = build_isolated_pfiles(Path(tmp_dir))
        os.environ["PFILES"] = pfiles_value
        child_env = os.environ.copy()
        child_env["PFILES"] = pfiles_value
        try:
            yield child_env
        finally:
            if old_pfiles is None:
                os.environ.pop("PFILES", None)
            else:
                os.environ["PFILES"] = old_pfiles


def _portable_param_value(key: str, value: Any, output_dir: Path) -> Any:
    if key in _PATH_PARAM_KEYS and isinstance(value, (str, Path)):
        text = str(value)
        if text in _SENTINEL_PATH_VALUES:
            return text
        return to_manifest_path(text, output_dir)
    return value


def _format_recorded_command(
    executable: str,
    arg_pairs: list[tuple[str, Any]],
    output_dir: Path,
) -> str:
    """Format a recorded CLI invocation using paths relative to ``output_dir``.

    Note: if intermediate files were deleted (for example when ``keep_gtselect_files`` or
    ``keep_temp_ev_files`` is false), re-running the recorded command directly requires
    regenerating those intermediate inputs first.
    """
    tokens = [executable]
    for key, value in arg_pairs:
        portable_val = _portable_param_value(key, value, output_dir)
        tokens.append(f"{key}={portable_val}")
    return shlex.join(tokens)


def run_fermitools_app(
    tool_name: str,
    params: Mapping[str, Any],
    *,
    log_path: Path,
    output_dir: Path,
    atomic_output_param: str | None = None,
) -> CommandRecord:
    """Validate parameters with ``GtApp`` and execute a Fermitools CLI in isolation.

    Parameters inside ``output_dir`` are stored relative to ``output_dir`` in the
    returned :class:`~fermi_dm_lst.init.manifests.CommandRecord`. When ``atomic_output_param``
    is given (for example ``"outfile"``), the tool writes to a sibling temporary file first
    and atomically replaces the final destination only if ``returncode == 0``.
    """
    from fermitools.GtApp import GtApp

    log_path.parent.mkdir(parents=True, exist_ok=True)
    final_output: Path | None = None
    temp_output: Path | None = None
    exec_params: dict[str, Any] = dict(params)

    if atomic_output_param is not None:
        if atomic_output_param not in exec_params:
            raise ValueError(
                f"atomic_output_param {atomic_output_param!r} missing from {tool_name} params."
            )
        final_output = Path(str(exec_params[atomic_output_param]))
        final_output.parent.mkdir(parents=True, exist_ok=True)
        temp_output = final_output.with_name(
            f".{final_output.stem}.{os.getpid()}.tmp{final_output.suffix}"
        )
        exec_params[atomic_output_param] = str(temp_output)

    portable_params = {
        key: _portable_param_value(key, value, output_dir) for key, value in params.items()
    }
    portable_log = to_manifest_path(log_path, output_dir)

    started_at = utc_now_iso()
    t0 = time.monotonic()

    try:
        with isolated_pfiles_env(tool_name) as child_env:
            app = GtApp(tool_name)
            for key, value in exec_params.items():
                app[key] = value

            argv = [app.app]
            record_pairs: list[tuple[str, Any]] = []
            for key in app.pars.keys():
                try:
                    actual_val = app.pars[key]
                except ValueError:
                    # Match Pil.__call__: skip unpopulated numeric .par defaults
                    # (e.g. gtbin.par leaves enumbins/tstart empty in CMAP mode).
                    if key in exec_params:
                        raise
                    continue
                argv.append(f"{key}={actual_val}")
                recorded_val = params[key] if key == atomic_output_param else actual_val
                record_pairs.append((key, recorded_val))

            reproducible_cmd = _format_recorded_command(app.app, record_pairs, output_dir)

            with log_path.open("w", encoding="utf-8") as log_handle:
                proc = subprocess.run(
                    argv,
                    env=child_env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                )

        elapsed = round(time.monotonic() - t0, 3)
        finished_at = utc_now_iso()

        if proc.returncode != 0:
            record = CommandRecord(
                tool=tool_name,
                params=portable_params,
                command=reproducible_cmd,
                status="failed",
                returncode=proc.returncode,
                started_at=started_at,
                finished_at=finished_at,
                elapsed_sec=elapsed,
                log_path=portable_log,
            )
            raise FermitoolsExecutionError(
                f"{tool_name} failed with returncode={proc.returncode} (see {log_path}).",
                record,
            )

        if temp_output is not None and final_output is not None:
            if not temp_output.is_file():
                record = CommandRecord(
                    tool=tool_name,
                    params=portable_params,
                    command=reproducible_cmd,
                    status="failed",
                    returncode=proc.returncode,
                    started_at=started_at,
                    finished_at=finished_at,
                    elapsed_sec=elapsed,
                    log_path=portable_log,
                )
                raise FermitoolsExecutionError(
                    f"{tool_name} exited 0 but did not produce expected output {temp_output}.",
                    record,
                )
            os.replace(temp_output, final_output)

        return CommandRecord(
            tool=tool_name,
            params=portable_params,
            command=reproducible_cmd,
            status="completed",
            returncode=proc.returncode,
            started_at=started_at,
            finished_at=finished_at,
            elapsed_sec=elapsed,
            log_path=portable_log,
        )
    finally:
        if temp_output is not None and temp_output.exists():
            temp_output.unlink(missing_ok=True)

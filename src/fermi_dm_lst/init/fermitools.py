"""Fermitools ``GtApp`` subprocess runner with isolated ``PFILES`` and thin CLI wrappers."""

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


def build_isolated_pfiles(
    writable_dir: Path,
    base_pfiles: str | None = None,
    conda_prefix: str | None = None,
    fermi_dir: str | None = None,
) -> str:
    """Build ``<writable_dir>;<syspfiles>`` so parallel Fermitools jobs never race on ``.par``."""
    raw = os.environ.get("PFILES", "") if base_pfiles is None else base_pfiles
    if ";" in raw:
        sys_part = raw.split(";", 1)[1].strip()
    else:
        sys_part = ":".join(p for p in raw.split(":") if p and p != "." and "syspfiles" in p)

    if not sys_part:
        fermi = os.environ.get("FERMI_DIR", "") if fermi_dir is None else fermi_dir
        conda = os.environ.get("CONDA_PREFIX", "") if conda_prefix is None else conda_prefix
        candidates = [
            *([] if not fermi else [Path(fermi) / "syspfiles"]),
            *([] if not conda else [Path(conda) / "share" / "fermitools" / "syspfiles"]),
        ]
        sys_part = next((str(c) for c in candidates if c.is_dir()), "")

    return f"{writable_dir};{sys_part}" if sys_part else str(writable_dir)


@contextmanager
def isolated_pfiles_env(tool_name: str) -> Iterator[dict[str, str]]:
    """Temporarily point ``PFILES`` to a fresh per-invocation writable directory."""
    old_pfiles = os.environ.get("PFILES")
    with tempfile.TemporaryDirectory(prefix=f"fermi_pfiles_{tool_name}_") as tmp_dir:
        pfiles = build_isolated_pfiles(Path(tmp_dir))
        os.environ["PFILES"] = pfiles
        child_env = {**os.environ, "PFILES": pfiles}
        try:
            yield child_env
        finally:
            if old_pfiles is None:
                os.environ.pop("PFILES", None)
            else:
                os.environ["PFILES"] = old_pfiles


def run_gt(
    tool_name: str,
    params: Mapping[str, Any],
    *,
    log_path: Path,
    step: Any = None,
) -> None:
    """Validate ``params`` via ``GtApp``, run ``tool_name``, and record onto ``step`` if given."""
    from fermitools.GtApp import GtApp

    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    with isolated_pfiles_env(tool_name) as child_env:
        app = GtApp(tool_name)
        for key, value in params.items():
            app[key] = value

        argv = [app.app]
        for key in app.pars.keys():
            try:
                val = app.pars[key]
            except ValueError:
                if key in params:
                    raise
                continue
            argv.append(f"{key}={val}")

        with log_path.open("w", encoding="utf-8") as log_handle:
            proc = subprocess.run(
                argv,
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                check=False,
            )

    elapsed = round(time.monotonic() - t0, 4)
    if step is not None:
        step.record_command(
            program=tool_name,
            argv=argv,
            shell=shlex.join(argv),
            returncode=proc.returncode,
            log_file=log_path,
            elapsed_seconds=elapsed,
        )

    if proc.returncode != 0:
        raise RuntimeError(
            f"{tool_name} failed with returncode={proc.returncode} (see {log_path})."
        )


def gtselect(
    infile: str | Path,
    outfile: Path,
    *,
    tmin: float,
    tmax: float,
    ra: float | str = "INDEF",
    dec: float | str = "INDEF",
    rad: float | str = "INDEF",
    emin: float = 0.0,
    emax: float = 1e9,
    zmax: float = 180.0,
    evclass: int | str = "INDEF",
    evtype: int | str = "INDEF",
    chatter: int = 2,
    log_path: Path,
    step: Any = None,
) -> None:
    """Run ``gtselect`` with explicit selection cuts (defaults perform time-only GTI clipping)."""
    run_gt(
        "gtselect",
        {
            "infile": str(infile),
            "outfile": str(outfile),
            "ra": ra,
            "dec": dec,
            "rad": rad,
            "tmin": tmin,
            "tmax": tmax,
            "emin": emin,
            "emax": emax,
            "zmax": zmax,
            "evclass": evclass,
            "evtype": evtype,
            "chatter": chatter,
        },
        log_path=log_path,
        step=step,
    )


def gtmktime(
    evfile: Path,
    scfile: Path,
    outfile: Path,
    *,
    gtmktime_filter: str,
    chatter: int = 2,
    log_path: Path,
    step: Any = None,
) -> None:
    """Run ``gtmktime`` with ``roicut=no`` for global all-sky GTI compatibility."""
    run_gt(
        "gtmktime",
        {
            "evfile": str(evfile),
            "scfile": str(scfile),
            "outfile": str(outfile),
            "filter": gtmktime_filter,
            "roicut": "no",
            "chatter": chatter,
        },
        log_path=log_path,
        step=step,
    )


def gtltcube(
    evfile: Path,
    scfile: Path,
    outfile: Path,
    *,
    dcostheta: float,
    binsz: float,
    phibins: int,
    zmax: float,
    chatter: int = 2,
    log_path: Path,
    step: Any = None,
) -> None:
    """Run all-sky ``gtltcube``."""
    run_gt(
        "gtltcube",
        {
            "evfile": str(evfile),
            "scfile": str(scfile),
            "outfile": str(outfile),
            "dcostheta": dcostheta,
            "binsz": binsz,
            "phibins": phibins,
            "zmax": zmax,
            "chatter": chatter,
        },
        log_path=log_path,
        step=step,
    )


def gtltsum(
    infile1: str | Path,
    outfile: Path,
    *,
    chatter: int = 2,
    log_path: Path,
    step: Any = None,
) -> None:
    """Merge livetime cubes with ``gtltsum`` (pass ``@chunk_list.txt`` as ``infile1``)."""
    run_gt(
        "gtltsum",
        {
            "infile1": str(infile1),
            "infile2": "none",
            "outfile": str(outfile),
            "chatter": chatter,
        },
        log_path=log_path,
        step=step,
    )

"""Minimal serial/parallel job runner shared by Stage 1 pipelines."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, TypeVar

T = TypeVar("T")


def run_parallel(
    jobs: Sequence[tuple[str, Callable[..., T], tuple[Any, ...], dict[str, Any]]],
    *,
    workers: int,
    passthrough_errors: tuple[type[BaseException], ...] = (),
) -> tuple[dict[str, T], dict[str, Exception]]:
    """Run ``(job_id, fn, args, kwargs)`` serially or in a process pool.

    Returns ``(results_by_id, errors_by_id)`` preserving job IDs. Exceptions listed in
    ``passthrough_errors`` are re-raised immediately (or after pool teardown).
    """
    results: dict[str, T] = {}
    errors: dict[str, Exception] = {}
    effective = min(max(1, workers), max(1, len(jobs)))

    if effective <= 1:
        for job_id, fn, args, kwargs in jobs:
            try:
                results[job_id] = fn(*args, **kwargs)
            except passthrough_errors:
                raise
            except Exception as exc:
                errors[job_id] = exc
        return results, errors

    passthrough: BaseException | None = None
    with ProcessPoolExecutor(max_workers=effective) as pool:
        futures = {pool.submit(fn, *args, **kwargs): job_id for job_id, fn, args, kwargs in jobs}
        for fut in as_completed(futures):
            job_id = futures[fut]
            try:
                results[job_id] = fut.result()
            except passthrough_errors as exc:
                if passthrough is None:
                    passthrough = exc
            except Exception as exc:
                errors[job_id] = exc

    if passthrough is not None:
        raise passthrough
    return results, errors

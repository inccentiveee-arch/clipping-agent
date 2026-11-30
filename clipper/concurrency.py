"""Run every page in parallel while capping CPU-heavy work.

Pages (accounts) each get their own worker thread, so five pages scout, plan and
post at the same time. Transcription and rendering are CPU-bound, so they share a
global semaphore (settings.max_heavy_jobs) to keep the machine responsive.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from typing import Callable, Iterator, TypeVar

log = logging.getLogger(__name__)
T = TypeVar("T")

_heavy: threading.BoundedSemaphore | None = None
_heavy_lock = threading.Lock()


def configure_heavy_jobs(n: int) -> None:
    global _heavy
    with _heavy_lock:
        _heavy = threading.BoundedSemaphore(max(1, n))


@contextmanager
def heavy_job() -> Iterator[None]:
    global _heavy
    if _heavy is None:
        configure_heavy_jobs(2)
    assert _heavy is not None
    _heavy.acquire()
    try:
        yield
    finally:
        _heavy.release()


def run_per_account(
    accounts: list, fn: Callable[[object], T], max_workers: int, label: str
) -> dict[str, T | BaseException]:
    """Run fn(account) for every account concurrently. One page failing never stops the others."""
    results: dict[str, T | BaseException] = {}
    if not accounts:
        return results
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(accounts))), thread_name_prefix=label) as ex:
        futs = {ex.submit(fn, a): a.id for a in accounts}
        for fut in as_completed(futs):
            aid = futs[fut]
            try:
                results[aid] = fut.result()
            except BaseException as e:  # noqa: BLE001 - isolate pages from each other
                log.exception("[%s] %s failed", aid, label)
                results[aid] = e
    return results

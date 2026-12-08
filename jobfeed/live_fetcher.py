"""Live job fetching with a time budget and a snapshot fallback.

fetch_live_jobs() pulls Arbeitnow, Remotive and Jobicy in parallel, merges and
deduplicates the results, and returns a LiveFeed. It never raises.

Failure model: the source adapters swallow every error and return [], so a
500, a 429, a DNS failure and a timeout all look like an empty list here. A
source counts as failed when it returns no jobs, raises anyway, or is still
running when the overall time budget runs out.

Fallback order:
    1. Both sources return jobs        -> source="live", no warning.
    2. One source returns jobs         -> source="live", soft warning naming
                                          the failed source.
    3. Neither source returns jobs     -> data/live/snapshot_latest.json,
                                          source="snapshot", warning
                                          "Showing cached snapshot from ...".
    4. Snapshot missing or unreadable  -> source="empty", jobs=[], warning.

This module does not import streamlit. The UI layer wraps fetch_live_jobs in
st.cache_data(ttl=900).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jobfeed.dedupe import deduplicate_jobs
from jobfeed.schema import JobPosting
from jobfeed.sources.arbeitnow import ArbeitnowAdapter
from jobfeed.sources.remotive import RemotiveAdapter
from jobfeed.sources.jobicy import JobicyAdapter

REPO_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_PATH = REPO_ROOT / "data" / "live" / "snapshot_latest.json"

_DISPLAY_NAMES = {"arbeitnow": "Arbeitnow", "remotive": "Remotive", "jobicy": "Jobicy"}

# Sources fetched after the two core boards. Jobicy adds sectors the core
# boards rarely carry (sales, admin, support, healthcare). Tests set this to [].
EXTRA_ADAPTERS: list[Any] = [JobicyAdapter]
_JOB_FIELDS = {f.name: f.type for f in fields(JobPosting)}
_BOOL_FIELDS = {"remote", "description_is_truncated"}


@dataclass
class LiveFeed:
    """Result of a live fetch attempt.

    Attributes:
        jobs: Deduplicated job postings (empty when nothing could be loaded).
        source: "live", "snapshot" or "empty".
        fetched_at: ISO 8601 timestamp of the data. For "live" and "empty"
            this is the time of the call; for "snapshot" it is the newest
            fetched_at stored in the snapshot.
        warning: Human-readable message for the UI, or None when all is well.
        per_source: Raw job count per source name before deduplication. For a
            snapshot this counts the snapshot's jobs by their source field.
        elapsed_s: Wall-clock seconds the call took.
    """

    jobs: list[JobPosting]
    source: str
    fetched_at: str
    warning: str | None
    per_source: dict[str, int] = field(default_factory=dict)
    elapsed_s: float = 0.0


def _now_iso() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _display_name(name: str) -> str:
    """Return the human name for a source identifier."""
    return _DISPLAY_NAMES.get(name, name.capitalize())


def _human_date(iso_value: str) -> str:
    """Format an ISO timestamp as e.g. "6 Dec 2026, 22:29 UTC".

    Args:
        iso_value: ISO 8601 timestamp. Naive values are treated as UTC.

    Returns:
        The formatted date, or the input unchanged when it cannot be parsed.
    """
    try:
        dt = datetime.fromisoformat(iso_value.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return iso_value or "an unknown date"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    return f"{dt.day} {dt:%b %Y, %H:%M} UTC"


def _build_adapters(timeout: float) -> list[Any]:
    """Create the source adapters with a socket timeout inside the budget.

    The adapters read their urlopen timeout from the _TIMEOUT_SECONDS class
    attribute (10 s). Setting it on the instance shortens it for this call
    only, without touching the class or other callers.

    Args:
        timeout: Overall time budget in seconds.

    Returns:
        List of adapter instances.
    """
    adapters: list[Any] = [ArbeitnowAdapter(), RemotiveAdapter()]
    adapters.extend(cls() for cls in EXTRA_ADAPTERS)
    for adapter in adapters:
        try:
            adapter._TIMEOUT_SECONDS = max(0.5, float(timeout))
        except Exception:
            pass
    return adapters


def _job_from_dict(item: dict[str, Any]) -> JobPosting:
    """Build a JobPosting from a snapshot dict, tolerating missing fields.

    Args:
        item: One job as stored in the snapshot JSON.

    Returns:
        JobPosting instance.

    Raises:
        ValueError: If the item is not a dict or lacks id and title.
    """
    if not isinstance(item, dict) or not item.get("id") or not item.get("title"):
        raise ValueError("snapshot item missing id or title")
    kwargs: dict[str, Any] = {}
    for name in _JOB_FIELDS:
        value = item.get(name)
        if name in _BOOL_FIELDS:
            kwargs[name] = bool(value)
        else:
            kwargs[name] = "" if value is None else str(value)
    return JobPosting(**kwargs)


def load_snapshot(path: Path | str | None = None) -> list[JobPosting]:
    """Load a snapshot file into JobPosting objects.

    Args:
        path: Snapshot path. Defaults to data/live/snapshot_latest.json under
            the repo root (resolved from this file, not the working directory).

    Returns:
        List of JobPosting objects. Malformed items are skipped.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the file is not a JSON list (json errors included).
    """
    snapshot = Path(path) if path is not None else SNAPSHOT_PATH
    with open(snapshot, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and isinstance(data.get("jobs"), list):
        data = data["jobs"]
    if not isinstance(data, list):
        raise ValueError("snapshot is not a JSON list")
    jobs: list[JobPosting] = []
    for item in data:
        try:
            jobs.append(_job_from_dict(item))
        except (ValueError, TypeError):
            continue
    return jobs


def save_snapshot(jobs: list[JobPosting], path: Path | str | None = None) -> Path:
    """Write jobs to a snapshot file in the same format as fetch_snapshot.py.

    The write goes to a temporary file first and is then renamed, so a crash
    mid-write cannot leave a half-written snapshot behind.

    Args:
        jobs: Job postings to save.
        path: Destination. Defaults to data/live/snapshot_latest.json.

    Returns:
        The path written.
    """
    target = Path(path) if path is not None else SNAPSHOT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump([asdict(job) for job in jobs], f, indent=2)
    tmp.replace(target)
    return target


def _newest_fetched_at(jobs: list[JobPosting], snapshot: Path) -> str:
    """Return the newest fetched_at in the jobs, or the file mtime as a fallback."""
    parsed: list[tuple[datetime, str]] = []
    for job in jobs:
        try:
            dt = datetime.fromisoformat(job.fetched_at.replace("Z", "+00:00"))
        except ValueError:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        parsed.append((dt, job.fetched_at))
    if parsed:
        return max(parsed, key=lambda pair: pair[0])[1]
    try:
        mtime = snapshot.stat().st_mtime
        return datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
    except OSError:
        return ""


def _fallback(reason: str, start: float, snapshot_path: Path | None) -> LiveFeed:
    """Build a LiveFeed from the snapshot, or an empty one if that fails.

    Args:
        reason: Short description of why live data was not used.
        start: perf_counter value at the start of the call.
        snapshot_path: Snapshot location (None means the default).

    Returns:
        LiveFeed with source "snapshot" or "empty".
    """
    snapshot = snapshot_path if snapshot_path is not None else SNAPSHOT_PATH
    try:
        jobs = load_snapshot(snapshot)
    except FileNotFoundError:
        return LiveFeed(
            jobs=[],
            source="empty",
            fetched_at=_now_iso(),
            warning=f"{reason} No cached snapshot was found, so there are no jobs to show.",
            per_source={},
            elapsed_s=time.perf_counter() - start,
        )
    except Exception:
        return LiveFeed(
            jobs=[],
            source="empty",
            fetched_at=_now_iso(),
            warning=f"{reason} The cached snapshot could not be read, so there are no jobs to show.",
            per_source={},
            elapsed_s=time.perf_counter() - start,
        )

    if not jobs:
        return LiveFeed(
            jobs=[],
            source="empty",
            fetched_at=_now_iso(),
            warning=f"{reason} The cached snapshot is empty, so there are no jobs to show.",
            per_source={},
            elapsed_s=time.perf_counter() - start,
        )

    fetched_at = _newest_fetched_at(jobs, snapshot)
    return LiveFeed(
        jobs=jobs,
        source="snapshot",
        fetched_at=fetched_at,
        warning=f"Showing cached snapshot from {_human_date(fetched_at)}. {reason}",
        per_source=dict(Counter(job.source for job in jobs)),
        elapsed_s=time.perf_counter() - start,
    )


def fetch_live_jobs(
    max_items_per_source: int = 200,
    timeout: float = 5.0,
    snapshot_path: Path | str | None = None,
) -> LiveFeed:
    """Fetch live jobs from Arbeitnow, Remotive and Jobicy within a time budget.

    Both sources are fetched in parallel. Any source still running when the
    budget expires counts as failed; its thread is abandoned (the executor is
    shut down with wait=False) so a slow socket cannot block the caller.

    Args:
        max_items_per_source: Maximum jobs requested from each source.
        timeout: Overall time budget in seconds for the network part.
        snapshot_path: Optional snapshot override (mainly for tests).

    Returns:
        LiveFeed. This function never raises.
    """
    start = time.perf_counter()
    snap = Path(snapshot_path) if snapshot_path is not None else None

    try:
        adapters = _build_adapters(timeout)
        results: dict[str, list[JobPosting]] = {}
        failed: list[str] = []

        executor = ThreadPoolExecutor(max_workers=max(2, len(adapters)), thread_name_prefix="live-fetch")
        try:
            futures: dict[Future, str] = {
                executor.submit(adapter.fetch, max_items_per_source): adapter.name
                for adapter in adapters
            }
            done, _not_done = wait(futures, timeout=timeout)
            for future, name in futures.items():
                if future not in done:
                    future.cancel()
                    failed.append(name)
                    continue
                try:
                    jobs = list(future.result() or [])
                except Exception:
                    jobs = []
                if jobs:
                    results[name] = jobs
                else:
                    failed.append(name)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        per_source = {adapter.name: len(results.get(adapter.name, [])) for adapter in adapters}

        if not results:
            return _fallback("The job boards returned no jobs or did not respond in time.", start, snap)

        merged: list[JobPosting] = []
        for adapter in adapters:
            merged.extend(results.get(adapter.name, []))
        try:
            unique = deduplicate_jobs(merged)
        except Exception:
            unique = merged

        warning: str | None = None
        if failed:
            failed_names = " and ".join(_display_name(n) for n in failed)
            ok_names = " and ".join(_display_name(n) for n in results)
            warning = (
                f"{failed_names} did not respond, so these are live jobs from "
                f"{ok_names} only."
            )

        return LiveFeed(
            jobs=unique,
            source="live",
            fetched_at=_now_iso(),
            warning=warning,
            per_source=per_source,
            elapsed_s=time.perf_counter() - start,
        )
    except Exception:
        # Last line of defence: never let the UI crash on a fetch.
        try:
            return _fallback("Live fetch failed unexpectedly.", start, snap)
        except Exception:
            return LiveFeed(
                jobs=[],
                source="empty",
                fetched_at=_now_iso(),
                warning="Live fetch failed and no cached jobs are available.",
                per_source={},
                elapsed_s=time.perf_counter() - start,
            )

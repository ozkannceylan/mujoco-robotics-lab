"""Append-only crash-safe commit journal for irreversible pipetting steps.

Each liquid commit writes JSONL records to a caller-provided directory:
  1. ``requested`` - written and fsynced BEFORE ``bCommitReq`` is sent.
  2. ``applied``   - written and fsynced AFTER permit + ``apply_step``.
  3. ``verified``  - written and fsynced AFTER wrist/reflection passes.
     or ``uncertain`` - written if verification fails, E-stop/halt occurs
     while open, or the PLC reply is lost.
  4. ``resolved``  - optionally written when a human operator clears an
     uncertain commit via disposition (1=accept, 2=discard).

On restart, ``recovery_state()`` reads the journal to recover
``(nResumeCommitId, bResumeUncertain)``. Any ``requested`` or ``applied``
commit without a terminal ``verified`` or ``resolved`` record counts as
uncertain, and its ID is never replayed.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Any

VALID_STATES = frozenset({"requested", "applied", "verified", "uncertain", "resolved"})
_COMMIT_ID_RE = re.compile(r'"commit_id"\s*:\s*(-?\d+)')


@dataclass(frozen=True)
class JournalRecord:
    """Single immutable record read from the append-only commit journal."""

    commit_id: int
    step_index: int
    op: str
    target: str
    state: str
    timestamp_s: float
    reason: str = ""
    disposition: int = 0


def _fsync_directory(directory: Path) -> None:
    """Fsync a directory entry so newly created files survive power loss."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class CommitJournal:
    """Append-only JSONL commit journal stored under a caller-provided directory."""

    def __init__(self, journal_dir: Path | str, filename: str = "commit_journal.jsonl") -> None:
        self.dir = Path(journal_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / filename

    def _append(
        self,
        *,
        commit_id: int,
        step_index: int,
        op: str,
        target: str,
        state: str,
        reason: str = "",
        disposition: int = 0,
    ) -> JournalRecord:
        if state not in VALID_STATES:
            raise ValueError(f"Invalid journal state: {state!r}")
        if int(commit_id) <= 0:
            raise ValueError(f"commit_id must be positive, got {commit_id!r}")

        created = not self.path.exists()
        rec = JournalRecord(
            commit_id=int(commit_id),
            step_index=int(step_index),
            op=str(op),
            target=str(target),
            state=state,
            timestamp_s=float(time.time()),
            reason=str(reason),
            disposition=int(disposition),
        )
        payload: dict[str, Any] = {
            "commit_id": rec.commit_id,
            "step_index": rec.step_index,
            "op": rec.op,
            "target": rec.target,
            "state": rec.state,
            "timestamp_s": rec.timestamp_s,
        }
        if rec.reason:
            payload["reason"] = rec.reason
        if rec.disposition:
            payload["disposition"] = rec.disposition

        line = json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        fd = os.open(self.path, flags, 0o644)
        try:
            view = memoryview(line.encode("utf-8"))
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("short write to commit journal")
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)

        if created:
            _fsync_directory(self.dir)
        return rec

    def record_requested(self, commit_id: int, step_index: int, op: str, target: str) -> JournalRecord:
        """Append and fsync a ``requested`` record before sending ``bCommitReq``."""
        return self._append(
            commit_id=commit_id,
            step_index=step_index,
            op=op,
            target=target,
            state="requested",
        )

    def record_applied(self, commit_id: int, step_index: int, op: str, target: str) -> JournalRecord:
        """Append and fsync an ``applied`` record after permit and ``apply_step``."""
        return self._append(
            commit_id=commit_id,
            step_index=step_index,
            op=op,
            target=target,
            state="applied",
        )

    def record_verified(self, commit_id: int, step_index: int, op: str, target: str) -> JournalRecord:
        """Append and fsync a ``verified`` record after wrist/reflect passes."""
        return self._append(
            commit_id=commit_id,
            step_index=step_index,
            op=op,
            target=target,
            state="verified",
        )

    def record_uncertain(
        self, commit_id: int, step_index: int, op: str, target: str, reason: str = ""
    ) -> JournalRecord:
        """Append and fsync an ``uncertain`` record on reflect failure, stop, or lost reply."""
        return self._append(
            commit_id=commit_id,
            step_index=step_index,
            op=op,
            target=target,
            state="uncertain",
            reason=reason,
        )

    def record_resolved(
        self,
        commit_id: int,
        step_index: int,
        op: str,
        target: str,
        disposition: int,
    ) -> JournalRecord:
        """Append and fsync a ``resolved`` record after human disposition clears uncertainty."""
        return self._append(
            commit_id=commit_id,
            step_index=step_index,
            op=op,
            target=target,
            state="resolved",
            disposition=disposition,
        )

    def _parse_journal(self) -> tuple[list[JournalRecord], bool, int]:
        """Parse complete records and report torn/corrupt tail integrity.

        Returns ``(records, intact, max_torn_commit_id)``. A missing trailing
        newline or any unreadable line marks the journal as not intact so
        recovery fails closed instead of dropping a possibly durable commit ID.
        """
        if not self.path.exists():
            return [], True, 0
        raw = self.path.read_text(encoding="utf-8")
        intact = (not raw) or raw.endswith("\n")
        out: list[JournalRecord] = []
        torn_max_id = 0
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                rec = JournalRecord(
                    commit_id=int(obj["commit_id"]),
                    step_index=int(obj["step_index"]),
                    op=str(obj["op"]),
                    target=str(obj["target"]),
                    state=str(obj["state"]),
                    timestamp_s=float(obj.get("timestamp_s", 0.0)),
                    reason=str(obj.get("reason", "")),
                    disposition=int(obj.get("disposition", 0)),
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                intact = False
                match = _COMMIT_ID_RE.search(stripped)
                if match is not None:
                    torn_max_id = max(torn_max_id, int(match.group(1)))
                continue
            if rec.state not in VALID_STATES or rec.commit_id <= 0:
                intact = False
                torn_max_id = max(torn_max_id, rec.commit_id)
                continue
            out.append(rec)
        return out, intact, torn_max_id

    def records(self) -> list[JournalRecord]:
        """Read all complete records currently stored in the journal."""
        recs, _intact, _torn = self._parse_journal()
        return recs

    def recovery_state(self) -> tuple[int, bool]:
        """Recover ``(nResumeCommitId, bResumeUncertain)`` from the journal.

        ``nResumeCommitId`` is the highest requested commit ID (0 if empty).
        ``bResumeUncertain`` is True if any commit has a ``requested``,
        ``applied``, or ``uncertain`` entry without a subsequent ``verified``
        or ``resolved`` entry, or if the journal tail is torn or corrupt.
        """
        recs, intact, torn_max_id = self._parse_journal()
        last_requested_id = torn_max_id
        latest_state: dict[int, str] = {}
        for rec in recs:
            last_requested_id = max(last_requested_id, rec.commit_id)
            latest_state[rec.commit_id] = rec.state

        if not recs and intact and torn_max_id <= 0:
            return 0, False

        uncertain = (not intact) or any(
            st not in ("verified", "resolved") for st in latest_state.values()
        )
        return last_requested_id, uncertain

    def next_commit_id(self) -> int:
        """Return the strictly monotonic next commit ID (never replaying a lost ID)."""
        last_id, _ = self.recovery_state()
        return last_id + 1

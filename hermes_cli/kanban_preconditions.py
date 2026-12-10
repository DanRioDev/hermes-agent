"""Operator preconditions, state revision tokens, and typed receipts for ``hermes kanban``.

All precondition checks run inside ``write_txn(conn)`` (``BEGIN IMMEDIATE``) at the
Hermes authority boundary so competing writers cannot slip in between a UI/CLI
preflight and the database mutation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import sqlite3
from typing import Any, Optional

CONTRACT_VERSION = "hermes-kanban-operator-preconditions-v1"
REVISION_ALGORITHM = "v1:sha256-24"

PRECONDITION_FLAGS: tuple[str, ...] = (
    "--expected-status",
    "--expected-revision",
    "--expected-claim",
    "--expected-parents",
    "--json",
)

ATOMIC_COMMENT_TRANSITIONS: tuple[str, ...] = (
    "block",
    "schedule",
    "unblock",
    "reopen-review",
)


@dataclass(frozen=True)
class OperatorPreconditions:
    """Caller-pinned task state checked atomically inside ``write_txn``."""

    expected_status: Optional[str] = None
    expected_revision: Optional[str] = None
    expected_claim: Optional[str] = None
    expected_run_id: Optional[int] = None
    expected_parents: Optional[tuple[str, ...]] = None

    def is_empty(self) -> bool:
        return (
            self.expected_status is None
            and self.expected_revision is None
            and self.expected_claim is None
            and self.expected_run_id is None
            and self.expected_parents is None
        )

    @classmethod
    def from_args(cls, args: Any) -> OperatorPreconditions:
        status = getattr(args, "expected_status", None)
        revision = getattr(args, "expected_revision", None)
        raw_claim = getattr(args, "expected_claim", None)
        raw_parents = getattr(args, "expected_parents", None)

        claim: Optional[str] = None
        run_id: Optional[int] = None
        if raw_claim is not None:
            norm = str(raw_claim).strip().lower()
            if norm in {"none", "unclaimed"}:
                claim = "none"
            elif norm == "claimed":
                claim = "claimed"
            elif norm.startswith("run:"):
                suffix = norm[4:].strip()
                try:
                    run_id = int(suffix)
                except ValueError as exc:
                    raise ValueError(f"invalid --expected-claim run id: {raw_claim!r}") from exc
                if run_id <= 0:
                    raise ValueError(f"invalid --expected-claim run id: {raw_claim!r}")
                claim = f"run:{run_id}"
            else:
                raise ValueError(
                    f"invalid --expected-claim {raw_claim!r} (use 'none', 'claimed', or 'run:<id>')"
                )

        parents: Optional[tuple[str, ...]] = None
        if raw_parents is not None:
            parts = [p.strip() for p in str(raw_parents).split(",") if p.strip()]
            parents = tuple(sorted(dict.fromkeys(parts)))

        return cls(
            expected_status=status.strip() if isinstance(status, str) and status.strip() else None,
            expected_revision=revision.strip() if isinstance(revision, str) and revision.strip() else None,
            expected_claim=claim,
            expected_run_id=run_id,
            expected_parents=parents,
        )


class PreconditionError(RuntimeError):
    """Raised inside ``write_txn`` when an operator precondition does not match."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        task_id: str,
        snapshot: Optional[dict[str, Any]] = None,
        expected: Any = None,
        actual: Any = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.task_id = task_id
        self.snapshot = snapshot
        self.expected = expected
        self.actual = actual


def compute_revision_token(fields: dict[str, Any]) -> str:
    """Deterministic ``v1:`` revision digest over task state + event/comment watermarks + parents."""
    canonical = {
        "task_id": fields["task_id"],
        "status": fields["status"],
        "assignee": fields["assignee"],
        "block_kind": fields["block_kind"],
        "claim_lock": fields["claim_lock"],
        "worker_pid": fields["worker_pid"],
        "current_run_id": fields["current_run_id"],
        "priority": fields["priority"],
        "title": fields["title"],
        "body": fields["body"],
        "model_override": fields["model_override"],
        "provider_override": fields["provider_override"],
        "reasoning_effort": fields["reasoning_effort"],
        "scheduled_until": fields["scheduled_until"],
        "max_event_id": int(fields["max_event_id"] or 0),
        "max_comment_id": int(fields["max_comment_id"] or 0),
        "parents": list(fields["parents"]),
    }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return "v1:" + hashlib.sha256(payload).hexdigest()[:24]


def _row_opt(row: sqlite3.Row, col: str, default: Any = None) -> Any:
    try:
        return row[col]
    except (IndexError, KeyError):
        return default


def task_state_snapshot(conn: sqlite3.Connection, task_id: str) -> Optional[dict[str, Any]]:
    """Read a consistent task snapshot + revision token on ``conn``."""
    row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if row is None:
        return None
    max_event_row = conn.execute(
        "SELECT COALESCE(MAX(id), 0) AS n FROM task_events WHERE task_id = ?", (task_id,)
    ).fetchone()
    max_comment_row = conn.execute(
        "SELECT COALESCE(MAX(id), 0) AS n FROM task_comments WHERE task_id = ?", (task_id,)
    ).fetchone()
    parent_rows = conn.execute(
        "SELECT parent_id FROM task_links WHERE child_id = ? ORDER BY parent_id", (task_id,)
    ).fetchall()
    parents = [str(r[0]) for r in parent_rows]

    claim_lock = _row_opt(row, "claim_lock")
    worker_pid = _row_opt(row, "worker_pid")
    current_run_id = _row_opt(row, "current_run_id")
    claimed = bool(claim_lock is not None or worker_pid is not None or current_run_id is not None)

    fields: dict[str, Any] = {
        "task_id": str(row["id"]),
        "status": str(row["status"]),
        "assignee": _row_opt(row, "assignee"),
        "block_kind": _row_opt(row, "block_kind"),
        "claimed": claimed,
        "claim_lock": claim_lock,
        "worker_pid": worker_pid,
        "current_run_id": current_run_id,
        "priority": int(_row_opt(row, "priority", 0) or 0),
        "title": _row_opt(row, "title"),
        "body": _row_opt(row, "body"),
        "model_override": _row_opt(row, "model_override"),
        "provider_override": _row_opt(row, "provider_override"),
        "reasoning_effort": _row_opt(row, "reasoning_effort"),
        "scheduled_until": _row_opt(row, "scheduled_until"),
        "max_event_id": int(max_event_row[0] if max_event_row else 0),
        "max_comment_id": int(max_comment_row[0] if max_comment_row else 0),
        "parents": parents,
    }
    fields["revision"] = compute_revision_token(fields)
    return fields


def check_preconditions(
    conn: sqlite3.Connection,
    task_id: str,
    pre: Optional[OperatorPreconditions],
) -> Optional[dict[str, Any]]:
    """Verify ``pre`` inside an active ``write_txn(conn)``; raise ``PreconditionError`` on mismatch."""
    snapshot = task_state_snapshot(conn, task_id)
    if pre is None or pre.is_empty():
        return snapshot

    if snapshot is None:
        raise PreconditionError(
            "not_found",
            f"task {task_id} not found",
            task_id=task_id,
            snapshot=None,
            expected=task_id,
            actual=None,
        )

    if pre.expected_status is not None and snapshot["status"] != pre.expected_status:
        raise PreconditionError(
            "status_mismatch",
            f"expected status {pre.expected_status!r}, got {snapshot['status']!r}",
            task_id=task_id,
            snapshot=snapshot,
            expected=pre.expected_status,
            actual=snapshot["status"],
        )

    if pre.expected_claim == "none" and snapshot["claimed"]:
        raise PreconditionError(
            "claim_mismatch",
            f"expected unclaimed task {task_id}, but claim/run is active",
            task_id=task_id,
            snapshot=snapshot,
            expected="none",
            actual={"claimed": True, "current_run_id": snapshot["current_run_id"], "claim_lock": snapshot["claim_lock"]},
        )

    if pre.expected_claim == "claimed" and not snapshot["claimed"]:
        raise PreconditionError(
            "claim_mismatch",
            f"expected claimed task {task_id}, but no claim/run is active",
            task_id=task_id,
            snapshot=snapshot,
            expected="claimed",
            actual={"claimed": False},
        )

    if pre.expected_run_id is not None and snapshot["current_run_id"] != pre.expected_run_id:
        raise PreconditionError(
            "run_mismatch",
            f"expected current_run_id {pre.expected_run_id}, got {snapshot['current_run_id']!r}",
            task_id=task_id,
            snapshot=snapshot,
            expected=pre.expected_run_id,
            actual=snapshot["current_run_id"],
        )

    if pre.expected_parents is not None and tuple(snapshot["parents"]) != tuple(pre.expected_parents):
        raise PreconditionError(
            "parents_mismatch",
            f"expected parents {list(pre.expected_parents)}, got {snapshot['parents']}",
            task_id=task_id,
            snapshot=snapshot,
            expected=list(pre.expected_parents),
            actual=snapshot["parents"],
        )

    if pre.expected_revision is not None and snapshot["revision"] != pre.expected_revision:
        raise PreconditionError(
            "revision_mismatch",
            f"expected revision {pre.expected_revision}, got {snapshot['revision']}",
            task_id=task_id,
            snapshot=snapshot,
            expected=pre.expected_revision,
            actual=snapshot["revision"],
        )

    return snapshot


def make_receipt(
    *,
    ok: bool,
    outcome: str,
    action: str,
    board: str,
    task_id: Optional[str],
    message: str,
    conflict_code: Optional[str] = None,
    before: Optional[dict[str, Any]] = None,
    after: Optional[dict[str, Any]] = None,
    db_committed: bool = False,
    comment_written: bool = False,
    worker_signal: Optional[dict[str, Any]] = None,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "contract": CONTRACT_VERSION,
        "ok": bool(ok),
        "outcome": outcome,
        "action": action,
        "board": board,
        "task_id": task_id,
        "conflict_code": conflict_code,
        "message": message,
        "before": before,
        "after": after,
        "side_effects": {
            "db_committed": bool(db_committed),
            "comment_written": bool(comment_written),
            "worker_signal": worker_signal,
        },
    }
    if extra:
        receipt["extra"] = extra
    return receipt


def operator_capabilities() -> dict[str, Any]:
    """Machine-readable capability descriptor for OMH and external operator clients."""
    def _op(
        *,
        supported: bool = True,
        guarded: bool = True,
        atomic_comment: bool = False,
        worker_signal_separated: bool = False,
        reason: Optional[str] = None,
    ) -> dict[str, Any]:
        return {
            "supported": supported,
            "guarded": guarded,
            "atomic_comment": atomic_comment,
            "worker_signal_separated": worker_signal_separated,
            "reason": reason,
        }

    return {
        "schema_version": 1,
        "contract": CONTRACT_VERSION,
        "revision_algorithm": REVISION_ALGORITHM,
        "precondition_flags": list(PRECONDITION_FLAGS),
        "atomic_comment_transitions": list(ATOMIC_COMMENT_TRANSITIONS),
        "queue_admission": {
            "supported": True,
            "modes": ["triage", "queue"],
            "default_triage_safe": True,
            "preview_flag": "--dry-run",
            "admission_flag": "--admission",
            "policy_digest_flag": "--expected-policy-digest",
            "expected_status_flag": "--expected-status",
            "idempotency_flag": "--idempotency-key",
            "live_queue_requires": [
                "--expected-policy-digest",
                "--expected-status",
                "--idempotency-key",
            ],
            "policy_digest_algorithm": REVISION_ALGORITHM,
            "policy_transactional": False,
            "policy_sources": ["config.yaml", "board.json", "profiles"],
            "policy_guard_note": (
                "SQLite BEGIN IMMEDIATE guards idempotency_key, parent links, and task/event creation; "
                "config.yaml and board.json live outside kanban.db and are checked via --expected-policy-digest "
                "rather than transactional locking."
            ),
        },
        "operations": {
            "create": _op(),
            "queue-admission": _op(
                reason=(
                    "Deliberate admission via `hermes kanban create --admission queue`; "
                    "policy source (config.yaml/board.json) is checked via --expected-policy-digest, "
                    "not SQLite-locked."
                ),
            ),
            "assign": _op(),
            "reclaim": _op(worker_signal_separated=True),
            "reassign": _op(worker_signal_separated=True),
            "set-model": _op(),
            "edit": _op(),
            "complete": _op(),
            "block": _op(atomic_comment=True),
            "schedule": _op(atomic_comment=True),
            "unblock": _op(atomic_comment=True),
            "request-review": _op(),
            "request-changes": _op(),
            "reopen-review": _op(atomic_comment=True),
            "promote": _op(),
            "archive": _op(worker_signal_separated=True),
            "archive-purge": _op(),
            "link": _op(),
            "unlink": _op(),
            "comment": _op(),
            "attach": _op(),
            "attach-rm": _op(),
            "set-reasoning-effort": _op(
                supported=False,
                guarded=False,
                reason="No CLI command exists for per-task reasoning_effort on this host.",
            ),
            "restore-archived": _op(
                supported=False,
                guarded=False,
                reason="No CLI command exists to restore an archived task on this host.",
            ),
        },
    }

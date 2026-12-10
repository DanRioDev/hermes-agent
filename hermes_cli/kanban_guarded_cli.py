"""Guarded single-task and bulk CLI runners for ``hermes kanban``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_preconditions as kp
from hermes_cli.kanban_output import _err, _print_json


def _parse_preconditions_or_err(args: argparse.Namespace, action: str, task_id: Optional[str]):
    """Return ``(preconditions_or_None, rc_or_None)``; emits JSON or stderr on invalid flags."""
    try:
        pre = kp.OperatorPreconditions.from_args(args)
    except ValueError as exc:
        if getattr(args, "json", False):
            _print_json(kp.make_receipt(
                ok=False,
                outcome="invalid_argument",
                action=action,
                board=kb.get_current_board(),
                task_id=task_id,
                conflict_code="invalid_precondition",
                message=str(exc),
                db_committed=False,
                comment_written=False,
            ))
        else:
            _err(f"kanban: {exc}", 2)
        return None, 2
    return (None if pre.is_empty() else pre), None


def _latest_worker_signal(conn, task_id: str, min_event_id: int) -> Optional[dict]:
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND id > ? "
        "AND kind IN ('reclaim_worker_termination', 'archive_worker_termination') "
        "ORDER BY id DESC LIMIT 1",
        (task_id, min_event_id),
    ).fetchone()
    if not row or not row["payload"]:
        return None
    try:
        parsed = json.loads(row["payload"])
        return parsed if isinstance(parsed, dict) else {"raw": parsed}
    except (json.JSONDecodeError, TypeError):
        return {"raw": row["payload"]}


def _run_single_guarded(
    args: argparse.Namespace,
    action: str,
    task_id: str,
    fn,
    *,
    ok_msg_fn,
    fail_msg_fn,
    fail_code: str = "refused",
    comment_written: bool = False,
    capture_worker_signal: bool = False,
    reraise_unguarded_errors: bool = False,
    extra_fn=None,
) -> int:
    pre, rc = _parse_preconditions_or_err(args, action, task_id)
    if rc is not None:
        return rc
    want_json = bool(getattr(args, "json", False))
    with kbc.connect_closing() as conn:
        before = kp.task_state_snapshot(conn, task_id) if want_json else None
        try:
            result = fn(conn, pre)
        except kp.PreconditionError as exc:
            if want_json:
                _print_json(kp.make_receipt(
                    ok=False,
                    outcome=("not_found" if exc.code == "not_found" else "conflict"),
                    action=action,
                    board=kb.get_current_board(),
                    task_id=exc.task_id,
                    conflict_code=exc.code,
                    message=exc.message,
                    before=exc.snapshot,
                    after=exc.snapshot,
                    db_committed=False,
                    comment_written=False,
                    extra={"expected": exc.expected, "actual": exc.actual},
                ))
            else:
                _err(f"kanban {action}: {exc.message}")
            return 1
        except (kb.LiveClaimError, kb.EmptyCompletionError, kb.AttachmentTooLarge, ValueError, RuntimeError) as exc:
            if reraise_unguarded_errors and not want_json and pre is None:
                raise
            after = kp.task_state_snapshot(conn, task_id) if want_json else None
            if isinstance(exc, kb.LiveClaimError):
                code = "live_claim"
            elif isinstance(exc, kb.EmptyCompletionError):
                code = "empty_completion"
            elif isinstance(exc, kb.AttachmentTooLarge):
                code = "attachment_too_large"
            else:
                code = "invalid_state"
            if want_json:
                _print_json(kp.make_receipt(
                    ok=False,
                    outcome="refused",
                    action=action,
                    board=kb.get_current_board(),
                    task_id=task_id,
                    conflict_code=code,
                    message=str(exc),
                    before=before,
                    after=after,
                    db_committed=False,
                    comment_written=False,
                ))
            else:
                err_rc = 2 if (action == "set-model" and isinstance(exc, (ValueError, RuntimeError))) else 1
                _err(f"kanban: {exc}", err_rc)
            return 2 if (not want_json and action == "set-model" and isinstance(exc, (ValueError, RuntimeError))) else 1

        if result:
            after = kp.task_state_snapshot(conn, task_id) if want_json else None
            worker_signal = (
                _latest_worker_signal(conn, task_id, before["max_event_id"] if before else 0)
                if (want_json and capture_worker_signal)
                else None
            )
            msg = ok_msg_fn(conn, result)
            if want_json:
                _print_json(kp.make_receipt(
                    ok=True,
                    outcome="applied",
                    action=action,
                    board=kb.get_current_board(),
                    task_id=task_id,
                    message=msg,
                    before=before,
                    after=after,
                    db_committed=True,
                    comment_written=comment_written,
                    worker_signal=worker_signal,
                    extra=(extra_fn(conn, result) if extra_fn else None),
                ))
            else:
                print(msg)
            return 0

        after = kp.task_state_snapshot(conn, task_id) if want_json else None
        msg = fail_msg_fn(conn)
        if want_json:
            _print_json(kp.make_receipt(
                ok=False,
                outcome=("not_found" if after is None else "refused"),
                action=action,
                board=kb.get_current_board(),
                task_id=task_id,
                conflict_code=("not_found" if after is None else fail_code),
                message=msg,
                before=before,
                after=after,
                db_committed=False,
                comment_written=False,
            ))
        else:
            _err(msg)
        return 1


def _run_bulk_guarded(
    args: argparse.Namespace,
    action: str,
    ids: list[str],
    per_id_fn,
    *,
    ok_msg_fn,
    fail_msg_fn,
    fail_code: str = "refused",
    comment_written: bool = False,
    capture_worker_signal: bool = False,
) -> int:
    pre, rc = _parse_preconditions_or_err(args, action, ids[0] if len(ids) == 1 else None)
    if rc is not None:
        return rc
    want_json = bool(getattr(args, "json", False))
    receipts: list[dict] = []
    failed = False
    board = kb.get_current_board()
    with kbc.connect_closing() as conn:
        for tid in ids:
            before = kp.task_state_snapshot(conn, tid) if want_json else None
            try:
                ok = bool(per_id_fn(conn, tid, pre))
            except kp.PreconditionError as exc:
                failed = True
                if want_json:
                    receipts.append(kp.make_receipt(
                        ok=False,
                        outcome=("not_found" if exc.code == "not_found" else "conflict"),
                        action=action,
                        board=board,
                        task_id=exc.task_id,
                        conflict_code=exc.code,
                        message=exc.message,
                        before=exc.snapshot,
                        after=exc.snapshot,
                        db_committed=False,
                        comment_written=False,
                        extra={"expected": exc.expected, "actual": exc.actual},
                    ))
                else:
                    print(f"kanban {action}: {exc.message}", file=sys.stderr)
                continue
            except (kb.LiveClaimError, kb.EmptyCompletionError, ValueError, RuntimeError) as exc:
                failed = True
                after = kp.task_state_snapshot(conn, tid) if want_json else None
                code = (
                    "live_claim" if isinstance(exc, kb.LiveClaimError)
                    else "empty_completion" if isinstance(exc, kb.EmptyCompletionError)
                    else "invalid_state"
                )
                if want_json:
                    receipts.append(kp.make_receipt(
                        ok=False,
                        outcome="refused",
                        action=action,
                        board=board,
                        task_id=tid,
                        conflict_code=code,
                        message=str(exc),
                        before=before,
                        after=after,
                        db_committed=False,
                        comment_written=False,
                    ))
                else:
                    print(fail_msg_fn(conn, tid, exc), file=sys.stderr)
                continue

            if ok:
                msg = ok_msg_fn(conn, tid)
                if want_json:
                    after = kp.task_state_snapshot(conn, tid)
                    worker_signal = (
                        _latest_worker_signal(conn, tid, before["max_event_id"] if before else 0)
                        if capture_worker_signal
                        else None
                    )
                    receipts.append(kp.make_receipt(
                        ok=True,
                        outcome="applied",
                        action=action,
                        board=board,
                        task_id=tid,
                        message=msg,
                        before=before,
                        after=after,
                        db_committed=True,
                        comment_written=comment_written,
                        worker_signal=worker_signal,
                    ))
                else:
                    print(msg)
            else:
                failed = True
                msg = fail_msg_fn(conn, tid, None)
                if want_json:
                    after = kp.task_state_snapshot(conn, tid)
                    receipts.append(kp.make_receipt(
                        ok=False,
                        outcome=("not_found" if after is None else "refused"),
                        action=action,
                        board=board,
                        task_id=tid,
                        conflict_code=("not_found" if after is None else fail_code),
                        message=msg,
                        before=before,
                        after=after,
                        db_committed=False,
                        comment_written=False,
                    ))
                else:
                    print(msg, file=sys.stderr)
    if want_json:
        _print_json(receipts[0] if len(receipts) == 1 else receipts)
    return 1 if failed else 0

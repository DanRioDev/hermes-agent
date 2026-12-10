"""``hermes kanban …`` — dispatch (``kanban_command``), task-verb handlers, ``run_slash`` for ``/kanban``.
DB work lives in ``kanban_db``; siblings: ``kanban_parser`` (argparse, re-exported ``build_parser``),
``kanban_output`` (text/--json), ``kanban_boards`` (``boards …``), ``kanban_ops`` (dispatch/daemon/
tail/watch/gc/repair).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shlex
import sqlite3
import sys
import time
from pathlib import Path
from typing import Optional

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_workspace as kbw
from hermes_cli import kanban_db_notify as kbn
from hermes_cli import kanban_swarm as ks
from hermes_cli import kanban_workflow
from hermes_cli.kanban_output import (
    _ATTACHMENT_FIELDS, _RUNS_RUN_FIELDS, _SHOW_RUN_FIELDS, _bulk_apply, _err,
    _fmt_counts, _fmt_task_line, _fmt_ts, _json_out, _obj_dict, _print_json,
    _task_to_dict,
)
from hermes_cli.kanban_boards import _dispatch_boards
from hermes_cli.kanban_ops import (
    _cmd_daemon, _kanban_config, _cmd_dispatch, _cmd_gc, _cmd_repair, _cmd_tail, _cmd_watch,
)
from hermes_cli.kanban_parser import build_parser


# --- Flag parsing helpers ---

def _none_profile(value: str) -> Optional[str]:
    """``none`` / ``-`` / ``null`` mean "unassign"."""
    return None if value.lower() in {"none", "-", "null"} else value


def _parse_metadata_flag(raw: Optional[str]) -> tuple[Optional[dict], int]:
    """Parse ``--metadata`` JSON; returns ``(dict|None, rc)`` with rc=2 on error."""
    if not raw:
        return None, 0
    try:
        metadata = json.loads(raw)
        if not isinstance(metadata, dict):
            raise ValueError("must be a JSON object")
    except (ValueError, json.JSONDecodeError) as exc:
        return None, _err(f"kanban: --metadata: {exc}", 2)
    return metadata, 0


def _run_state_kwargs(args: argparse.Namespace, cmd: str) -> tuple[Optional[dict[str, str]], int]:
    """``--state-type``/``--state-name`` must be given together: ``(kwargs, 0)`` or ``(None, 2)``."""
    st = getattr(args, "state_type", None)
    sn = getattr(args, "state_name", None)
    if (st is None) != (sn is None):
        return None, _err(f"kanban {cmd}: pass both --state-type and --state-name, or omit both", 2)
    return ({} if st is None else {"state_type": str(st), "state_name": str(sn)}), 0


def _parse_workspace_flag(value: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """``--workspace`` -> ``(kind, path|None)``: ``scratch``, ``worktree``, ``worktree:<p>``, ``dir:<p>``.
    Omitted -> ``(None, None)`` so ``create_task`` can tell "default" from an explicit scratch."""
    if not value:
        return (None, None)
    v = value.strip()
    if v in {"scratch", "worktree"}:
        return (v, None)
    for prefix, kind in (("dir:", "dir"), ("worktree:", "worktree")):
        if not v.startswith(prefix):
            continue
        path = v[len(prefix):].strip()
        if not path:
            raise argparse.ArgumentTypeError(f"--workspace {prefix} requires a path after the colon")
        return (kind, os.path.expanduser(path))
    raise argparse.ArgumentTypeError(f"unknown --workspace value {value!r}: use scratch, worktree, "
                                     "worktree:<path>, or dir:<path>")


def _parse_branch_flag(value: Optional[str]) -> Optional[str]:
    """Normalize an optional branch name from ``kanban create --branch``."""
    if value is None:
        return None
    branch = value.strip()
    if not branch:
        raise argparse.ArgumentTypeError("--branch requires a non-empty name")
    if branch.startswith("-"):
        raise argparse.ArgumentTypeError("--branch must not start with '-'")
    if any(ch.isspace() for ch in branch):
        raise argparse.ArgumentTypeError("--branch must not contain whitespace")
    return branch


def _check_dispatcher_presence(hermes_home: Optional[Path] = None) -> tuple[bool, str]:
    """``(running, message)`` for the "will anything dispatch this?" warning: True when a gateway is
    alive for this HERMES_HOME with ``kanban.dispatch_in_gateway`` on, else False + human guidance.
    Fails OPEN (probe/config errors -> ``(True, "")``) — a missed warning beats crying wolf.
    ``hermes_home`` scopes the probe to a profile dir (dashboard backend); CLI callers pass None.

    The dashboard plugin API passes it because the dashboard backend process can be running under a
    different HERMES_HOME than the profile the request targets, which otherwise produced a "no gateway is
    running" warning against a perfectly healthy profile gateway (#71211). CLI callers leave it ``None`` and
    keep the existing process-level behavior.
    """
    try:
        from gateway.status import resolve_gateway_liveness  # type: ignore

        # Same ladder as the dashboard status endpoints so PID-file-less / cross-container gateways
        # aren't misreported; use_cache=False because this one-shot probe must see the state now.
        liveness = resolve_gateway_liveness(profile_dir=hermes_home, use_cache=False)
    except Exception:
        return (True, "")  # can't probe — silent
    if liveness.probe_error:  # resolver swallows per-rung failures; "can't tell" != "no gateway"
        return (True, "")
    pid = liveness.pid
    # Even if the gateway is up, dispatch_in_gateway may be off (can't tell -> assume default).
    if pid and bool(_kanban_config().get("dispatch_in_gateway", True)):
        return (True, f"gateway pid={pid}, dispatch enabled")
    if pid:
        return (False, "Gateway is running but kanban.dispatch_in_gateway=false in "
                "config.yaml — the task will sit in 'ready' until you flip it "
                "back on and restart the gateway, OR run the legacy "
                "standalone daemon (`hermes kanban daemon --force`).")
    return (False, "No gateway is running — the task will sit in 'ready' until you "
            "start it. Run:\n    hermes gateway start\n"
            "The gateway hosts an embedded dispatcher (tick interval 60s by "
            "default); your task will be picked up on the next tick after "
            "the gateway comes up.")


# --- Command dispatch ---

def kanban_command(args: argparse.Namespace) -> int:
    """Entry point from ``hermes kanban …``; returns a shell-style exit code."""
    action = getattr(args, "kanban_action", None)
    if not action:
        parser = getattr(args, "_kanban_parser", None)
        if parser is not None:
            parser.print_help()
        else:
            print("usage: hermes kanban <action> [options]\n"
                  "Run 'hermes kanban --help' for the full list of actions.", file=sys.stderr)
        return 0

    # Fast-fail for UX only; the durable trust boundary is in kanban_db, since children can
    # import DB mutators directly.
    if _is_delegated_child_cli_mutation(args):
        return _err("kanban: delegate_task child contexts cannot mutate Kanban tasks via the CLI")

    # `boards …` manages board metadata and the current-board pointer itself, so it must ignore
    # the `--board` routing override (else `--board beta boards show` reports beta).
    if action == "boards":
        return _dispatch_boards(args)

    # `--board <slug>` pins HERMES_KANBAN_BOARD for the duration of this call so it inherits the
    # exact resolution the dispatcher uses for workers.
    board_override = getattr(args, "board", None)
    board_scope = contextlib.nullcontext()
    if board_override:
        try:
            normed = kb._normalize_board_slug(board_override)
        except ValueError as exc:
            return _err(f"kanban: {exc}", 2)
        if not normed:
            return _err("kanban: --board requires a slug", 2)
        # Boards other than 'default' must already exist — typoed slugs would otherwise silently
        # create an empty board.
        if normed != kb.DEFAULT_BOARD and not kb.board_exists(normed):
            return _err(f"kanban: board {normed!r} does not exist. "
                        f"Create it with `hermes kanban boards create {normed}`.")
        board_scope = kb.scoped_current_board(normed)

    with board_scope:
        # `repair` dispatches BEFORE auto-init: on a corrupt DB init_db() itself raises
        # KanbanDbCorruptError, which would turn every repair into "could not initialize database".
        if action == "repair":
            return _cmd_repair(args)
        # A TUI inspection or create --dry-run must never initialize or migrate the pinned board.
        if action in ("diagnostics", "diag") and getattr(args, "read_only", False):
            try:
                return _cmd_diagnostics(args)
            except (sqlite3.Error, ValueError, RuntimeError, PermissionError) as exc:
                return _err(f"kanban: could not read diagnostics: {exc}")
        if action == "capabilities":
            return _cmd_capabilities(args)
        if action == "create" and getattr(args, "dry_run", False):
            try:
                return int(_cmd_create(args) or 0)
            except (sqlite3.Error, ValueError, RuntimeError, PermissionError) as exc:
                return _err(f"kanban: could not preview creation: {exc}")
        # init_db is idempotent (one sqlite_master SELECT when tables exist) and prevents
        # "no such table: tasks" on first use from a fresh HERMES_HOME.
        try:
            kb.init_db()
        except Exception as exc:
            return _err(f"kanban: could not initialize database: {exc}")

        handler = _HANDLERS.get(action)
        if not handler:
            return _err(f"kanban: unknown action {action!r}", 2)
        try:
            return int(handler(args) or 0)
        except (ValueError, RuntimeError, PermissionError) as exc:
            return _err(f"kanban: {exc}")


# --- Handlers ---

def _profile_author() -> str:
    """Best-effort author name for an interactive CLI call."""
    from hermes_cli.profiles import current_profile_name
    return current_profile_name("user") or "user"


_DELEGATED_CHILD_DENIED_ACTIONS: frozenset[str] = frozenset({
    "init", "create", "swarm", "assign", "reclaim", "reassign", "link", "unlink",
    "claim", "comment", "attach", "attach-rm", "complete", "edit", "block",
    "schedule", "unblock", "promote", "archive", "dispatch", "daemon", "repair",
    "heartbeat", "notify-subscribe", "notify-unsubscribe", "specify", "decompose",
    "request-review", "request-changes", "reopen-review",
    "gc",
})

_DELEGATED_CHILD_DENIED_BOARD_ACTIONS: frozenset[str] = frozenset({
    "create", "new", "rm", "remove", "delete", "switch", "use", "rename",
    "set-default-workdir", "import",
})


def _is_delegated_child_cli_mutation(args: argparse.Namespace) -> bool:
    action = getattr(args, "kanban_action", None)
    if action == "boards":
        if (getattr(args, "boards_action", None) or "list") not in _DELEGATED_CHILD_DENIED_BOARD_ACTIONS:
            return False
    elif action not in _DELEGATED_CHILD_DENIED_ACTIONS:
        return False
    from agent.delegation_context import kanban_path_is_fenced

    return kanban_path_is_fenced(kb.kanban_home()) or kanban_path_is_fenced(kb.kanban_db_path())


def _joined_words(words) -> Optional[str]:
    """Free-text positional ``nargs="*"`` words -> stripped string, or None when absent."""
    return " ".join(words).strip() if words else None


def _stripped_or_none(value: Optional[str]) -> Optional[str]:
    """``None`` stays ``None``; otherwise strip, and treat the empty string as ``None``."""
    return None if value is None else (value.strip() or None)


def _ok_or_err(ok, fail: str, done: str) -> int:
    """Single-mutation handlers: print ``done`` (rc 0) or ``fail`` to stderr (rc 1)."""
    if not ok:
        return _err(fail)
    print(done)
    return 0


def _bulk_ids(args: argparse.Namespace) -> list[str]:
    """Positional ``task_id`` plus ``--ids`` extras (bulk verbs)."""
    return [args.task_id] + list(getattr(args, "ids", None) or [])


def _require_ids(args: argparse.Namespace) -> tuple[list[str], int]:
    """``args.task_ids`` -> ``(ids, 0)`` or ``([], 1)`` after printing the standard error."""
    ids = list(args.task_ids or [])
    if not ids:
        return ids, _err("at least one task_id is required")
    return ids, 0


def _parse_duration(val) -> Optional[int]:
    """``30s`` / ``5m`` / ``2h`` / ``1d`` or a raw integer → seconds; None for empty input;
    ValueError on malformed input."""
    if val is None or val == "":
        return None
    s = str(val).strip().lower()
    try:
        return int(s)  # bare integer → seconds
    except ValueError:
        pass
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    if not (s and s[-1] in units):
        raise ValueError(f"malformed duration {val!r} (expected 30s, 5m, 2h, 1d, or a number)")
    try:
        n = float(s[:-1])
    except ValueError as exc:
        raise ValueError(f"malformed duration {val!r}") from exc
    return int(n * units[s[-1]])


def _cmd_init(args: argparse.Namespace) -> int:
    path = kb.init_db()
    print(f"Kanban DB initialized at {path}")
    print()
    # Profiles on disk == assignees already addressable.
    try:
        profiles = kb.list_profiles_on_disk()
    except Exception:
        profiles = []
    if profiles:
        print(f"Discovered {len(profiles)} profile(s) on disk; any of these can be an --assignee:")
        for name in profiles:
            print(f"  {name}")
    else:
        print("No profiles found under ~/.hermes/profiles/.\n"
              "Create one with `hermes -p <name> setup` before assigning tasks.")
    print(
        "\nNext step: start the gateway so ready tasks actually get picked up.\n"
        "  hermes gateway start\n\n"
        "The gateway hosts an embedded dispatcher that ticks every 60 seconds\n"
        "by default (config: kanban.dispatch_interval_seconds). Without a\n"
        "running gateway, tasks stay in 'ready' forever."
    )
    return 0


def _cmd_heartbeat(args: argparse.Namespace) -> int:
    with kbc.connect_closing() as conn:
        ok = kbd.heartbeat_worker(conn, args.task_id, note=getattr(args, "note", None),
                                 expected_run_id=_worker_run_id_for(args.task_id))
    return _ok_or_err(ok, f"cannot heartbeat {args.task_id} (not running?)",
                      f"Heartbeat recorded for {args.task_id}")


def _cmd_assignees(args: argparse.Namespace) -> int:
    with kbc.connect_closing() as conn:
        data = kb.known_assignees(conn)
    if _json_out(args, data):
        return 0
    if not data:
        print("(no assignees — create a profile with `hermes -p <name> setup`)")
        return 0
    print(f"{'NAME':20s}  {'ON DISK':8s}  COUNTS")
    for entry in data:
        on_disk = "yes" if entry["on_disk"] else "no"
        print(f"{entry['name']:20s}  {on_disk:8s}  {_fmt_counts(entry['counts'] or {}, '(idle)')}")
    return 0


def _cmd_create(args: argparse.Namespace) -> int:
    from agent.delegation_context import is_dispatcher_owned_worker_context

    body = args.body
    body_file = getattr(args, "body_file", None)
    if body is not None and body_file is not None:
        return _err("kanban: --body and --body-file are mutually exclusive", 2)
    if body_file is not None:
        try:
            body = sys.stdin.read() if body_file == "-" else Path(body_file).read_text(encoding="utf-8-sig")
        except OSError as exc:
            return _err(f"kanban: --body-file: {exc}", 2)

    try:
        ws_kind, ws_path = _parse_workspace_flag(args.workspace)
        branch_name = _parse_branch_flag(getattr(args, "branch", None))
    except argparse.ArgumentTypeError as exc:
        return _err(f"kanban: {exc}", 2)
    if branch_name and ws_kind != "worktree":
        return _err("kanban: --branch is only valid with --workspace worktree", 2)
    try:
        max_runtime = _parse_duration(getattr(args, "max_runtime", None))
    except ValueError as exc:
        return _err(f"kanban: --max-runtime: {exc}", 2)
    max_retries = getattr(args, "max_retries", None)
    if max_retries is not None and max_retries < 1:
        return _err(f"kanban: --max-retries must be >= 1 (got {max_retries}); "
                    "use 1 to trip on the first failure.", 2)

    admission = getattr(args, "admission", None)
    dry_run = bool(getattr(args, "dry_run", False))
    expected_policy_digest = getattr(args, "expected_policy_digest", None)
    expected_status = getattr(args, "expected_status", None)
    want_json = bool(getattr(args, "json", False))

    if admission is not None or dry_run or expected_policy_digest is not None or expected_status is not None:
        from hermes_cli import kanban_queue_admission as kqa

        rc, receipt, task = kqa.execute_guarded_create(
            title=args.title,
            body=body,
            assignee=args.assignee,
            created_by=args.created_by or _profile_author(),
            workspace_kind=ws_kind,
            workspace_path=ws_path,
            branch_name=branch_name,
            project_id=getattr(args, "project", None),
            tenant=args.tenant,
            priority=args.priority,
            parents=tuple(args.parent or ()),
            triage=bool(getattr(args, "triage", False)),
            admission=admission,
            dry_run=dry_run,
            expected_policy_digest=expected_policy_digest,
            expected_status=expected_status,
            idempotency_key=getattr(args, "idempotency_key", None),
            max_runtime_seconds=max_runtime,
            skills=getattr(args, "skills", None) or None,
            max_retries=max_retries,
            model_override=getattr(args, "model_override", None),
            provider_override=getattr(args, "provider_override", None),
            goal_mode=bool(getattr(args, "goal_mode", False)),
            goal_max_turns=getattr(args, "goal_max_turns", None),
            completion_contract=getattr(args, "completion_contract", None),
            initial_status=getattr(args, "initial_status", "running"),
            creator_task_id=(os.environ.get("HERMES_KANBAN_TASK")
                             if is_dispatcher_owned_worker_context() else None),
        )
        if want_json:
            if task is not None:
                receipt.setdefault("extra", {})["task"] = _task_to_dict(task)
            _print_json(receipt)
            return rc
        if rc != 0:
            print(f"kanban create: {receipt['message']}", file=sys.stderr)
            return rc
        if dry_run:
            extra = receipt.get("extra") or {}
            policy = extra.get("policy") or {}
            owner = policy.get("effective_owner") or "-"
            print(f"{receipt['message']} (dry-run, owner={owner})")
            return 0
        assert task is not None
        tag = " (idempotent replay)" if (receipt.get("extra") or {}).get("idempotent_replay") else ""
        print(f"Created {task.id}  ({task.status}, assignee={task.assignee or '-'}){tag}")
        if task.status == "ready" and task.assignee:
            running, message = _check_dispatcher_presence()
            if not running and message:
                print(f"\n⚠  {message}", file=sys.stderr)
        return 0

    with kbc.connect_closing() as conn:
        task_id = kb.create_task(
            conn, title=args.title, body=body, assignee=args.assignee,
            created_by=args.created_by or _profile_author(),
            workspace_kind=ws_kind, workspace_path=ws_path, branch_name=branch_name,
            project_id=getattr(args, "project", None), tenant=args.tenant, priority=args.priority,
            parents=tuple(args.parent or ()), triage=bool(getattr(args, "triage", False)),
            idempotency_key=getattr(args, "idempotency_key", None),
            max_runtime_seconds=max_runtime, skills=getattr(args, "skills", None) or None,
            max_retries=max_retries, model_override=getattr(args, "model_override", None),
            provider_override=getattr(args, "provider_override", None),
            goal_mode=bool(getattr(args, "goal_mode", False)),
            goal_max_turns=getattr(args, "goal_max_turns", None),
            completion_contract=getattr(args, "completion_contract", None),
            initial_status=getattr(args, "initial_status", "running"),
            creator_task_id=(os.environ.get("HERMES_KANBAN_TASK")
                             if is_dispatcher_owned_worker_context() else None),
        )
        task = kb.get_task(conn, task_id)
    if getattr(args, "json", False):
        _print_json(_task_to_dict(task))
    else:
        print(f"Created {task_id}  ({task.status}, assignee={task.assignee or '-'})")
        # Warn only for ready+assigned tasks that would sit without a dispatcher (triage/todo idle
        # by design, unassigned can't dispatch); skipped under --json so stdout stays parseable.
        if task.status == "ready" and task.assignee:
            running, message = _check_dispatcher_presence()
            if not running and message:
                print(f"\n⚠  {message}", file=sys.stderr)
    return 0


def _cmd_swarm(args: argparse.Namespace) -> int:
    try:
        workers = [ks.parse_worker_arg(raw) for raw in (args.worker or [])]
    except ValueError as exc:
        return _err(f"kanban swarm: {exc}", 2)
    if not workers:
        return _err("kanban swarm: at least one --worker is required", 2)
    with kbc.connect_closing() as conn:
        created = ks.create_swarm(
            conn, goal=args.goal, workers=workers, verifier_assignee=args.verifier,
            synthesizer_assignee=args.synthesizer, tenant=args.tenant,
            created_by=args.created_by or _profile_author(), priority=args.priority,
            idempotency_key=getattr(args, "idempotency_key", None),
        )
    if getattr(args, "json", False):
        _print_json(created.as_dict())
    else:
        print(f"Swarm root: {created.root_id}\n"
              "Workers: " + ", ".join(created.worker_ids) + "\n"
              f"Verifier: {created.verifier_id}\n"
              f"Synthesizer: {created.synthesizer_id}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    assignee = args.assignee
    if args.mine and not assignee:
        assignee = _profile_author()
    with kbc.connect_closing() as conn:
        # Cheap mini-dispatch so list reflects dependencies cleared since the last tick.
        kb.recompute_ready(conn)
        tasks = kb.list_tasks(
            conn, assignee=assignee, status=args.status, tenant=args.tenant, session_id=args.session,
            include_archived=args.archived, order_by=getattr(args, "sort", None),
            workflow_template_id=args.workflow_template_id, current_step_key=args.current_step_key,
        )
    if _json_out(args, [_task_to_dict(t) for t in tasks]):
        return 0
    # Passive discoverability: only multi-board users see which board this is.
    try:
        all_boards = kb.list_boards(include_archived=False)
    except Exception:
        all_boards = []
    if len(all_boards) > 1:
        other_count = len(all_boards) - 1
        print(f"Board: {kb.get_current_board()} ({other_count} other board{'s' if other_count != 1 else ''} — "
              f"`hermes kanban boards list`)\n")
    if not tasks:
        print("(no matching tasks)")
        return 0
    for t in tasks:
        print(_fmt_task_line(t))
    return 0


def _print_diagnostics(diags, indent: str, *, with_kind: bool) -> None:
    """Shared human rendering for ``show`` and ``diagnostics`` (suggested actions only)."""
    sev_marker = {"warning": "⚠", "error": "!!", "critical": "!!!"}
    for d in diags:
        head = f"{d.kind}: {d.title}" if with_kind else d.title
        print(f"{indent}{sev_marker.get(d.severity, '?')} [{d.severity}] {head}")
        if d.data:
            bits = [f"{k}={','.join(str(x) for x in v)}" if isinstance(v, list) else f"{k}={v}"
                    for k, v in d.data.items()]
            if bits:
                print(f"{indent}   data: {' | '.join(bits)}")
        for a in d.actions:
            if a.suggested:
                print(f"{indent}   → {a.label}")


def _print_section(title: str, lines) -> None:
    """Blank line, ``title``, then each line (``show`` body sections)."""
    print()
    print(title)
    for line in lines:
        print(line)


def _cmd_show(args: argparse.Namespace) -> int:
    rsk, rc = _run_state_kwargs(args, "show")
    if rc:
        return rc
    graph = None
    want_json = getattr(args, "json", False)
    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, args.task_id)
        if not task:
            return _err(f"no such task: {args.task_id}")
        comments = kb.list_comments(conn, args.task_id)
        events = kb.list_events(conn, args.task_id)
        parents = kb.parent_ids(conn, args.task_id)
        children = kb.child_ids(conn, args.task_id)
        runs = kb.list_runs(conn, args.task_id, **rsk)
        # Workers hand off via task_runs.summary; tasks.result stays NULL unless set.
        latest_summary = kb.latest_summary(conn, args.task_id)
        if not want_json:
            graph = kb.task_graph_context(conn, task.id)

    if want_json:
        from hermes_cli import kanban_preconditions as kp

        with kbc.connect_closing() as conn:
            snap = kp.task_state_snapshot(conn, task.id)
        _print_json({
            "task": _task_to_dict(task), "latest_summary": latest_summary, "parents": parents, "children": children,
            "comments": [_obj_dict(c, ("author", "body", "created_at")) for c in comments],
            "events": [_obj_dict(e, ("kind", "payload", "created_at", "run_id")) for e in events],
            "runs": [_obj_dict(r, _SHOW_RUN_FIELDS) for r in runs],
            "revision": snap["revision"] if snap else None,
            "snapshot": snap,
        })
        return 0

    def field(label: str, value) -> None:
        print(f"  {label + ':':<11}{value}")

    print(f"Task {task.id}: {task.title}")
    field("status", task.status)
    field("assignee", task.assignee or "-")
    if task.tenant:
        field("tenant", task.tenant)
    field("workspace", f"{task.workspace_kind}" + (f" @ {task.workspace_path}" if task.workspace_path else ""))
    if task.branch_name:
        field("branch", task.branch_name)
    if task.skills:
        field("skills", ", ".join(task.skills))
    if task.model_override:
        _prov = f" (provider: {task.provider_override})" if task.provider_override else ""
        field("model", f"{task.model_override}{_prov}")
    # Effective retry threshold (task > config > default) explains auto-blocks.
    if task.max_retries is not None:
        print(f"  max-retries: {task.max_retries} (task)")
    else:
        cfg_val = _kanban_config().get("failure_limit")
        if cfg_val is not None and int(cfg_val) != kb.DEFAULT_FAILURE_LIMIT:
            print(f"  max-retries: {int(cfg_val)} (config kanban.failure_limit)")
        else:
            print(f"  max-retries: {kb.DEFAULT_FAILURE_LIMIT} (default)")
    field("created", f"{_fmt_ts(task.created_at)} by {task.created_by or '-'}")

    # Diagnostics up top so CLI users see distress signals before scrolling.
    from hermes_cli import kanban_diagnostics as kd
    diags = kd.compute_task_diagnostics(task, events, runs, graph=graph)
    if diags:
        print(f"\n  Diagnostics ({len(diags)}):")
        _print_diagnostics(diags, "    ", with_kind=False)
    if task.started_at:
        field("started", _fmt_ts(task.started_at))
    if task.completed_at:
        field("completed", _fmt_ts(task.completed_at))
    if parents:
        field("parents", ", ".join(parents))
    if children:
        field("children", ", ".join(children))
    if task.body:
        _print_section("Body:", [task.body])
    if task.result:
        _print_section("Result:", [task.result])
    elif latest_summary:
        _print_section("Latest summary:", [latest_summary])
    if comments:
        _print_section(f"Comments ({len(comments)}):",
                       (f"  [{_fmt_ts(c.created_at)}] {c.author}: {c.body}" for c in comments))
    if events:
        _print_section(f"Events ({len(events)}):", (
            f"  [{_fmt_ts(e.created_at)}]{f' [run {e.run_id}]' if e.run_id else ''} {e.kind}"
            f"{f' {e.payload}' if e.payload else ''}" for e in events[-20:]))
    if runs:
        print()
        print(f"Runs ({len(runs)}):")
        for r in runs:
            # Clamp to 0 so NTP backward-jumps don't print negative seconds.
            elapsed = max(0, r.ended_at - r.started_at) if r.ended_at else None
            el = f"{elapsed}s" if elapsed is not None else "active"
            outcome = r.outcome or r.status or "active"
            print(f"  #{r.id:<3} {outcome:<12} @{r.profile or '-'}  {el}  {_fmt_ts(r.started_at)}")
            if r.summary:
                print(f"        → {r.summary.splitlines()[0][:160]}")
            if r.error:
                print(f"        ! {r.error.splitlines()[0][:160]}")
    return 0


def _parse_preconditions_or_err(args: argparse.Namespace, action: str, task_id: Optional[str]):
    """Return ``(preconditions_or_None, rc_or_None)``; emits JSON or stderr on invalid flags."""
    from hermes_cli import kanban_preconditions as kp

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
    except Exception:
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
    from hermes_cli import kanban_preconditions as kp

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
    from hermes_cli import kanban_preconditions as kp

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


def _cmd_capabilities(args: argparse.Namespace) -> int:
    from hermes_cli import kanban_preconditions as kp

    caps = kp.operator_capabilities()
    if _json_out(args, caps):
        return 0
    print(f"Contract: {caps['contract']} (revision: {caps['revision_algorithm']})")
    print(f"Precondition flags: {', '.join(caps['precondition_flags'])}")
    print("Operations:")
    for name, info in caps["operations"].items():
        status = "supported+guarded" if (info["supported"] and info["guarded"]) else "UNSUPPORTED"
        notes = []
        if info.get("atomic_comment"):
            notes.append("atomic-comment")
        if info.get("worker_signal_separated"):
            notes.append("worker-signal-separated")
        if info.get("reason"):
            notes.append(info["reason"])
        suffix = f" ({'; '.join(notes)})" if notes else ""
        print(f"  {name:22s} {status}{suffix}")
    return 0


def _cmd_assign(args: argparse.Namespace) -> int:
    profile = _none_profile(args.profile)
    return _run_single_guarded(
        args,
        "assign",
        args.task_id,
        lambda conn, pre: kb.assign_task(conn, args.task_id, profile, preconditions=pre),
        ok_msg_fn=lambda _conn, _res: f"Assigned {args.task_id} to {profile or '(unassigned)'}",
        fail_msg_fn=lambda _conn: f"no such task: {args.task_id}",
        fail_code="not_found",
    )


def _cmd_set_model(args: argparse.Namespace) -> int:
    model = args.model
    if model is not None and model.lower() in {"none", "-", "null", ""}:
        model = None
    provider = getattr(args, "provider", None)

    def _ok_msg(_conn, _res) -> str:
        if model:
            label = f"{provider}:{model}" if provider else model
            return f"Set model override on {args.task_id}: {label} (applies on next dispatch)"
        return f"Cleared model override on {args.task_id} (worker uses its profile default)"

    return _run_single_guarded(
        args,
        "set-model",
        args.task_id,
        lambda conn, pre: kb.set_model_override(conn, args.task_id, model, provider=provider, preconditions=pre),
        ok_msg_fn=_ok_msg,
        fail_msg_fn=lambda _conn: f"no such task: {args.task_id}",
        fail_code="not_found",
    )


def _cmd_reclaim(args: argparse.Namespace) -> int:
    reason = getattr(args, "reason", None)
    return _run_single_guarded(
        args,
        "reclaim",
        args.task_id,
        lambda conn, pre: kb.reclaim_task(conn, args.task_id, reason=reason, preconditions=pre),
        ok_msg_fn=lambda _conn, _res: f"Reclaimed {args.task_id}",
        fail_msg_fn=lambda _conn: f"cannot reclaim {args.task_id} (not running or unknown id)",
        capture_worker_signal=True,
    )


def _cmd_reassign(args: argparse.Namespace) -> int:
    profile = _none_profile(args.profile)
    reclaim = bool(getattr(args, "reclaim", False))
    reason = getattr(args, "reason", None)
    return _run_single_guarded(
        args,
        "reassign",
        args.task_id,
        lambda conn, pre: kb.reassign_task(
            conn, args.task_id, profile, reclaim_first=reclaim, reason=reason, preconditions=pre,
        ),
        ok_msg_fn=lambda _conn, _res: (
            f"Reassigned {args.task_id} to {profile or '(unassigned)'}" + (" (claim reclaimed)" if reclaim else "")
        ),
        fail_msg_fn=lambda _conn: (
            f"cannot reassign {args.task_id} (unknown id, or still running — pass --reclaim to release first)"
        ),
        capture_worker_signal=reclaim,
    )


def _rows_by_task(conn, table: str, ids: list[str]) -> dict[str, list]:
    """``{task_id: [rows ordered by id]}`` for every id (empty list when none)."""
    by = {i: [] for i in ids}
    placeholders = ",".join(["?"] * len(ids))
    for row in conn.execute(f"SELECT * FROM {table} WHERE task_id IN ({placeholders}) ORDER BY id", tuple(ids)):
        by.setdefault(row["task_id"], []).append(row)
    return by


def _cmd_diagnostics(args: argparse.Namespace) -> int:
    """List active diagnostics on the board via the same rule engine the dashboard uses."""
    from hermes_cli import kanban_diagnostics as kd
    # Honour kanban.default_assignee as the fallback for unassigned ready tasks (#27145),
    # kanban.max_in_progress as the global concurrency cap (#33488), kanban.max_in_progress_per_profile as
    # the per-profile cap (#21582), and kanban.max_spawn as the per-tick spawn limit (#28805). Same
    # semantics as the gateway dispatch path so behavior matches whether the user runs the CLI directly or
    # relies on the gateway-embedded dispatcher.
    from hermes_cli.config import load_config

    diag_config = kd.config_from_runtime_config(load_config())

    if getattr(args, "read_only", False):
        from sqlite_support import read_only_db_uri

        connection = sqlite3.connect(read_only_db_uri(kb.kanban_db_path()), uri=True, timeout=0.25)
        connection.row_factory = sqlite3.Row
        connection.text_factory = kb._lossy_text
        connection_scope = contextlib.closing(connection)
    else:
        connection_scope = kbc.connect_closing()
    with connection_scope as conn:
        if getattr(args, "read_only", False):
            conn.execute("BEGIN")  # Keep the task, history, and dependency graph in one snapshot.
        # Either one-task mode or fleet mode.
        if getattr(args, "task", None):
            task = kb.get_task(conn, args.task)
            if task is None:
                return _err(f"no such task: {args.task}")
            diags_by_task = {args.task: kd.compute_task_diagnostics(
                task, kb.list_events(conn, args.task), kb.list_runs(conn, args.task),
                graph=kb.task_graph_context(conn, args.task), config=diag_config)}
        else:
            # Fleet mode: pull all non-archived tasks + their events/runs.
            rows = list(conn.execute("SELECT * FROM tasks WHERE status != 'archived'").fetchall())
            ids = [r["id"] for r in rows]
            diags_by_task = {}
            if ids:
                ev_by = _rows_by_task(conn, "task_events", ids)
                run_by = _rows_by_task(conn, "task_runs", ids)
                graph_by = kb.task_graph_contexts(conn, ids)
                for r in rows:
                    tid = r["id"]
                    dl = kd.compute_task_diagnostics(r, ev_by.get(tid, []), run_by.get(tid, []),
                                                     graph=graph_by.get(tid), config=diag_config)
                    if dl:
                        diags_by_task[tid] = dl

        sev = getattr(args, "severity", None)
        if sev:
            floor = kd.SEVERITY_ORDER.index(sev)
            diags_by_task = {tid: kept for tid, dl in diags_by_task.items()
                             if (kept := [d for d in dl if kd.SEVERITY_ORDER.index(d.severity) >= floor])}

        # Map task_id → title/status/assignee for the table output.
        meta: dict[str, dict] = {}
        if diags_by_task:
            placeholders = ",".join(["?"] * len(diags_by_task))
            for r in conn.execute(f"SELECT id, title, status, assignee FROM tasks WHERE id IN ({placeholders})",
                                  tuple(diags_by_task.keys())):
                meta[r["id"]] = {k: r[k] for k in ("title", "status", "assignee")}

    # What this home believes it may claim on a shared board (#113620).
    allowlist = kbd.dispatch_profile_allowlist_summary()

    if getattr(args, "json", False):
        # Per-task rows unchanged; the home-scope allowlist rides as a trailing row
        # (task_id null) so existing `payload[0]["diagnostics"]` consumers keep working.
        _print_json([{"task_id": tid, **meta.get(tid, {}), "diagnostics": [d.to_dict() for d in dl]}
                     for tid, dl in diags_by_task.items()]
                    + [{"task_id": None, "dispatch_profiles": allowlist, "diagnostics": []}])
        return 0

    print(f"kanban.dispatch_profiles: {allowlist}")
    if not diags_by_task:
        print("No active diagnostics on this board.")
        return 0

    total = sum(len(dl) for dl in diags_by_task.values())
    print(f"{total} active diagnostic(s) across {len(diags_by_task)} task(s):\n")
    for tid, dl in diags_by_task.items():
        m = meta.get(tid, {})
        print(f"  {tid}  {m.get('status') or '?':8s}  @{m.get('assignee') or '(unassigned)':18s}  "
              f"{m.get('title') or '(untitled)'}")
        _print_diagnostics(dl, "    ", with_kind=True)
        print()
    return 0


def _cmd_link(args: argparse.Namespace) -> int:
    # A worker linking its own running card (dependency-block handoff) proves
    # ownership with its run id; linking a foreign task never needs one.
    expected_child_run_id = (
        _worker_run_id_for(args.child_id)
        if args.child_id == os.environ.get("HERMES_KANBAN_TASK") else None)

    def _ok_msg(_conn, res) -> str:
        msg = f"Linked {args.parent_id} -> {args.child_id}"
        if res.get("gated"):
            msg += (
                f"\nNote: {args.child_id} was ready and is now todo — parent "
                f"{args.parent_id} is not done yet. The ready -> running claim "
                f"re-checks parents, so the child only runs after the parent "
                f"completes; use `hermes kanban unlink {args.parent_id} {args.child_id}` "
                f"to run it now."
            )
        return msg

    return _run_single_guarded(
        args,
        "link",
        args.child_id,
        lambda conn, pre: {"gated": kb.link_tasks(
            conn, args.parent_id, args.child_id,
            expected_child_run_id=expected_child_run_id, preconditions=pre,
        )},
        ok_msg_fn=_ok_msg,
        fail_msg_fn=lambda _conn: f"cannot link {args.parent_id} -> {args.child_id}",
        reraise_unguarded_errors=True,
        extra_fn=lambda _conn, res: {"parent_id": args.parent_id, "child_id": args.child_id, "gated": bool(res.get("gated"))},
    )


def _cmd_unlink(args: argparse.Namespace) -> int:
    return _run_single_guarded(
        args,
        "unlink",
        args.child_id,
        lambda conn, pre: kb.unlink_tasks(conn, args.parent_id, args.child_id, preconditions=pre),
        ok_msg_fn=lambda _conn, _res: f"Unlinked {args.parent_id} -> {args.child_id}",
        fail_msg_fn=lambda _conn: f"No such link: {args.parent_id} -> {args.child_id}",
        extra_fn=lambda _conn, _res: {"parent_id": args.parent_id, "child_id": args.child_id},
    )


def _cmd_claim(args: argparse.Namespace) -> int:
    with kbc.connect_closing() as conn:
        task = kb.claim_task(conn, args.task_id, ttl_seconds=args.ttl)
        if task is None:
            existing = kb.get_task(conn, args.task_id)
            if existing is None:
                return _err(f"no such task: {args.task_id}")
            return _err(f"cannot claim {args.task_id}: status={existing.status} "
                        f"lock={existing.claim_lock or '(none)'}")
        workspace = kbw.resolve_workspace(task)
        kbw.set_workspace_path(conn, task.id, str(workspace))
    print(f"Claimed {task.id}\nWorkspace: {workspace}")
    return 0


def _cmd_comment(args: argparse.Namespace) -> int:
    body = " ".join(args.text).strip()
    if args.max_len is not None:
        if args.max_len < 1:
            return _err("kanban: --max-len must be positive", 2)
        if len(body) > args.max_len:
            suffix = f"\n\n[trimmed to {args.max_len} chars by --max-len]"
            body = body[: max(0, args.max_len - len(suffix))].rstrip() + suffix
    author = args.author or _profile_author()
    return _run_single_guarded(
        args,
        "comment",
        args.task_id,
        lambda conn, pre: kb.add_comment(conn, args.task_id, author, body, preconditions=pre),
        ok_msg_fn=lambda _conn, _res: f"Comment added to {args.task_id}",
        fail_msg_fn=lambda _conn: f"cannot add comment to {args.task_id}",
        comment_written=True,
        extra_fn=lambda _conn, cid: {"comment_id": cid},
    )


def _cmd_attach(args: argparse.Namespace) -> int:
    """Attach a local file via the shared ``store_attachment_bytes`` path (same 25 MB cap and name
    sanitisation as the dashboard upload and agent tool)."""
    import mimetypes
    _worker_run_id_for(args.task_id)

    src = Path(args.path).expanduser()
    if not src.is_file():
        if getattr(args, "json", False):
            from hermes_cli import kanban_preconditions as kp

            _print_json(kp.make_receipt(
                ok=False,
                outcome="invalid_argument",
                action="attach",
                board=kb.get_current_board(),
                task_id=args.task_id,
                conflict_code="file_not_found",
                message=f"kanban: no such file: {src}",
                db_committed=False,
                comment_written=False,
            ))
            return 1
        return _err(f"kanban: no such file: {src}")
    data = src.read_bytes()
    name = args.name or src.name
    content_type = args.content_type or mimetypes.guess_type(name)[0]
    uploaded_by = args.author or _profile_author()
    return _run_single_guarded(
        args,
        "attach",
        args.task_id,
        lambda conn, pre: kb.store_attachment_bytes(
            conn, args.task_id, name, data, content_type=content_type,
            uploaded_by=uploaded_by, preconditions=pre,
        ),
        ok_msg_fn=lambda _conn, att_id: f"Attached {name} to {args.task_id} (attachment {att_id}, {len(data)} bytes)",
        fail_msg_fn=lambda _conn: f"cannot attach {name} to {args.task_id}",
        extra_fn=lambda _conn, att_id: {"attachment_id": att_id, "filename": name, "bytes": len(data)},
    )


def _cmd_attachments(args: argparse.Namespace) -> int:
    with kbc.connect_closing() as conn:
        if kb.get_task(conn, args.task_id) is None:
            return _err(f"no such task: {args.task_id}")
        atts = kb.list_attachments(conn, args.task_id)
    if _json_out(args, [_obj_dict(a, _ATTACHMENT_FIELDS) for a in atts], ascii=True):
        return 0
    if not atts:
        print(f"No attachments on {args.task_id}")
        return 0
    print(f"Attachments on {args.task_id}:")
    for a in atts:
        ct = a.content_type or "-"
        print(f"  [{a.id}] {a.filename}  ({a.size} bytes, {ct}, by {a.uploaded_by or '-'})")
        print(f"        {a.stored_path}")
    return 0


def _cmd_attach_rm(args: argparse.Namespace) -> int:
    from hermes_cli import kanban_preconditions as kp

    pre, rc = _parse_preconditions_or_err(args, "attach-rm", None)
    if rc is not None:
        return rc
    want_json = bool(getattr(args, "json", False))
    with kbc.connect_closing() as conn:
        att_row = conn.execute(
            "SELECT task_id FROM task_attachments WHERE id = ?", (args.attachment_id,)
        ).fetchone()
        tid = str(att_row["task_id"]) if att_row else None
        before = kp.task_state_snapshot(conn, tid) if (want_json and tid) else None
        try:
            removed = kb.delete_attachment(conn, args.attachment_id, preconditions=pre)
        except kp.PreconditionError as exc:
            if want_json:
                _print_json(kp.make_receipt(
                    ok=False,
                    outcome=("not_found" if exc.code == "not_found" else "conflict"),
                    action="attach-rm",
                    board=kb.get_current_board(),
                    task_id=tid,
                    conflict_code=exc.code,
                    message=exc.message,
                    before=exc.snapshot,
                    after=exc.snapshot,
                    db_committed=False,
                    comment_written=False,
                    extra={"attachment_id": args.attachment_id, "expected": exc.expected, "actual": exc.actual},
                ))
            else:
                _err(f"kanban attach-rm: {exc.message}")
            return 1
        if removed is None:
            msg = f"no such attachment: {args.attachment_id}"
            if want_json:
                _print_json(kp.make_receipt(
                    ok=False,
                    outcome="not_found",
                    action="attach-rm",
                    board=kb.get_current_board(),
                    task_id=tid,
                    conflict_code="not_found",
                    message=msg,
                    before=before,
                    after=before,
                    db_committed=False,
                    comment_written=False,
                    extra={"attachment_id": args.attachment_id},
                ))
            else:
                _err(msg)
            return 1
        msg = f"Deleted attachment {args.attachment_id} ({removed.filename}) from {removed.task_id}"
        if want_json:
            after = kp.task_state_snapshot(conn, removed.task_id)
            _print_json(kp.make_receipt(
                ok=True,
                outcome="applied",
                action="attach-rm",
                board=kb.get_current_board(),
                task_id=removed.task_id,
                message=msg,
                before=before,
                after=after,
                db_committed=True,
                comment_written=False,
                extra={"attachment_id": args.attachment_id, "filename": removed.filename},
            ))
        else:
            print(msg)
    return 0


def _worker_run_id_for(task_id: str) -> Optional[int]:
    env_tid = os.environ.get("HERMES_KANBAN_TASK")
    if env_tid and env_tid != task_id:
        raise ValueError(f"worker is scoped to task {env_tid}; refusing to mutate {task_id}")
    raw = os.environ.get("HERMES_KANBAN_RUN_ID")
    if os.environ.get("HERMES_KANBAN_TASK") != task_id or not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _goal_mode_handoff_rejection(task: Optional[kb.Task], evidence: str):
    """Goal judge for every terminal worker handoff (including review).

    Returns ``(verdict, reason_or_None)``: ``"done"`` allows; ``"blocked"`` = judge ruled the goal
    unachievable; ``"continue"``/``"wait"`` reject with the judge's reason. Judge failures allow
    the handoff (logged).

    See #100954.
    ``{"done", None}`` means the judge allows the handoff; anything else is a rejection whose verdict
    disambiguates the guidance the caller gives the worker (``continue`` = not done yet, ``blocked`` =
    judged unachievable — see #100954).
    """
    if task is None or not task.goal_mode:
        return ("done", None)
    try:
        from agent.auxiliary_client import get_text_auxiliary_client

        client, model = get_text_auxiliary_client("goal_judge")
    except Exception:
        client, model = None, None
    if client is None or not model:
        return ("done", None)

    from hermes_cli.goals import judge_goal

    verdict, reason, transport_failed = "done", "", False
    try:
        # Headless handoff checks run outside any agent turn: bind the per-task relay-affinity
        # scope (mirrors kanban_specify) so the relay does not reject the judge call (#113669).
        from agent.portal_tags import get_affinity_scope, reset_affinity_scope, set_affinity_scope
        affinity_token = None if get_affinity_scope() else set_affinity_scope(f"kanban:{task.id}")
        try:
            verdict, reason, _, _, transport_failed = judge_goal(
                goal=f"{task.title}\n\n{task.body or ''}".strip(),
                last_response=evidence.strip())
        finally:
            if affinity_token is not None:
                reset_affinity_scope(affinity_token)
    except Exception as judge_exc:
        import logging as _logging

        _logging.getLogger(__name__).warning("goal judge check failed, allowing lifecycle handoff: %s",
                                             judge_exc, exc_info=True)
    if transport_failed:
        # ``judge_goal`` fails open to ``continue`` on transport errors (relay 400, auth, timeout);
        # an unreachable judge is not a human "not done" and must not reject the handoff (#83610).
        import logging as _logging

        _logging.getLogger(__name__).warning("goal judge unreachable (%s), allowing lifecycle handoff", reason)
        return ("done", None)
    return (verdict, None if verdict == "done" else reason)


def _goal_gate_error(conn, tid: str, evidence: str, handoff: str, blocked_hint: str,
                     continue_hint: str) -> Optional[str]:
    """Goal-mode judge gate shared by ``complete`` / ``request-review`` (mirrors tools/kanban_tools.py);
    applied to every terminal handoff so request-review can't bypass it. Returns the error line, or
    None to allow."""
    verdict, rejection = _goal_mode_handoff_rejection(kb.get_task(conn, tid), evidence)
    if verdict == "blocked":
        return (f"kanban: goal {handoff} of {tid} rejected: judge ruled "
                f"the goal unachievable — {rejection}. {blocked_hint}")
    if rejection is not None:
        return f"kanban: goal {handoff} of {tid} rejected by judge: {rejection}. {continue_hint}"
    return None


def _cmd_complete(args: argparse.Namespace) -> int:
    """Mark one or more tasks done. Supports a single id or a list."""
    ids, rc = _require_ids(args)
    if rc:
        return rc
    summary = getattr(args, "summary", None)
    raw_meta = getattr(args, "metadata", None)
    # Handoff fields are per-run; refuse to copy them across N runs.
    if len(ids) > 1 and (summary or raw_meta):
        return _err("kanban: --summary / --metadata are per-task and can't be used "
                    "with multiple ids (would apply the same handoff to every task). "
                    "Complete tasks one at a time, or drop the flags for the bulk close.", 2)
    metadata, rc = _parse_metadata_flag(raw_meta)
    if rc:
        return rc

    fail_msg: dict[str, str] = {}

    def _per_id(conn, tid: str, pre) -> bool:
        gate_err = _goal_gate_error(
            conn, tid, (summary or args.result or "").strip(), "completion",
            "Re-scope with kanban edit, or record the block with kanban block instead of completing.",
            "Provide evidence matching the task's acceptance criteria.")
        if gate_err:
            fail_msg[tid] = gate_err
            return False
        fail_msg[tid] = f"cannot complete {tid} (unknown id or terminal state)"
        done = kb.complete_task(
            conn, tid, result=args.result, summary=summary, metadata=metadata,
            expected_run_id=_worker_run_id_for(tid),
            force=bool(getattr(args, "force", False)),
            preconditions=pre,
        )
        if not done:
            blockers = kb.unsatisfied_parents(conn, tid)
            if blockers:
                detail = ", ".join(f"{pid} ({status})" for pid, status in blockers)
                fail_msg[tid] = (f"cannot complete {tid}: unsatisfied parent dependencies: {detail}; "
                                 f"complete the parents first, or `hermes kanban unlink <parent> {tid}`.")
        return done

    def _fail_msg(_conn, tid: str, exc) -> str:
        if isinstance(exc, kb.LiveClaimError):
            return (f"cannot complete {tid}: a live worker is running it. Wait for the "
                    f"worker, `hermes kanban reclaim {tid}` to release it, or re-run with "
                    f"--force to close its run and complete anyway.")
        if isinstance(exc, kb.EmptyCompletionError):
            return (f"cannot complete {tid}: {exc}. Pass --result/--summary "
                    f"describing what was done (an empty completion is not evidence).")
        if exc is not None:
            return f"cannot complete {tid}: {exc}"
        return fail_msg.get(tid, f"cannot complete {tid} (unknown id or terminal state)")

    return _run_bulk_guarded(
        args,
        "complete",
        ids,
        _per_id,
        ok_msg_fn=lambda _conn, tid: f"Completed {tid}",
        fail_msg_fn=_fail_msg,
    )


def _cmd_edit(args: argparse.Namespace) -> int:
    result = getattr(args, "result", None)
    raw_metadata = getattr(args, "metadata", None)
    summary = getattr(args, "summary", None)
    title = getattr(args, "title", None)
    body = getattr(args, "body", None)
    priority = getattr(args, "priority", None)
    if result is None and (summary is not None or raw_metadata is not None):
        return _err("kanban edit: --summary and --metadata require --result", 2)
    if all(value is None for value in (title, body, priority, result)):
        return _err("kanban edit: provide --title, --body, --priority, or --result", 2)
    metadata, rc = _parse_metadata_flag(raw_metadata)
    if rc:
        return rc
    return _run_single_guarded(
        args,
        "edit",
        args.task_id,
        lambda conn, pre: kb.edit_task(
            conn, args.task_id, title=title, body=body, priority=priority,
            result=result, summary=summary, metadata=metadata, preconditions=pre,
        ),
        ok_msg_fn=lambda _conn, _res: f"Edited {args.task_id}",
        fail_msg_fn=lambda _conn: (
            f"cannot edit {args.task_id} (unknown id, or --result used on a task that is not done)"
        ),
    )


def _commented(conn, reason: Optional[str], author, prefix: str, op):
    """Wrap a per-task ``op`` so a ``reason`` is first recorded as a ``PREFIX: reason`` comment."""
    def run(tid):
        if reason:
            kb.add_comment(conn, tid, author, f"{prefix}: {reason}")
        return op(tid)
    return run


def _cmd_block(args: argparse.Namespace) -> int:
    reason = _joined_words(args.reason)
    kind = getattr(args, "kind", None)
    author = _profile_author()
    ids = _bulk_ids(args)
    suffix = f": {reason}" if reason else ""
    comment_body = f"BLOCKED: {reason}" if reason else None

    def ok_msg(conn, tid: str) -> str:
        # Report where it landed: dependency blocks -> todo, tripped unblock-loop breaker -> triage.
        landed = kb.get_task(conn, tid)
        where = landed.status if landed else "blocked"
        if where == "todo":
            return f"{tid} → todo (dependency wait){suffix}"
        if kind == "dependency" and where == "blocked":
            return f"Blocked {tid} as needs_input (no open parent to wait on){suffix}"
        if where == "triage":
            verdict = ("needs a human decision" if (landed.block_kind if landed else kind) == "needs_input"
                       else "orchestration attention needed")
            return f"{tid} → triage (unblock loop detected — {verdict}){suffix}"
        return f"Blocked {tid}{suffix}"

    return _run_bulk_guarded(
        args,
        "block",
        ids,
        lambda conn, tid, pre: kb.block_task(
            conn, tid, reason=reason, kind=kind, expected_run_id=_worker_run_id_for(tid),
            preconditions=pre, comment_author=author, comment_body=comment_body,
        ),
        ok_msg_fn=ok_msg,
        fail_msg_fn=lambda _conn, tid, exc: f"cannot block {tid}: {exc}" if exc else f"cannot block {tid}",
        comment_written=bool(comment_body),
    )


def _cmd_schedule(args: argparse.Namespace) -> int:
    from hermes_cli.kanban_db_schedule import resolve_deadline

    reason = _joined_words(args.reason)
    until = getattr(args, "until", None)
    try:
        # Validate before any write so a bad --until never half-applies a bulk park.
        resolve_deadline(reason, until)
    except ValueError as e:
        return _err(f"kanban schedule: {e}")
    author = _profile_author()
    ids = _bulk_ids(args)
    suffix = f": {reason}" if reason else ""
    comment_body = f"SCHEDULED: {reason}" if reason else None
    return _run_bulk_guarded(
        args,
        "schedule",
        ids,
        lambda conn, tid, pre: kb.schedule_task(
            conn, tid, reason=reason, expected_run_id=_worker_run_id_for(tid), until=until,
            preconditions=pre, comment_author=author, comment_body=comment_body,
        ),
        ok_msg_fn=lambda _conn, tid: f"Scheduled {tid}{suffix}",
        fail_msg_fn=lambda _conn, tid, exc: f"cannot schedule {tid}: {exc}" if exc else f"cannot schedule {tid}",
        comment_written=bool(comment_body),
    )


def _cmd_unblock(args: argparse.Namespace) -> int:
    if os.environ.get("HERMES_KANBAN_TASK"):
        return _err("kanban unblock is orchestrator-only; workers must hand off their assigned task")
    ids, rc = _require_ids(args)
    if rc:
        return rc
    reason = _stripped_or_none(getattr(args, "reason", None))
    author = _profile_author() if reason else None
    suffix = f": {reason}" if reason else ""
    comment_body = f"UNBLOCK: {reason}" if reason else None
    return _run_bulk_guarded(
        args,
        "unblock",
        ids,
        lambda conn, tid, pre: kb.unblock_task(
            conn, tid, preconditions=pre, comment_author=author, comment_body=comment_body,
        ),
        ok_msg_fn=lambda _conn, tid: f"Unblocked {tid}{suffix}",
        fail_msg_fn=lambda _conn, tid, exc: (
            f"cannot unblock {tid}: {exc}" if exc else f"cannot unblock {tid} (not blocked/scheduled?)"
        ),
        comment_written=bool(comment_body),
    )


def _cmd_request_review(args: argparse.Namespace) -> int:
    tid = args.task_id
    summary = _stripped_or_none(getattr(args, "summary", None))
    metadata, rc = _parse_metadata_flag(getattr(args, "metadata", None))
    if rc:
        return rc
    fail_detail: list[Optional[str]] = [None]

    def _run(conn, pre):
        gate_err = _goal_gate_error(
            conn, tid, summary or "", "review handoff",
            "Record the block with kanban block instead of requesting review.",
            "Provide acceptance evidence matching the task.")
        if gate_err:
            fail_detail[0] = gate_err
            return False
        ok, reason = kb.request_review(
            conn, tid, summary=summary, metadata=metadata, reviewer=getattr(args, "reviewer", None),
            expected_run_id=_worker_run_id_for(tid), force=bool(getattr(args, "force", False)),
            with_reason=True, preconditions=pre,
        )
        if not ok:
            fail_detail[0] = f"cannot request review for {tid}: {reason or 'not running/ready?'}"
            return False
        persisted_run = kb.latest_run(conn, tid)
        return {"display_summary": persisted_run.summary if persisted_run else None}

    return _run_single_guarded(
        args,
        "request-review",
        tid,
        _run,
        ok_msg_fn=lambda _conn, res: (
            f"Requested review for {tid}" + (f": {res['display_summary']}" if res.get("display_summary") else "")
        ),
        fail_msg_fn=lambda _conn: fail_detail[0] or f"cannot request review for {tid}",
    )


def _cmd_request_changes(args: argparse.Namespace) -> int:
    tid = args.task_id
    reason = " ".join(args.reason).strip()
    fail_detail: list[Optional[str]] = [None]

    def _run(conn, pre):
        ok, detail = kb.request_changes(
            conn, tid, reason=reason, expected_run_id=_worker_run_id_for(tid), preconditions=pre,
        )
        if not ok:
            fail_detail[0] = f"cannot request changes for {tid}: {detail or 'invalid review state'}"
            return False
        return {"detail": detail}

    return _run_single_guarded(
        args,
        "request-changes",
        tid,
        _run,
        ok_msg_fn=lambda _conn, res: (
            f"Requested changes for {tid}" + (f"; routed to {res['detail']}" if res.get("detail") else "")
        ),
        fail_msg_fn=lambda _conn: fail_detail[0] or f"cannot request changes for {tid}",
    )


def _cmd_reopen_review(args: argparse.Namespace) -> int:
    ids, rc = _require_ids(args)
    if rc:
        return rc
    reason = getattr(args, "reason", None)
    if reason is not None:
        reason = str(kb.redact_review_value(reason.strip())).strip() or None
    author = (_profile_author() or "operator") if reason else None
    suffix = f": {reason}" if reason else ""
    comment_body = f"CHANGES REQUESTED: {reason}" if reason else None
    return _run_bulk_guarded(
        args,
        "reopen-review",
        ids,
        lambda conn, tid, pre: kb.reopen_review_task(
            conn, tid, preconditions=pre, comment_author=author, comment_body=comment_body,
        ),
        ok_msg_fn=lambda _conn, tid: f"Reopened {tid}{suffix}",
        fail_msg_fn=lambda _conn, tid, exc: (
            f"cannot reopen {tid}: {exc}" if exc else f"cannot reopen {tid} (not in review?)"
        ),
        comment_written=bool(comment_body),
    )


def _cmd_promote(args: argparse.Namespace) -> int:
    from hermes_cli import kanban_preconditions as kp

    pre, rc = _parse_preconditions_or_err(args, "promote", args.task_id)
    if rc is not None:
        return rc
    reason = _joined_words(args.reason)
    author = _profile_author()
    # Dedupe while preserving order; positional task_id always first.
    ids = list(dict.fromkeys(_bulk_ids(args)))
    dry_run = bool(args.dry_run)
    want_json = bool(getattr(args, "json", False))
    board = kb.get_current_board()

    results: list[dict[str, object]] = []
    with kbc.connect_closing() as conn:
        for tid in ids:
            before = kp.task_state_snapshot(conn, tid) if want_json else None
            try:
                ok, err = kb.promote_task(conn, tid, actor=author, reason=reason, dry_run=dry_run, preconditions=pre)
                conflict_code = None if ok else ("not_found" if (before is None) else "refused")
                outcome = ("dry_run" if dry_run else "applied") if ok else ("not_found" if before is None else "refused")
            except kp.PreconditionError as exc:
                ok, err = False, exc.message
                conflict_code = exc.code
                outcome = "not_found" if exc.code == "not_found" else "conflict"
            after = kp.task_state_snapshot(conn, tid) if want_json else None
            if want_json:
                rec = kp.make_receipt(
                    ok=ok,
                    outcome=outcome,
                    action="promote",
                    board=board,
                    task_id=tid,
                    conflict_code=conflict_code,
                    message=(f"Would promote {tid} -> ready" if (ok and dry_run) else (f"Promoted {tid} -> ready" if ok else str(err or "refused"))),
                    before=before,
                    after=after,
                    db_committed=bool(ok and not dry_run),
                    comment_written=False,
                )
                rec.update({"promoted": ok, "dry_run": dry_run, "reason": reason, "error": err})
                results.append(rec)
            else:
                results.append({"task_id": tid, "promoted": ok, "dry_run": dry_run,
                                "reason": reason, "error": err})

    failed = [r for r in results if not r["promoted"]]
    if want_json:
        # Single-id stays a flat object for back-compat; bulk emits a list.
        _print_json(results[0] if len(results) == 1 else results)
        return 0 if not failed else 1

    tag = " (dry)" if dry_run else ""
    label = "Would promote" if dry_run else "Promoted"
    suffix = f": {reason}" if reason else ""
    for r in results:
        if r["promoted"]:
            print(f"{label} {r['task_id']} -> ready{tag}{suffix}")
        else:
            print(f"cannot promote {r['task_id']}: {r['error']}", file=sys.stderr)
    return 0 if not failed else 1


def _cmd_archive(args: argparse.Namespace) -> int:
    ids = list(args.task_ids or [])
    purge_ids = list(getattr(args, "purge_ids", None) or [])
    if ids and purge_ids:
        return _err("choose either task_ids to archive or --rm archived task_ids")
    if not ids and not purge_ids:
        return _err("at least one task_id is required")
    if purge_ids:
        return _run_bulk_guarded(
            args,
            "archive-purge",
            purge_ids,
            lambda conn, tid, pre: kb.delete_archived_task(conn, tid, preconditions=pre),
            ok_msg_fn=lambda _conn, tid: f"Deleted {tid}",
            fail_msg_fn=lambda _conn, tid, exc: (
                f"cannot delete {tid}: {exc}" if exc else f"cannot delete {tid} (must already be archived)"
            ),
        )
    return _run_bulk_guarded(
        args,
        "archive",
        ids,
        lambda conn, tid, pre: kb.archive_task(conn, tid, preconditions=pre),
        ok_msg_fn=lambda _conn, tid: f"Archived {tid}",
        fail_msg_fn=lambda _conn, tid, exc: f"cannot archive {tid}: {exc}" if exc else f"cannot archive {tid}",
        capture_worker_signal=True,
    )


def _cmd_stats(args: argparse.Namespace) -> int:
    with kbc.connect_closing() as conn:
        stats = kb.board_stats(conn)
    if _json_out(args, stats):
        return 0
    print("By status:")
    for k in kanban_workflow.DEFAULT_WORKFLOW.keys():
        print(f"  {k:8s}  {stats['by_status'].get(k, 0)}")
    if stats["by_assignee"]:
        print("\nBy assignee:")
        for who, counts in sorted(stats["by_assignee"].items()):
            print(f"  {who:20s}  {_fmt_counts(counts)}")
    age = stats["oldest_ready_age_seconds"]
    if age is not None:
        print(f"\nOldest ready task age: {int(age)}s")
    return 0


def _caller_identity_for_target(platform: str, chat_id: str, thread_id, user_id, user_id_alt) -> tuple:
    """``(user_id, user_id_alt)`` for a subscription, the calling gateway session's sender filled
    in when the target IS that session's chat and no id was given. An agent running this command
    from a group chat omits ``--user-id``; under ``group_sessions_per_user`` the wake would then key
    a second, participant-less session (#147522). Another chat's (or topic's) subscription is
    never stamped with the caller's identity."""
    if user_id or user_id_alt:  # an explicit recipient is never paired with the caller's other id
        return user_id, user_id_alt
    from gateway.session_context import get_session_env
    if (str(get_session_env("HERMES_SESSION_PLATFORM", "")).lower() != str(platform or "").lower()
            or str(get_session_env("HERMES_SESSION_CHAT_ID", "")) != str(chat_id or "")
            or str(get_session_env("HERMES_SESSION_THREAD_ID", "")) != str(thread_id or "")):
        return user_id, user_id_alt
    return (get_session_env("HERMES_SESSION_USER_ID", "") or None,
            get_session_env("HERMES_SESSION_USER_ID_ALT", "") or None)


def _cmd_notify_subscribe(args: argparse.Namespace) -> int:
    delivery_metadata = {
        key: value
        for key, value in (
            ("parent_chat_id", getattr(args, "parent_chat_id", None)),
            ("guild_id", getattr(args, "guild_id", None)),
        )
        if value
    }
    from hermes_cli.kanban_notify_thread import resolve_subscribe_thread
    with kbc.connect_closing() as conn:
        if kb.get_task(conn, args.task_id) is None:
            return _err(f"no such task: {args.task_id}")
        thread_id = resolve_subscribe_thread(conn, args)
        user_id, user_id_alt = _caller_identity_for_target(
            args.platform, args.chat_id, thread_id, args.user_id, getattr(args, "user_id_alt", None))
        kbn.add_notify_sub(
            conn, task_id=args.task_id, platform=args.platform, chat_id=args.chat_id,
            chat_type=args.chat_type, thread_id=thread_id, user_id=user_id,
            user_id_alt=user_id_alt,
            notifier_profile=args.notifier_profile or _profile_author(),
            delivery_mode=getattr(args, "delivery_mode", None),
            delivery_metadata=delivery_metadata or None,
        )
    print(f"Subscribed {args.platform}:{args.chat_id}" + (f":{thread_id}" if thread_id else "") + f" to {args.task_id}")
    return 0


def _cmd_notify_list(args: argparse.Namespace) -> int:
    with kbc.connect_closing() as conn:
        subs = kbn.list_notify_subs(conn, args.task_id)
    if _json_out(args, subs):
        return 0
    if not subs:
        print("(no subscriptions)")
        return 0
    for s in subs:
        thr = f":{s['thread_id']}" if s.get("thread_id") else ""
        dmode, ctype = s.get("delivery_mode") or "notify", s.get("chat_type") or "dm"
        extras = "".join((
            f"  owner={s['notifier_profile']}" if s.get("notifier_profile") else "",
            "" if ctype == "dm" else f"  chat_type={ctype}",
            f"  user_id_alt={s['user_id_alt']}" if s.get("user_id_alt") else "",
            "" if dmode == "notify" else f"  mode={dmode}",
        ))
        print(f"  {s['task_id']:10s}  {s['platform']}:{s['chat_id']}{thr}  (since event {s['last_event_id']}){extras}")
    return 0


def _cmd_notify_unsubscribe(args: argparse.Namespace) -> int:
    from hermes_cli.kanban_notify_thread import resolve_unsubscribe_thread
    with kbc.connect_closing() as conn:
        ok = kbn.remove_notify_sub(conn, task_id=args.task_id, platform=args.platform, chat_id=args.chat_id,
                                  thread_id=resolve_unsubscribe_thread(conn, args))
    return _ok_or_err(ok, "(no such subscription)", f"Unsubscribed from {args.task_id}")


def _cmd_log(args: argparse.Namespace) -> int:
    content = kb.read_worker_log(args.task_id, tail_bytes=args.tail)
    if content is None:
        return _err(f"(no log for {args.task_id} — task may not have spawned yet)")
    sys.stdout.write(content)
    if not content.endswith("\n"):
        sys.stdout.write("\n")
    return 0


def _cmd_runs(args: argparse.Namespace) -> int:
    """Show attempt history for a task."""
    rsk, rc = _run_state_kwargs(args, "runs")
    if rc:
        return rc
    with kbc.connect_closing() as conn:
        runs = kb.list_runs(conn, args.task_id, **rsk)
    if _json_out(args, [_obj_dict(r, _RUNS_RUN_FIELDS) for r in runs]):
        return 0
    if not runs:
        print(f"(no runs yet for {args.task_id})")
        return 0
    print(f"{'#':3s}  {'OUTCOME':12s}  {'PROFILE':16s}  {'ELAPSED':>8s}  STARTED")
    for i, r in enumerate(runs, 1):
        end = r.ended_at or int(time.time())
        # Clamp to 0 so NTP backward-jumps don't print negative durations.
        elapsed = max(0, end - r.started_at)
        el = f"{elapsed}s" if elapsed < 60 else f"{elapsed // 60}m" if elapsed < 3600 else f"{elapsed / 3600:.1f}h"
        outcome = r.outcome or ("(running)" if not r.ended_at else r.status)
        print(f"{i:3d}  {outcome:12s}  {(r.profile or '-'):16s}  {el:>8s}  {_fmt_ts(r.started_at)}")
        if r.summary:
            print(f"     → {r.summary.splitlines()[0][:100]}")
        if r.error:
            print(f"     ✖ {r.error[:100]}")
    return 0


def _cmd_context(args: argparse.Namespace) -> int:
    with kbc.connect_closing() as conn:
        text = kb.build_worker_context(conn, args.task_id)
    print(text)
    return 0


def _run_triage_sweep(args: argparse.Namespace, verb: str, mod, run_one, json_key: str,
                      json_fields: tuple[str, ...], human_ok) -> int:
    """Shared driver for ``specify`` / ``decompose``: validate ids (one task id XOR ``--all``), run
    ``run_one(tid, author=...)`` per id, print JSON or human lines, exit code."""
    all_flag = bool(getattr(args, "all_triage", False))
    author = getattr(args, "author", None) or _profile_author()
    want_json = bool(getattr(args, "json", False))
    tenant = getattr(args, "tenant", None)
    if args.task_id and all_flag:
        return _err("kanban: pass either a task id OR --all, not both", 2)
    if all_flag:
        ids = mod.list_triage_ids(tenant=tenant)
        if not ids:
            if want_json:
                print(json.dumps({json_key: 0, "total": 0}))
            else:
                print("No triage tasks" + (f" for tenant {tenant!r}" if tenant else "") + ".")
            return 0
    elif args.task_id:
        ids = [args.task_id]
    else:
        return _err(f"kanban: {verb} requires a task id or --all", 2)

    ok_count = 0
    for tid in ids:
        outcome = run_one(tid, author=author)
        if outcome.ok:
            ok_count += 1
        if want_json:
            print(json.dumps(_obj_dict(outcome, json_fields)))
        elif outcome.ok:
            print(human_ok(outcome))
        else:
            print(f"kanban: {verb} {outcome.task_id}: {outcome.reason}", file=sys.stderr)
    if not all_flag:
        return 0 if ok_count == 1 else 1
    # --all: exit 1 only when every candidate failed (honest signal for scripts).
    return 0 if (ok_count > 0 or not ids) else 1


def _retitled_suffix(outcome) -> str:
    return f" — retitled: {outcome.new_title!r}" if outcome.new_title else ""


def _cmd_specify(args: argparse.Namespace) -> int:
    """Spec a triage task (or all) via the auxiliary LLM, promote to todo."""
    from hermes_cli import kanban_specify as spec

    return _run_triage_sweep(args, "specify", spec, spec.specify_task, "specified",
                             ("task_id", "ok", "reason", "new_title"),
                             lambda o: f"Specified {o.task_id} → todo{_retitled_suffix(o)}")


def _decompose_ok_line(o) -> str:
    if o.fanout and o.child_ids:
        return (f"Decomposed {o.task_id} → {len(o.child_ids)} "
                f"children ({', '.join(o.child_ids)}); root promoted to todo")
    return f"Specified {o.task_id} → todo (no fanout){_retitled_suffix(o)}"


def _cmd_decompose(args: argparse.Namespace) -> int:
    """Fan a triage task (or all) out into child tasks via the auxiliary LLM."""
    from hermes_cli import kanban_decompose as decomp

    return _run_triage_sweep(args, "decompose", decomp, decomp.decompose_task, "decomposed",
                             ("task_id", "ok", "reason", "fanout", "child_ids", "new_title"), _decompose_ok_line)


_HANDLERS = {
    "init": _cmd_init, "create": _cmd_create, "swarm": _cmd_swarm,
    "list": _cmd_list, "ls": _cmd_list, "show": _cmd_show,
    "assign": _cmd_assign, "set-model": _cmd_set_model,
    "reclaim": _cmd_reclaim, "reassign": _cmd_reassign,
    "diagnostics": _cmd_diagnostics, "diag": _cmd_diagnostics,
    "link": _cmd_link, "unlink": _cmd_unlink, "claim": _cmd_claim,
    "comment": _cmd_comment, "attach": _cmd_attach,
    "attachments": _cmd_attachments, "attach-rm": _cmd_attach_rm,
    "complete": _cmd_complete, "edit": _cmd_edit, "block": _cmd_block,
    "schedule": _cmd_schedule, "unblock": _cmd_unblock,
    "request-review": _cmd_request_review, "request-changes": _cmd_request_changes,
    "reopen-review": _cmd_reopen_review, "promote": _cmd_promote,
    "archive": _cmd_archive, "tail": _cmd_tail, "dispatch": _cmd_dispatch,
    "daemon": _cmd_daemon, "watch": _cmd_watch, "stats": _cmd_stats,
    "log": _cmd_log, "runs": _cmd_runs, "heartbeat": _cmd_heartbeat,
    "assignees": _cmd_assignees, "notify-subscribe": _cmd_notify_subscribe,
    "notify-list": _cmd_notify_list, "notify-unsubscribe": _cmd_notify_unsubscribe,
    "context": _cmd_context, "specify": _cmd_specify, "decompose": _cmd_decompose,
    "gc": _cmd_gc, "capabilities": _cmd_capabilities,
}


# --- Slash-command entry point (used by /kanban from CLI and gateway) ---

_SLASH_KANBAN_HELP = """\
**/kanban** — manage the shared task board.

Common subcommands:
  `list` (alias `ls`)   List tasks on the current board
  `show <id>`           Task details + comments + events
  `stats`               Per-status / per-assignee counts
  `create <title>…`     Create a task (auto-subscribes you to events)
  `comment <id> <msg>`  Append a comment
  `attach <id> <path>`  Attach a local file; `attachments <id>` to list
  `complete <id>…`      Mark task(s) done
  `request-review <id>` Enter first-class review; `request-changes <id> <reason>` returns an active review to its implementer
  `block <id> [reason]` Mark blocked; `schedule <id> [reason]` parks time-delay work (with --until, the dispatcher wakes it at the deadline); `unblock <id>` to revive
  `assign <id> <profile>`  Reassign
  `boards list`         Show all boards
  `assignees`           Known profiles + counts
  `context <id>`        Full worker-context dump
  `runs <id>`           Attempt history
  `log <id>`            Worker log

Run `/kanban <subcommand> -h` for arguments. \
Read-only commands are safe while an agent is running.\
"""


def run_slash(rest: str) -> str:
    """Execute a ``/kanban …`` string (``rest`` = everything after ``/kanban``) and return captured
    stdout/stderr. Shared by the interactive CLI and the gateway so formatting is identical."""
    import io

    # Non-posix split (Windows) keeps backslashes as path separators but
    # leaves quote characters in the tokens — strip a fully wrapping pair
    # so `"my task"` reaches argparse as `my task`, not `"my task"`.
    tokens = []
    if rest and rest.strip():
        for tok in shlex.split(rest, posix=os.name == "posix"):
            if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
                tok = tok[1:-1]
            tokens.append(tok)

    # Bare ``/kanban`` or ``/kanban help`` / ``--help`` / ``-h`` / ``?``:
    # show the curated short-help block instead of dumping argparse's full
    # usage tree (which is enormous and reads as garbage in a chat
    # bubble).  Per-subcommand help still works via ``/kanban foo -h``.
    if not tokens or tokens[0] in {"help", "--help", "-h", "?"}:
        return _SLASH_KANBAN_HELP
    # build_parser() needs a subparsers action to attach to: build a throwaway one and drive
    # kanban_parser directly so usage/error text reads ``/kanban``.
    _wrap = argparse.ArgumentParser(prog="/kanban-wrap", add_help=False)
    _wrap.exit_on_error = False  # type: ignore[attr-defined]
    kanban_parser = build_parser(_wrap.add_subparsers(dest="_top"))
    kanban_parser.prog = "/kanban"
    kanban_parser.exit_on_error = False  # type: ignore[attr-defined]
    subparsers = [a for a in kanban_parser._actions if isinstance(a, argparse._SubParsersAction)]
    for _action in subparsers:
        for _name, _choice in _action.choices.items():
            _choice.prog = f"/kanban {_name}"
            _choice.exit_on_error = False  # type: ignore[attr-defined]

    def _usage_for_error() -> str:
        if tokens:
            for _action in subparsers:
                subparser = _action.choices.get(tokens[0])
                if subparser is not None:
                    return subparser.format_usage().rstrip()
        return kanban_parser.format_usage().rstrip()

    buf_out, buf_err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            args = kanban_parser.parse_args(tokens)
    except SystemExit as exc:
        out, err = buf_out.getvalue().rstrip(), buf_err.getvalue().rstrip()
        if exc.code in {0, None} and out:  # ``-h`` help dump
            return out
        body = err or out
        return f"⚠ /kanban usage error\n{body}" if body else "⚠ /kanban usage error"
    except argparse.ArgumentError as exc:
        return f"⚠ /kanban usage error\n{_usage_for_error()}\n{exc}"

    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        try:
            kanban_command(args)
        except SystemExit:
            pass
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)

    out, err = buf_out.getvalue().rstrip(), buf_err.getvalue().rstrip()
    if err and out:
        return f"{out}\n{err}"
    return err if err else (out or "(no output)")

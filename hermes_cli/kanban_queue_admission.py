"""Native guarded queue admission and read-only preview for ``hermes kanban create``.

Keeps deliberate ``triage`` capture distinct from ``queue`` admission ("Queue
for Hermes"), evaluates effective owner and home/board dispatch policy fail-closed,
performs transaction-native idempotency/parent/creation checks inside
``write_txn(conn)`` (``BEGIN IMMEDIATE``), and emits typed receipts matching
``hermes-kanban-operator-preconditions-v1``.
"""

from __future__ import annotations

from collections.abc import Mapping
import contextlib
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Optional

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_preconditions as kp


ADMISSION_MODES: tuple[str, ...] = ("triage", "queue")
POLICY_DIGEST_ALGORITHM = kp.REVISION_ALGORITHM


VALID_PREDICTED_STATUSES: tuple[str, ...] = ("ready", "todo", "triage", "blocked")


def _guard_scope(*, admission: Optional[str], dry_run: bool) -> dict[str, Any]:
    return {
        "mode": admission or "legacy",
        "dry_run": dry_run,
        "sqlite_transactional": [
            "idempotency_key",
            "parent_state",
            "predicted_status",
            "task_creation",
        ],
        "digest_checked_non_transactional": [
            "config.yaml",
            "board.json",
            "profiles",
        ],
        "transactional_policy_guard": False,
    }


def _compute_policy_digest(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return "v1:" + hashlib.sha256(raw).hexdigest()[:24]


def _read_board_policy_state(board_slug: str) -> tuple[bool, bool, Optional[str]]:
    """Return ``(known, archived, error)`` for ``board.json`` without mutating."""
    meta_path = kb.board_metadata_path(board_slug)
    if not meta_path.exists():
        return True, False, None
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, False, f"board metadata {meta_path} is unreadable/malformed: {exc}"
    if not isinstance(raw, dict):
        return False, False, f"board metadata {meta_path} must be a JSON object"
    return True, bool(raw.get("archived", False)), None


def _check_gateway_presence_safe() -> tuple[Optional[bool], str]:
    """Informational gateway liveness probe; never mutates and never blocks offline queueing."""
    try:
        from gateway.status import resolve_gateway_liveness  # type: ignore

        liveness = resolve_gateway_liveness(profile_dir=None, use_cache=False)
    except Exception:
        return None, "gateway liveness unavailable"
    if getattr(liveness, "probe_error", None):
        return None, "gateway liveness probe inconclusive"
    pid = getattr(liveness, "pid", None)
    if pid:
        return True, f"gateway pid={pid}"
    return False, "no gateway running"


def _resolve_board_slug(board: Optional[str]) -> str:
    return kb._slug_or_default(board) if board is not None else kb.get_current_board()


def evaluate_queue_admission_policy(
    *,
    board: Optional[str] = None,
    explicit_assignee: Optional[str] = None,
) -> dict[str, Any]:
    """Evaluate effective owner and dispatch policy fail-closed.

    Never mutates config, board metadata, or SQLite. Reports honestly that
    ``config.yaml`` and ``board.json`` live outside ``kanban.db`` and therefore
    cannot be locked by SQLite ``BEGIN IMMEDIATE``.
    """
    board_slug = _resolve_board_slug(board)
    meta_path = kb.board_metadata_path(board_slug)
    policy_source = {
        "board_metadata": str(meta_path),
        "user_config": "config.yaml",
        "transactional_guard": False,
        "reason": (
            "Board and dispatch policy are stored in config.yaml and board.json outside kanban.db; "
            "SQLite BEGIN IMMEDIATE cannot lock external config files against concurrent edits. "
            "--expected-policy-digest verifies the resolved policy snapshot at admission time."
        ),
    }

    normalized_explicit: Optional[str] = None
    if explicit_assignee is not None and str(explicit_assignee).strip():
        try:
            normalized_explicit = kb._canonical_assignee(str(explicit_assignee).strip())
        except ValueError as exc:
            return {
                "board": board_slug,
                "policy_status": "invalid",
                "admission_allowed": False,
                "conflict_code": "invalid_assignee",
                "message": f"invalid assignee {explicit_assignee!r}: {exc}",
                "effective_owner": None,
                "owner_source": "explicit",
                "owner_claimable": False,
                "dispatch_in_gateway": None,
                "default_assignee": None,
                "allowlist_mode": "unknown",
                "allowed_profiles": None,
                "board_archived": False,
                "gateway_running": None,
                "gateway_message": "",
                "policy_digest": None,
                "policy_source": policy_source,
            }

    board_known, board_archived, board_err = _read_board_policy_state(board_slug)
    if not board_known:
        return {
            "board": board_slug,
            "policy_status": "unknown",
            "admission_allowed": False,
            "conflict_code": "unknown_dispatch_policy",
            "message": board_err or "board metadata policy is unknown",
            "effective_owner": normalized_explicit,
            "owner_source": "explicit" if normalized_explicit else "none",
            "owner_claimable": None,
            "dispatch_in_gateway": None,
            "default_assignee": None,
            "allowlist_mode": "unknown",
            "allowed_profiles": None,
            "board_archived": False,
            "gateway_running": None,
            "gateway_message": "",
            "policy_digest": None,
            "policy_source": policy_source,
        }

    try:
        from hermes_cli.config import load_config
        from hermes_cli.config_effective import load_user_config_effective
        from hermes_cli.profiles import normalize_profile_name

        user_cfg = load_user_config_effective(fail_closed=True)
        if user_cfg is not None and not isinstance(user_cfg, Mapping):
            raise TypeError(f"user config is {type(user_cfg).__name__}, not a mapping")
        user_kanban = (user_cfg or {}).get("kanban") if isinstance(user_cfg, Mapping) else None
        if user_kanban is not None and not isinstance(user_kanban, Mapping):
            raise TypeError(f"kanban config section is {type(user_kanban).__name__}, not a mapping")

        full_cfg = load_config()
        if not isinstance(full_cfg, Mapping):
            raise TypeError(f"effective config is {type(full_cfg).__name__}, not a mapping")
        kanban_cfg = full_cfg.get("kanban") or {}
        if not isinstance(kanban_cfg, Mapping):
            raise TypeError(f"effective kanban config is {type(kanban_cfg).__name__}, not a mapping")
    except Exception as exc:
        return {
            "board": board_slug,
            "policy_status": "unknown",
            "admission_allowed": False,
            "conflict_code": "unknown_dispatch_policy",
            "message": f"dispatch policy cannot be resolved ({type(exc).__name__}: {exc})",
            "effective_owner": normalized_explicit,
            "owner_source": "explicit" if normalized_explicit else "none",
            "owner_claimable": None,
            "dispatch_in_gateway": None,
            "default_assignee": None,
            "allowlist_mode": "unknown",
            "allowed_profiles": None,
            "board_archived": board_archived,
            "gateway_running": None,
            "gateway_message": "",
            "policy_digest": None,
            "policy_source": policy_source,
        }

    raw_dispatch = kanban_cfg.get("dispatch_in_gateway", True)
    if not isinstance(raw_dispatch, bool):
        return {
            "board": board_slug,
            "policy_status": "unknown",
            "admission_allowed": False,
            "conflict_code": "unknown_dispatch_policy",
            "message": f"kanban.dispatch_in_gateway has non-boolean value {raw_dispatch!r}",
            "effective_owner": normalized_explicit,
            "owner_source": "explicit" if normalized_explicit else "none",
            "owner_claimable": None,
            "dispatch_in_gateway": None,
            "default_assignee": None,
            "allowlist_mode": "unknown",
            "allowed_profiles": None,
            "board_archived": board_archived,
            "gateway_running": None,
            "gateway_message": "",
            "policy_digest": None,
            "policy_source": policy_source,
        }
    dispatch_in_gateway = raw_dispatch

    raw_default_assignee = kanban_cfg.get("default_assignee", "")
    if raw_default_assignee is not None and not isinstance(raw_default_assignee, str):
        return {
            "board": board_slug,
            "policy_status": "unknown",
            "admission_allowed": False,
            "conflict_code": "unknown_dispatch_policy",
            "message": f"kanban.default_assignee has non-string value {raw_default_assignee!r}",
            "effective_owner": normalized_explicit,
            "owner_source": "explicit" if normalized_explicit else "none",
            "owner_claimable": None,
            "dispatch_in_gateway": dispatch_in_gateway,
            "default_assignee": None,
            "allowlist_mode": "unknown",
            "allowed_profiles": None,
            "board_archived": board_archived,
            "gateway_running": None,
            "gateway_message": "",
            "policy_digest": None,
            "policy_source": policy_source,
        }

    default_assignee: Optional[str] = None
    if isinstance(raw_default_assignee, str) and raw_default_assignee.strip():
        try:
            default_assignee = kb._canonical_assignee(raw_default_assignee.strip())
        except ValueError as exc:
            return {
                "board": board_slug,
                "policy_status": "unknown",
                "admission_allowed": False,
                "conflict_code": "unknown_dispatch_policy",
                "message": f"kanban.default_assignee is invalid ({exc})",
                "effective_owner": normalized_explicit,
                "owner_source": "explicit" if normalized_explicit else "none",
                "owner_claimable": None,
                "dispatch_in_gateway": dispatch_in_gateway,
                "default_assignee": None,
                "allowlist_mode": "unknown",
                "allowed_profiles": None,
                "board_archived": board_archived,
                "gateway_running": None,
                "gateway_message": "",
                "policy_digest": None,
                "policy_source": policy_source,
            }

    allowlist = kbd._dispatch_profile_allowlist(normalize_profile_name)
    if allowlist is None:
        allowlist_mode = "any_existing_profile"
        allowed_profiles: Optional[list[str]] = None
    elif len(allowlist) == 0:
        allowlist_mode = "fail_closed_empty"
        allowed_profiles = []
    else:
        allowlist_mode = "allowlist"
        allowed_profiles = sorted(allowlist)

    if normalized_explicit is not None:
        effective_owner = normalized_explicit
        owner_source = "explicit"
    elif default_assignee is not None:
        effective_owner = default_assignee
        owner_source = "kanban.default_assignee"
    else:
        effective_owner = None
        owner_source = "none"

    profile_exists = kbd._profile_exists_fn()
    owner_claimable: Optional[bool]
    if effective_owner is None:
        owner_claimable = False
    elif profile_exists is None:
        owner_claimable = None
    else:
        owner_claimable = bool(profile_exists(effective_owner))

    gateway_running, gateway_message = _check_gateway_presence_safe()

    conflict_code: Optional[str] = None
    message: str
    if board_archived:
        conflict_code = "board_archived"
        policy_status = "blocked"
        message = f"board {board_slug!r} is archived"
    elif not dispatch_in_gateway:
        conflict_code = "dispatch_disabled"
        policy_status = "disabled"
        message = "kanban.dispatch_in_gateway is false; queue admission is disabled"
    elif allowlist_mode == "fail_closed_empty":
        conflict_code = "dispatch_policy_blocked"
        policy_status = "blocked"
        message = "kanban.dispatch_profiles is empty/fail-closed; this home claims no cards"
    elif effective_owner is None:
        conflict_code = "no_effective_owner"
        policy_status = "unowned"
        message = "no assignee specified and kanban.default_assignee is unset"
    elif owner_claimable is None:
        conflict_code = "unknown_dispatch_policy"
        policy_status = "unknown"
        message = "profile claimability cannot be verified on this host"
    elif not owner_claimable:
        if allowlist_mode == "allowlist" and allowed_profiles is not None and effective_owner not in allowed_profiles:
            conflict_code = "owner_not_claimable"
            policy_status = "blocked"
            message = (
                f"effective owner {effective_owner!r} is not in kanban.dispatch_profiles "
                f"({', '.join(allowed_profiles)})"
            )
        else:
            conflict_code = "unknown_owner_profile"
            policy_status = "blocked"
            message = f"effective owner profile {effective_owner!r} does not exist on this host"
    else:
        policy_status = "dispatchable"
        message = f"queue admission allowed (effective owner: {effective_owner} via {owner_source})"

    admission_allowed = conflict_code is None
    digest_payload = {
        "board": board_slug,
        "board_archived": board_archived,
        "dispatch_in_gateway": dispatch_in_gateway,
        "allowlist_mode": allowlist_mode,
        "allowed_profiles": allowed_profiles,
        "default_assignee": default_assignee,
        "effective_owner": effective_owner,
        "owner_source": owner_source,
        "owner_claimable": owner_claimable,
        "policy_status": policy_status,
    }
    policy_digest = _compute_policy_digest(digest_payload)

    return {
        "board": board_slug,
        "policy_status": policy_status,
        "admission_allowed": admission_allowed,
        "conflict_code": conflict_code,
        "message": message,
        "effective_owner": effective_owner,
        "owner_source": owner_source,
        "owner_claimable": owner_claimable,
        "dispatch_in_gateway": dispatch_in_gateway,
        "default_assignee": default_assignee,
        "allowlist_mode": allowlist_mode,
        "allowed_profiles": allowed_profiles,
        "board_archived": board_archived,
        "gateway_running": gateway_running,
        "gateway_message": gateway_message,
        "policy_digest": policy_digest,
        "policy_source": policy_source,
    }


def _find_idempotent_task_id(conn: sqlite3.Connection, idempotency_key: Optional[str]) -> Optional[str]:
    if not idempotency_key:
        return None
    row = conn.execute(
        "SELECT id FROM tasks WHERE idempotency_key = ? AND status != 'archived' "
        "ORDER BY created_at DESC LIMIT 1",
        (idempotency_key,),
    ).fetchone()
    return str(row["id"]) if row else None


def _predict_initial_state_with_parents(
    conn: Optional[sqlite3.Connection],
    *,
    parents: tuple[str, ...],
    initial_status: str,
    triage: bool,
) -> tuple[str, Optional[str], Optional[str], dict[str, str]]:
    """Read-only mirror of ``initial_task_state``; returns ``(predicted_status, conflict_code, error_msg, parent_states)``."""
    parent_states: dict[str, str] = {}
    if parents:
        if conn is None:
            return "", "unknown_parent", f"unknown parent task(s): {', '.join(parents)}", parent_states
        rows = {
            row["id"]: row
            for row in conn.execute(
                "SELECT id, status FROM tasks WHERE id IN (" + ",".join("?" * len(parents)) + ")",
                parents,
            )
        }
        missing = [pid for pid in parents if pid not in rows]
        if missing:
            return "", "unknown_parent", f"unknown parent task(s): {', '.join(missing)}", parent_states
        parent_states = {pid: str(rows[pid]["status"]) for pid in parents}
        has_open_parent = any(row["status"] != "done" for row in rows.values())
    else:
        has_open_parent = False

    if initial_status == "blocked":
        return "blocked", None, None, parent_states
    if triage:
        return "triage", None, None, parent_states
    if has_open_parent:
        return "todo", None, None, parent_states
    return "ready", None, None, parent_states


def _predict_initial_state(
    conn: Optional[sqlite3.Connection],
    *,
    parents: tuple[str, ...],
    initial_status: str,
    triage: bool,
) -> tuple[str, Optional[str], Optional[str]]:
    predicted, code, err, _ = _predict_initial_state_with_parents(
        conn, parents=parents, initial_status=initial_status, triage=triage,
    )
    return predicted, code, err


def _open_readonly_if_exists(board_slug: str) -> Optional[sqlite3.Connection]:
    db_path = kb.kanban_db_path(board_slug)
    if not db_path.exists():
        return None
    from sqlite_support import read_only_db_uri

    conn = sqlite3.connect(read_only_db_uri(db_path), uri=True, timeout=0.25)
    conn.row_factory = sqlite3.Row
    conn.text_factory = kb._lossy_text
    return conn


def execute_guarded_create(
    *,
    title: str,
    body: Optional[str] = None,
    assignee: Optional[str] = None,
    created_by: Optional[str] = None,
    workspace_kind: Optional[str] = None,
    workspace_path: Optional[str] = None,
    branch_name: Optional[str] = None,
    project_id: Optional[str] = None,
    tenant: Optional[str] = None,
    priority: int = 0,
    parents: Iterable[str] = (),
    triage: bool = False,
    admission: Optional[str] = None,
    dry_run: bool = False,
    expected_policy_digest: Optional[str] = None,
    expected_status: Optional[str] = None,
    idempotency_key: Optional[str] = None,
    max_runtime_seconds: Optional[int] = None,
    skills: Optional[Iterable[str]] = None,
    max_retries: Optional[int] = None,
    model_override: Optional[str] = None,
    provider_override: Optional[str] = None,
    goal_mode: bool = False,
    goal_max_turns: Optional[int] = None,
    completion_contract: Optional[str] = None,
    initial_status: str = "running",
    creator_task_id: Optional[str] = None,
    board: Optional[str] = None,
) -> tuple[int, dict[str, Any], Optional[kb.Task]]:
    """Run read-only preview or guarded create/admission.

    Returns ``(returncode, receipt_dict, task_or_none)``.
    ``returncode`` is ``0`` on success/preview/idempotent_replay, ``1`` on
    policy/state refusal or conflict, ``2`` on invalid arguments.
    """
    board_slug = _resolve_board_slug(board)
    parents_tuple = tuple(p for p in parents if p)
    guard_scope = _guard_scope(admission=admission, dry_run=dry_run)

    def _invalid(code: str, msg: str) -> tuple[int, dict[str, Any], None]:
        rec = kp.make_receipt(
            ok=False,
            outcome="invalid_argument",
            action="create",
            board=board_slug,
            task_id=None,
            conflict_code=code,
            message=msg,
            before=None,
            after=None,
            db_committed=False,
            comment_written=False,
            extra={
                "admission": admission,
                "dry_run": dry_run,
                "idempotency_key": idempotency_key,
                "idempotent_replay": False,
                "guard_scope": guard_scope,
            },
        )
        return 2, rec, None

    if admission is not None and admission not in ADMISSION_MODES:
        return _invalid("invalid_admission_mode", f"unknown --admission {admission!r}; use 'triage' or 'queue'")
    if admission == "triage" and initial_status == "blocked":
        return _invalid("invalid_admission_args", "--admission triage conflicts with --initial-status blocked")
    if admission == "queue" and triage:
        return _invalid("invalid_admission_args", "--admission queue conflicts with --triage")
    if admission == "queue" and initial_status == "blocked":
        return _invalid("invalid_admission_args", "--admission queue conflicts with --initial-status blocked")
    if expected_policy_digest is not None and admission != "queue":
        return _invalid("invalid_admission_args", "--expected-policy-digest requires --admission queue")
    if expected_status is not None:
        norm_expected_status = str(expected_status).strip().lower()
        if norm_expected_status not in VALID_PREDICTED_STATUSES:
            return _invalid(
                "invalid_expected_status",
                f"--expected-status must be one of {list(VALID_PREDICTED_STATUSES)}, got {expected_status!r}",
            )
        expected_status = norm_expected_status
    if admission == "queue" and not dry_run:
        if not expected_policy_digest or not str(expected_policy_digest).strip():
            return _invalid(
                "invalid_admission_args",
                "live --admission queue requires --expected-policy-digest from --dry-run preview",
            )
        if not expected_status:
            return _invalid(
                "invalid_admission_args",
                "live --admission queue requires --expected-status from --dry-run preview",
            )
        if not idempotency_key or not str(idempotency_key).strip():
            return _invalid(
                "invalid_admission_args",
                "live --admission queue requires --idempotency-key",
            )
        idempotency_key = str(idempotency_key).strip()

    effective_triage = bool(triage or admission == "triage")

    # Validate static task arguments before touching DB.
    try:
        from hermes_cli.kanban_pr_acceptance import validate_contract

        validate_contract(completion_contract)
        kb._validate_model_override(model_override, provider_override)
        kb._normalize_task_skills(skills)
        if not title or not title.strip():
            raise ValueError("title is required")
        if initial_status not in kb.VALID_INITIAL_STATUSES:
            raise ValueError(f"initial_status must be one of {sorted(kb.VALID_INITIAL_STATUSES)}")
        if workspace_kind is not None and workspace_kind not in kb.VALID_WORKSPACE_KINDS:
            raise ValueError(
                f"workspace_kind must be one of {sorted(kb.VALID_WORKSPACE_KINDS)}, got {workspace_kind!r}"
            )
        if branch_name and workspace_kind != "worktree":
            raise ValueError("branch_name is only valid for worktree workspaces")
    except ValueError as exc:
        return _invalid("invalid_argument", str(exc))

    policy: Optional[dict[str, Any]] = None
    if admission == "queue":
        policy = evaluate_queue_admission_policy(board=board_slug, explicit_assignee=assignee)
    elif admission == "triage":
        policy = {
            "board": board_slug,
            "policy_status": "triage_capture",
            "admission_allowed": True,
            "conflict_code": None,
            "message": "triage capture parks the card in 'triage' and never queues a worker",
            "effective_owner": kb._canonical_assignee(assignee) if assignee else None,
            "owner_source": "explicit" if assignee else "none",
            "dispatch_queued": False,
        }

    # --- Read-only preview (--dry-run) ---
    if dry_run:
        ro_conn = _open_readonly_if_exists(board_slug)
        try:
            if ro_conn is not None:
                ro_conn.execute("BEGIN")
                existing_id = _find_idempotent_task_id(ro_conn, idempotency_key)
                if existing_id is not None:
                    snap = kp.task_state_snapshot(ro_conn, existing_id)
                    existing_task = kb.get_task(ro_conn, existing_id)
                    rec = kp.make_receipt(
                        ok=True,
                        outcome="dry_run",
                        action="create",
                        board=board_slug,
                        task_id=existing_id,
                        conflict_code=None,
                        message=f"Preview: idempotency_key matches existing task {existing_id} ({snap['status'] if snap else '?'})",
                        before=None,
                        after=snap,
                        db_committed=False,
                        comment_written=False,
                        extra={
                            "admission": admission,
                            "dry_run": True,
                            "idempotency_key": idempotency_key,
                            "idempotent_replay": True,
                            "predicted_status": snap["status"] if snap else None,
                            "expected_status": expected_status,
                            "policy": policy,
                            "guard_scope": guard_scope,
                        },
                    )
                    return 0, rec, existing_task
            predicted_status, parent_code, parent_err, parent_states = _predict_initial_state_with_parents(
                ro_conn, parents=parents_tuple, initial_status=initial_status, triage=effective_triage
            )
        finally:
            if ro_conn is not None:
                with contextlib.suppress(Exception):
                    ro_conn.close()

        if parent_code is not None:
            rec = kp.make_receipt(
                ok=False,
                outcome="refused",
                action="create",
                board=board_slug,
                task_id=None,
                conflict_code=parent_code,
                message=parent_err or "invalid parent",
                before=None,
                after=None,
                db_committed=False,
                comment_written=False,
                extra={
                    "admission": admission,
                    "dry_run": True,
                    "idempotency_key": idempotency_key,
                    "idempotent_replay": False,
                    "predicted_status": None,
                    "expected_status": expected_status,
                    "parent_states": parent_states,
                    "policy": policy,
                    "guard_scope": guard_scope,
                },
            )
            return 1, rec, None

        if expected_status is not None and predicted_status != expected_status:
            rec = kp.make_receipt(
                ok=False,
                outcome="conflict",
                action="create",
                board=board_slug,
                task_id=None,
                conflict_code="status_mismatch",
                message=f"expected predicted status {expected_status!r}, got {predicted_status!r}",
                before=None,
                after=None,
                db_committed=False,
                comment_written=False,
                extra={
                    "admission": admission,
                    "dry_run": True,
                    "idempotency_key": idempotency_key,
                    "idempotent_replay": False,
                    "predicted_status": predicted_status,
                    "expected_status": expected_status,
                    "parent_states": parent_states,
                    "policy": policy,
                    "guard_scope": guard_scope,
                },
            )
            return 1, rec, None

        if admission == "queue":
            assert policy is not None
            if expected_policy_digest is not None and policy.get("policy_digest") != expected_policy_digest:
                rec = kp.make_receipt(
                    ok=False,
                    outcome="conflict",
                    action="create",
                    board=board_slug,
                    task_id=None,
                    conflict_code="policy_mismatch",
                    message=(
                        f"expected policy digest {expected_policy_digest}, "
                        f"got {policy.get('policy_digest')}"
                    ),
                    before=None,
                    after=None,
                    db_committed=False,
                    comment_written=False,
                    extra={
                        "admission": admission,
                        "dry_run": True,
                        "idempotency_key": idempotency_key,
                        "idempotent_replay": False,
                        "predicted_status": predicted_status,
                        "expected_status": expected_status,
                        "parent_states": parent_states,
                        "policy": policy,
                        "expected_policy_digest": expected_policy_digest,
                        "actual_policy_digest": policy.get("policy_digest"),
                        "guard_scope": guard_scope,
                    },
                )
                return 1, rec, None
            if not policy["admission_allowed"]:
                rec = kp.make_receipt(
                    ok=False,
                    outcome="refused",
                    action="create",
                    board=board_slug,
                    task_id=None,
                    conflict_code=policy["conflict_code"],
                    message=policy["message"],
                    before=None,
                    after=None,
                    db_committed=False,
                    comment_written=False,
                    extra={
                        "admission": admission,
                        "dry_run": True,
                        "idempotency_key": idempotency_key,
                        "idempotent_replay": False,
                        "predicted_status": predicted_status,
                        "expected_status": expected_status,
                        "parent_states": parent_states,
                        "policy": policy,
                        "guard_scope": guard_scope,
                    },
                )
                return 1, rec, None

        rec = kp.make_receipt(
            ok=True,
            outcome="dry_run",
            action="create",
            board=board_slug,
            task_id=None,
            conflict_code=None,
            message=f"Preview: would create task in {predicted_status!r}",
            before=None,
            after=None,
            db_committed=False,
            comment_written=False,
            extra={
                "admission": admission,
                "dry_run": True,
                "idempotency_key": idempotency_key,
                "idempotent_replay": False,
                "predicted_status": predicted_status,
                "expected_status": expected_status,
                "parent_states": parent_states,
                "policy": policy,
                "guard_scope": guard_scope,
            },
        )
        return 0, rec, None

    # --- Live apply ---
    if admission == "queue":
        assert policy is not None
        if not policy["admission_allowed"]:
            rec = kp.make_receipt(
                ok=False,
                outcome="refused",
                action="create",
                board=board_slug,
                task_id=None,
                conflict_code=policy["conflict_code"],
                message=policy["message"],
                before=None,
                after=None,
                db_committed=False,
                comment_written=False,
                extra={
                    "admission": admission,
                    "dry_run": False,
                    "idempotency_key": idempotency_key,
                    "idempotent_replay": False,
                    "expected_status": expected_status,
                    "policy": policy,
                    "guard_scope": guard_scope,
                },
            )
            return 1, rec, None
        if expected_policy_digest is not None and policy.get("policy_digest") != expected_policy_digest:
            rec = kp.make_receipt(
                ok=False,
                outcome="conflict",
                action="create",
                board=board_slug,
                task_id=None,
                conflict_code="policy_mismatch",
                message=(
                    f"expected policy digest {expected_policy_digest}, "
                    f"got {policy.get('policy_digest')}"
                ),
                before=None,
                after=None,
                db_committed=False,
                comment_written=False,
                extra={
                    "admission": admission,
                    "dry_run": False,
                    "idempotency_key": idempotency_key,
                    "idempotent_replay": False,
                    "expected_status": expected_status,
                    "policy": policy,
                    "expected_policy_digest": expected_policy_digest,
                    "actual_policy_digest": policy.get("policy_digest"),
                    "guard_scope": guard_scope,
                },
            )
            return 1, rec, None

    actual_predicted_status: Optional[str] = None
    parent_states: dict[str, str] = {}
    with kbc.connect_closing(board=board_slug) as conn:
        try:
            with kbc.write_txn(conn):
                existing_id = _find_idempotent_task_id(conn, idempotency_key)
                if existing_id is not None:
                    snap = kp.task_state_snapshot(conn, existing_id)
                    existing_task = kb.get_task(conn, existing_id)
                    rec = kp.make_receipt(
                        ok=True,
                        outcome="idempotent_replay",
                        action="create",
                        board=board_slug,
                        task_id=existing_id,
                        conflict_code=None,
                        message=f"Idempotent replay: returned existing task {existing_id}",
                        before=None,
                        after=snap,
                        db_committed=False,
                        comment_written=False,
                        extra={
                            "admission": admission,
                            "dry_run": False,
                            "idempotency_key": idempotency_key,
                            "idempotent_replay": True,
                            "predicted_status": snap["status"] if snap else None,
                            "expected_status": expected_status,
                            "policy": policy,
                            "guard_scope": guard_scope,
                        },
                    )
                    return 0, rec, existing_task

                if admission == "queue":
                    policy = evaluate_queue_admission_policy(board=board_slug, explicit_assignee=assignee)
                    if not policy["admission_allowed"]:
                        rec = kp.make_receipt(
                            ok=False,
                            outcome="refused",
                            action="create",
                            board=board_slug,
                            task_id=None,
                            conflict_code=policy["conflict_code"],
                            message=policy["message"],
                            before=None,
                            after=None,
                            db_committed=False,
                            comment_written=False,
                            extra={
                                "admission": admission,
                                "dry_run": False,
                                "idempotency_key": idempotency_key,
                                "idempotent_replay": False,
                                "expected_status": expected_status,
                                "policy": policy,
                                "guard_scope": guard_scope,
                            },
                        )
                        return 1, rec, None
                    if expected_policy_digest is not None and policy.get("policy_digest") != expected_policy_digest:
                        rec = kp.make_receipt(
                            ok=False,
                            outcome="conflict",
                            action="create",
                            board=board_slug,
                            task_id=None,
                            conflict_code="policy_mismatch",
                            message=(
                                f"expected policy digest {expected_policy_digest}, "
                                f"got {policy.get('policy_digest')}"
                            ),
                            before=None,
                            after=None,
                            db_committed=False,
                            comment_written=False,
                            extra={
                                "admission": admission,
                                "dry_run": False,
                                "idempotency_key": idempotency_key,
                                "idempotent_replay": False,
                                "expected_status": expected_status,
                                "policy": policy,
                                "expected_policy_digest": expected_policy_digest,
                                "actual_policy_digest": policy.get("policy_digest"),
                                "guard_scope": guard_scope,
                            },
                        )
                        return 1, rec, None

                actual_predicted_status, parent_code, parent_err, parent_states = _predict_initial_state_with_parents(
                    conn, parents=parents_tuple, initial_status=initial_status, triage=effective_triage
                )
                if parent_code is not None:
                    rec = kp.make_receipt(
                        ok=False,
                        outcome="refused",
                        action="create",
                        board=board_slug,
                        task_id=None,
                        conflict_code=parent_code,
                        message=parent_err or "invalid parent",
                        before=None,
                        after=None,
                        db_committed=False,
                        comment_written=False,
                        extra={
                            "admission": admission,
                            "dry_run": False,
                            "idempotency_key": idempotency_key,
                            "idempotent_replay": False,
                            "predicted_status": None,
                            "expected_status": expected_status,
                            "parent_states": parent_states,
                            "policy": policy,
                            "guard_scope": guard_scope,
                        },
                    )
                    return 1, rec, None

                if expected_status is not None and actual_predicted_status != expected_status:
                    rec = kp.make_receipt(
                        ok=False,
                        outcome="conflict",
                        action="create",
                        board=board_slug,
                        task_id=None,
                        conflict_code="status_mismatch",
                        message=f"expected predicted status {expected_status!r}, got {actual_predicted_status!r}",
                        before=None,
                        after=None,
                        db_committed=False,
                        comment_written=False,
                        extra={
                            "admission": admission,
                            "dry_run": False,
                            "idempotency_key": idempotency_key,
                            "idempotent_replay": False,
                            "predicted_status": actual_predicted_status,
                            "expected_status": expected_status,
                            "parent_states": parent_states,
                            "policy": policy,
                            "guard_scope": guard_scope,
                        },
                    )
                    return 1, rec, None

                task_id = kb.create_task(
                    conn,
                    title=title,
                    body=body,
                    # Persist the owner the operator confirmed, rather than letting a
                    # future dispatcher resolve an unassigned card to a different default.
                    assignee=policy["effective_owner"] if admission == "queue" and policy else assignee,
                    created_by=created_by,
                    workspace_kind=workspace_kind,
                    workspace_path=workspace_path,
                    branch_name=branch_name,
                    project_id=project_id,
                    tenant=tenant,
                    priority=priority,
                    parents=parents_tuple,
                    triage=effective_triage,
                    idempotency_key=idempotency_key,
                    max_runtime_seconds=max_runtime_seconds,
                    skills=skills,
                    max_retries=max_retries,
                    model_override=model_override,
                    provider_override=provider_override,
                    goal_mode=goal_mode,
                    goal_max_turns=goal_max_turns,
                    completion_contract=completion_contract,
                    initial_status=initial_status,
                    creator_task_id=creator_task_id,
                    board=board_slug,
                )
                snap = kp.task_state_snapshot(conn, task_id)
                task = kb.get_task(conn, task_id)
        except ValueError as exc:
            msg = str(exc)
            code = "unknown_parent" if "unknown parent task" in msg else "refused"
            rec = kp.make_receipt(
                ok=False,
                outcome="refused",
                action="create",
                board=board_slug,
                task_id=None,
                conflict_code=code,
                message=msg,
                before=None,
                after=None,
                db_committed=False,
                comment_written=False,
                extra={
                    "admission": admission,
                    "dry_run": False,
                    "idempotency_key": idempotency_key,
                    "idempotent_replay": False,
                    "expected_status": expected_status,
                    "parent_states": parent_states,
                    "policy": policy,
                    "guard_scope": guard_scope,
                },
            )
            return 1, rec, None

    rec = kp.make_receipt(
        ok=True,
        outcome="applied",
        action="create",
        board=board_slug,
        task_id=task_id,
        conflict_code=None,
        message=f"Created {task_id} ({task.status if task else '?'}, assignee={task.assignee if task else '-'})",
        before=None,
        after=snap,
        db_committed=True,
        comment_written=False,
        extra={
            "admission": admission,
            "dry_run": False,
            "idempotency_key": idempotency_key,
            "idempotent_replay": False,
            "predicted_status": actual_predicted_status,
            "expected_status": expected_status,
            "parent_states": parent_states,
            "policy": policy,
            "guard_scope": guard_scope,
        },
    )
    return 0, rec, task

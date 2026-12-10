"""Tests for native Hermes guarded queue admission and read-only preview."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

_WORKTREE = Path(__file__).resolve().parents[2]
if str(_WORKTREE) not in sys.path:
    sys.path.insert(0, str(_WORKTREE))

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_preconditions as kp


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _write_config(home: Path, text: str) -> None:
    (home / "config.yaml").write_text(text, encoding="utf-8")


def _run_cli(home: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["HERMES_HOME"] = str(home)
    env["PYTHONPATH"] = str(_WORKTREE) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "kanban", *args],
        cwd=str(_WORKTREE),
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )


def test_capabilities_reports_queue_admission_and_policy_guard_honesty(isolated_home):
    res = _run_cli(isolated_home, "capabilities", "--json")
    assert res.returncode == 0, res.stderr
    assert not (isolated_home / "kanban.db").exists()
    data = json.loads(res.stdout)
    assert data["operations"]["create"]["supported"] is True
    assert data["operations"]["create"]["guarded"] is True
    assert data["operations"]["queue-admission"]["supported"] is True
    assert data["operations"]["queue-admission"]["guarded"] is True

    qa = data["queue_admission"]
    assert qa["supported"] is True
    assert qa["modes"] == ["triage", "queue"]
    assert qa["default_triage_safe"] is True
    assert qa["preview_flag"] == "--dry-run"
    assert qa["admission_flag"] == "--admission"
    assert qa["policy_digest_flag"] == "--expected-policy-digest"
    assert qa["expected_status_flag"] == "--expected-status"
    assert qa["idempotency_flag"] == "--idempotency-key"
    assert qa["live_queue_requires"] == [
        "--expected-policy-digest",
        "--expected-status",
        "--idempotency-key",
    ]
    assert qa["policy_transactional"] is False
    assert "config.yaml" in qa["policy_sources"]
    assert "BEGIN IMMEDIATE" in qa["policy_guard_note"]


def test_triage_admission_stays_in_triage_even_with_default_assignee(isolated_home):
    _write_config(isolated_home, "kanban:\n  default_assignee: default\n  dispatch_in_gateway: true\n")
    res = _run_cli(isolated_home, "create", "Capture safely", "--admission", "triage", "--json")
    assert res.returncode == 0, res.stderr
    rec = json.loads(res.stdout)
    assert rec["ok"] is True
    assert rec["outcome"] == "applied"
    assert rec["contract"] == kp.CONTRACT_VERSION
    assert rec["side_effects"]["db_committed"] is True
    assert rec["after"]["status"] == "triage"
    assert rec["extra"]["admission"] == "triage"
    assert rec["extra"]["policy"]["dispatch_queued"] is False


def test_queue_preview_is_readonly_and_does_not_create_db(isolated_home):
    _write_config(isolated_home, "kanban:\n  default_assignee: default\n  dispatch_in_gateway: true\n")
    db_path = isolated_home / "kanban.db"
    assert not db_path.exists()

    res = _run_cli(isolated_home, "create", "Preview card", "--admission", "queue", "--dry-run", "--json")
    assert res.returncode == 0, res.stderr
    assert not db_path.exists(), "dry-run preview must not initialize kanban.db"

    rec = json.loads(res.stdout)
    assert rec["ok"] is True
    assert rec["outcome"] == "dry_run"
    assert rec["task_id"] is None
    assert rec["side_effects"]["db_committed"] is False
    assert rec["extra"]["predicted_status"] == "ready"
    assert rec["extra"]["guard_scope"]["transactional_policy_guard"] is False
    assert "parent_state" in rec["extra"]["guard_scope"]["sqlite_transactional"]
    policy = rec["extra"]["policy"]
    assert policy["admission_allowed"] is True
    assert policy["effective_owner"] == "default"
    assert policy["owner_source"] == "kanban.default_assignee"
    assert policy["policy_digest"].startswith("v1:")
    assert policy["policy_source"]["transactional_guard"] is False


def test_queue_preview_with_open_parent_predicts_todo(isolated_home):
    _write_config(isolated_home, "kanban:\n  default_assignee: default\n")
    kbc.init_db()
    with kbc.connect_closing() as conn:
        parent_id = kb.create_task(conn, title="Parent", triage=True)

    res = _run_cli(
        isolated_home, "create", "Child card", "--parent", parent_id,
        "--admission", "queue", "--dry-run", "--json",
    )
    assert res.returncode == 0, res.stderr
    rec = json.loads(res.stdout)
    assert rec["ok"] is True
    assert rec["extra"]["predicted_status"] == "todo"
    assert rec["side_effects"]["db_committed"] is False


@pytest.mark.parametrize(
    ("config_text", "extra_args", "expected_code"),
    [
        ("", (), "no_effective_owner"),
        ("kanban:\n  default_assignee: default\n  dispatch_in_gateway: false\n", (), "dispatch_disabled"),
        ("kanban:\n  default_assignee: default\n  dispatch_profiles: []\n", (), "dispatch_policy_blocked"),
        ("kanban:\n  dispatch_profiles: [default]\n", ("--assignee", "ghost"), "owner_not_claimable"),
        ("kanban:\n  default_assignee: ghost\n", (), "unknown_owner_profile"),
        ("kanban: [unclosed\n", (), "unknown_dispatch_policy"),
        ("kanban:\n  dispatch_in_gateway: 'not_a_bool'\n", (), "unknown_dispatch_policy"),
    ],
)
def test_queue_admission_fails_closed_on_unknown_or_blocking_policy(
    isolated_home, config_text, extra_args, expected_code
):
    if config_text:
        _write_config(isolated_home, config_text)
    kbc.init_db()

    res = _run_cli(isolated_home, "create", "Blocked queue", "--admission", "queue", "--dry-run", *extra_args, "--json")
    assert res.returncode == 1
    rec = json.loads(res.stdout)
    assert rec["ok"] is False
    assert rec["outcome"] == "refused"
    assert rec["conflict_code"] == expected_code
    assert rec["side_effects"]["db_committed"] is False

    live_res = _run_cli(
        isolated_home,
        "create",
        "Blocked queue",
        "--admission",
        "queue",
        "--expected-policy-digest",
        "v1:000000000000000000000000",
        "--expected-status",
        "ready",
        "--idempotency-key",
        "blocked-live-1",
        *extra_args,
        "--json",
    )
    assert live_res.returncode == 1
    live_rec = json.loads(live_res.stdout)
    assert live_rec["ok"] is False
    assert live_rec["outcome"] == "refused"
    assert live_rec["conflict_code"] == expected_code
    assert live_rec["side_effects"]["db_committed"] is False

    with kbc.connect_closing() as conn:
        assert kb.list_tasks(conn) == []


def test_queue_admission_fails_closed_on_malformed_board_metadata(isolated_home):
    _write_config(isolated_home, "kanban:\n  default_assignee: default\n")
    kbc.init_db()
    meta_path = kb.board_metadata_path("default")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text("{bad json", encoding="utf-8")

    res = _run_cli(isolated_home, "create", "Malformed board", "--admission", "queue", "--dry-run", "--json")
    assert res.returncode == 1
    rec = json.loads(res.stdout)
    assert rec["ok"] is False
    assert rec["conflict_code"] == "unknown_dispatch_policy"
    assert rec["side_effects"]["db_committed"] is False


def test_queue_admission_policy_digest_guard_and_idempotency(isolated_home):
    _write_config(isolated_home, "kanban:\n  default_assignee: default\n  dispatch_in_gateway: true\n")
    kbc.init_db()

    preview = json.loads(
        _run_cli(isolated_home, "create", "Queued card", "--admission", "queue", "--dry-run", "--json").stdout
    )
    digest = preview["extra"]["policy"]["policy_digest"]
    predicted_status = preview["extra"]["predicted_status"]

    # Stale policy digest -> conflict, nothing written
    stale = _run_cli(
        isolated_home,
        "create",
        "Queued card",
        "--admission",
        "queue",
        "--expected-policy-digest",
        "v1:000000000000000000000000",
        "--expected-status",
        predicted_status,
        "--idempotency-key",
        "idem-1",
        "--json",
    )
    assert stale.returncode == 1
    stale_rec = json.loads(stale.stdout)
    assert stale_rec["ok"] is False
    assert stale_rec["outcome"] == "conflict"
    assert stale_rec["conflict_code"] == "policy_mismatch"
    assert stale_rec["side_effects"]["db_committed"] is False

    # Matching digest + status -> applied
    applied = _run_cli(
        isolated_home,
        "create",
        "Queued card",
        "--admission",
        "queue",
        "--expected-policy-digest",
        digest,
        "--expected-status",
        predicted_status,
        "--idempotency-key",
        "idem-1",
        "--json",
    )
    assert applied.returncode == 0, applied.stderr
    applied_rec = json.loads(applied.stdout)
    assert applied_rec["ok"] is True
    assert applied_rec["outcome"] == "applied"
    assert applied_rec["side_effects"]["db_committed"] is True
    assert applied_rec["after"]["status"] == "ready"
    assert applied_rec["extra"]["task"]["assignee"] == "default"
    assert applied_rec["extra"]["predicted_status"] == "ready"
    assert applied_rec["extra"]["expected_status"] == "ready"
    assert applied_rec["extra"]["guard_scope"]["transactional_policy_guard"] is False
    task_id = applied_rec["task_id"]

    # Replay -> idempotent_replay, no duplicate
    replay = _run_cli(
        isolated_home,
        "create",
        "Queued card",
        "--admission",
        "queue",
        "--expected-policy-digest",
        digest,
        "--expected-status",
        predicted_status,
        "--idempotency-key",
        "idem-1",
        "--json",
    )
    assert replay.returncode == 0, replay.stderr
    replay_rec = json.loads(replay.stdout)
    assert replay_rec["ok"] is True
    assert replay_rec["outcome"] == "idempotent_replay"
    assert replay_rec["task_id"] == task_id
    assert replay_rec["side_effects"]["db_committed"] is False
    assert replay_rec["extra"]["idempotent_replay"] is True

    with kbc.connect_closing() as conn:
        assert len(kb.list_tasks(conn)) == 1


def test_concurrent_queue_admission_idempotency_creates_single_task(isolated_home):
    _write_config(isolated_home, "kanban:\n  default_assignee: default\n")
    kbc.init_db()
    preview = json.loads(
        _run_cli(isolated_home, "create", "Race card", "--admission", "queue", "--dry-run", "--json").stdout
    )
    digest = preview["extra"]["policy"]["policy_digest"]
    predicted_status = preview["extra"]["predicted_status"]

    barrier = threading.Barrier(4)
    results: list[dict] = []
    lock = threading.Lock()

    def _worker():
        barrier.wait(timeout=10)
        res = _run_cli(
            isolated_home,
            "create",
            "Race card",
            "--admission",
            "queue",
            "--expected-policy-digest",
            digest,
            "--expected-status",
            predicted_status,
            "--idempotency-key",
            "race-key-1",
            "--json",
        )
        assert res.returncode == 0, res.stderr
        with lock:
            results.append(json.loads(res.stdout))

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert len(results) == 4
    task_ids = {r["task_id"] for r in results}
    assert len(task_ids) == 1
    assert sum(1 for r in results if r["outcome"] == "applied") == 1
    assert sum(1 for r in results if r["outcome"] == "idempotent_replay") == 3
    with kbc.connect_closing() as conn:
        assert len(kb.list_tasks(conn)) == 1


def test_conflicting_admission_flags_return_invalid_argument(isolated_home):
    kbc.init_db()
    for bad_args in (
        ("create", "Bad", "--admission", "queue", "--triage", "--json"),
        ("create", "Bad", "--admission", "triage", "--initial-status", "blocked", "--json"),
        ("create", "Bad", "--expected-policy-digest", "v1:abc", "--json"),
    ):
        res = _run_cli(isolated_home, *bad_args)
        assert res.returncode == 2
        rec = json.loads(res.stdout)
        assert rec["ok"] is False
        assert rec["outcome"] == "invalid_argument"


def test_board_scoped_queue_admission_does_not_change_global_board(isolated_home):
    _write_config(isolated_home, "kanban:\n  default_assignee: default\n")
    kbc.init_db()
    kb.create_board(slug="ops", name="Ops")
    assert kb.get_current_board() == "default"

    preview = json.loads(
        _run_cli(isolated_home, "--board", "ops", "create", "Ops task", "--admission", "queue", "--dry-run", "--json").stdout
    )
    digest = preview["extra"]["policy"]["policy_digest"]
    predicted_status = preview["extra"]["predicted_status"]

    res = _run_cli(
        isolated_home, "--board", "ops", "create", "Ops task", "--admission", "queue",
        "--expected-policy-digest", digest,
        "--expected-status", predicted_status,
        "--idempotency-key", "ops-1",
        "--json",
    )
    assert res.returncode == 0, res.stderr
    rec = json.loads(res.stdout)
    assert rec["ok"] is True
    assert rec["board"] == "ops"
    assert kb.get_current_board() == "default"


def test_live_queue_requires_digest_expected_status_and_idempotency_key(isolated_home):
    _write_config(isolated_home, "kanban:\n  default_assignee: default\n")
    kbc.init_db()
    preview = json.loads(
        _run_cli(isolated_home, "create", "Needs guards", "--admission", "queue", "--dry-run", "--json").stdout
    )
    digest = preview["extra"]["policy"]["policy_digest"]

    for bad_args in (
        ("create", "Needs guards", "--admission", "queue", "--expected-status", "ready", "--idempotency-key", "k1", "--json"),
        ("create", "Needs guards", "--admission", "queue", "--expected-policy-digest", digest, "--idempotency-key", "k1", "--json"),
        ("create", "Needs guards", "--admission", "queue", "--expected-policy-digest", digest, "--expected-status", "ready", "--json"),
    ):
        res = _run_cli(isolated_home, *bad_args)
        assert res.returncode == 2
        rec = json.loads(res.stdout)
        assert rec["ok"] is False
        assert rec["outcome"] == "invalid_argument"
        assert rec["conflict_code"] == "invalid_admission_args"
        assert rec["side_effects"]["db_committed"] is False


def test_live_queue_rejects_predicted_status_drift_when_parent_state_changes(isolated_home):
    _write_config(isolated_home, "kanban:\n  default_assignee: default\n")
    kbc.init_db()
    with kbc.connect_closing() as conn:
        parent_id = kb.create_task(conn, title="Parent", triage=True)

    preview = json.loads(
        _run_cli(
            isolated_home, "create", "Child", "--parent", parent_id,
            "--admission", "queue", "--dry-run", "--json",
        ).stdout
    )
    assert preview["extra"]["predicted_status"] == "todo"
    assert preview["extra"]["parent_states"] == {parent_id: "triage"}
    digest = preview["extra"]["policy"]["policy_digest"]

    # Parent completes between preview and live queue -> predicted status drifts to 'ready'
    with kbc.connect_closing() as conn:
        with kbc.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (parent_id,))

    res = _run_cli(
        isolated_home, "create", "Child", "--parent", parent_id,
        "--admission", "queue",
        "--expected-policy-digest", digest,
        "--expected-status", "todo",
        "--idempotency-key", "child-drift-1",
        "--json",
    )
    assert res.returncode == 1
    rec = json.loads(res.stdout)
    assert rec["ok"] is False
    assert rec["outcome"] == "conflict"
    assert rec["conflict_code"] == "status_mismatch"
    assert rec["side_effects"]["db_committed"] is False
    assert rec["extra"]["expected_status"] == "todo"
    assert rec["extra"]["predicted_status"] == "ready"
    assert rec["extra"]["parent_states"] == {parent_id: "done"}

    with kbc.connect_closing() as conn:
        assert [t.id for t in kb.list_tasks(conn)] == [parent_id]

"""Tests for operator preconditions, typed JSON receipts, and capability probe."""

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
def fresh_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    kbc.init_db()
    return home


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


def test_capabilities_probe_reports_contract_and_unsupported(fresh_home):
    res = _run_cli(fresh_home, "capabilities", "--json")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["contract"] == kp.CONTRACT_VERSION
    assert data["revision_algorithm"] == kp.REVISION_ALGORITHM
    assert set(kp.PRECONDITION_FLAGS).issubset(set(data["precondition_flags"]))
    ops = data["operations"]
    for name in ("assign", "reclaim", "reassign", "set-model", "edit", "complete",
                 "block", "schedule", "unblock", "request-review", "request-changes",
                 "reopen-review", "promote", "archive", "archive-purge",
                 "link", "unlink", "comment", "attach", "attach-rm"):
        assert ops[name]["supported"] is True
        assert ops[name]["guarded"] is True
    for name in ("block", "schedule", "unblock", "reopen-review"):
        assert ops[name]["atomic_comment"] is True
    for name in ("reclaim", "reassign", "archive"):
        assert ops[name]["worker_signal_separated"] is True
    assert ops["set-reasoning-effort"]["supported"] is False
    assert ops["restore-archived"]["supported"] is False


def test_show_json_includes_revision_and_snapshot(fresh_home):
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Revision check")
    res = _run_cli(fresh_home, "show", tid, "--json")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert isinstance(data["revision"], str) and data["revision"].startswith("v1:")
    assert data["snapshot"]["task_id"] == tid
    assert data["snapshot"]["status"] == "ready"
    assert data["snapshot"]["revision"] == data["revision"]


def test_precondition_mismatch_fails_closed_with_typed_receipt(fresh_home):
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Guard check")

    # Bad --expected-claim format -> rc=2 + invalid_argument receipt
    bad = _run_cli(fresh_home, "assign", tid, "alice", "--expected-claim", "bogus", "--json")
    assert bad.returncode == 2
    bad_json = json.loads(bad.stdout)
    assert bad_json["ok"] is False
    assert bad_json["outcome"] == "invalid_argument"
    assert bad_json["conflict_code"] == "invalid_precondition"

    # Status mismatch -> rc=1 + status_mismatch receipt, DB unchanged
    res = _run_cli(fresh_home, "assign", tid, "alice", "--expected-status", "blocked", "--json")
    assert res.returncode == 1
    rec = json.loads(res.stdout)
    assert rec["ok"] is False
    assert rec["outcome"] == "conflict"
    assert rec["conflict_code"] == "status_mismatch"
    assert rec["side_effects"]["db_committed"] is False
    with kbc.connect_closing() as conn:
        assert kb.get_task(conn, tid).assignee is None

    # Correct revision succeeds
    show = json.loads(_run_cli(fresh_home, "show", tid, "--json").stdout)
    rev = show["revision"]
    ok_res = _run_cli(
        fresh_home, "assign", tid, "alice",
        "--expected-status", "ready",
        "--expected-claim", "none",
        "--expected-revision", rev,
        "--json",
    )
    assert ok_res.returncode == 0, ok_res.stderr
    ok_rec = json.loads(ok_res.stdout)
    assert ok_rec["ok"] is True
    assert ok_rec["outcome"] == "applied"
    assert ok_rec["side_effects"]["db_committed"] is True
    assert ok_rec["before"]["revision"] == rev
    assert ok_rec["after"]["revision"] != rev
    assert ok_rec["after"]["assignee"] == "alice"

    # Replaying same stale revision fails closed
    stale = _run_cli(
        fresh_home, "assign", tid, "bob",
        "--expected-revision", rev,
        "--json",
    )
    assert stale.returncode == 1
    stale_rec = json.loads(stale.stdout)
    assert stale_rec["ok"] is False
    assert stale_rec["conflict_code"] == "revision_mismatch"
    with kbc.connect_closing() as conn:
        assert kb.get_task(conn, tid).assignee == "alice"


def test_barrier_reopen_review_vs_complete_no_orphan_comment(fresh_home):
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Review race", assignee="worker1")
        ok, _ = kb.request_review(conn, tid, summary="ready for review", force=True, with_reason=True)
        assert ok

    snap = json.loads(_run_cli(fresh_home, "show", tid, "--json").stdout)
    rev = snap["revision"]

    barrier = threading.Barrier(2)
    results: dict[str, subprocess.CompletedProcess[str]] = {}

    def run_complete():
        barrier.wait(timeout=10)
        results["complete"] = _run_cli(
            fresh_home, "complete", tid,
            "--result", "shipped",
            "--expected-status", "review",
            "--expected-revision", rev,
            "--json",
        )

    def run_reopen():
        barrier.wait(timeout=10)
        results["reopen"] = _run_cli(
            fresh_home, "reopen-review", tid,
            "--reason", "needs tests",
            "--expected-status", "review",
            "--expected-revision", rev,
            "--json",
        )

    t1 = threading.Thread(target=run_complete)
    t2 = threading.Thread(target=run_reopen)
    t1.start()
    t2.start()
    t1.join(timeout=30)
    t2.join(timeout=30)

    c_rec = json.loads(results["complete"].stdout)
    r_rec = json.loads(results["reopen"].stdout)
    # Exactly one wins; the other fails closed with conflict
    assert (c_rec["ok"] ^ r_rec["ok"]) is True
    loser = r_rec if c_rec["ok"] else c_rec
    assert loser["outcome"] == "conflict"
    assert loser["conflict_code"] in {"status_mismatch", "revision_mismatch"}
    assert loser["side_effects"]["db_committed"] is False
    assert loser["side_effects"]["comment_written"] is False

    with kbc.connect_closing() as conn:
        comments = kb.list_comments(conn, tid)
        if c_rec["ok"]:
            assert kb.get_task(conn, tid).status == "done"
            assert comments == []  # no orphan comment when reopen loses!
        else:
            assert kb.get_task(conn, tid).status == "ready"
            assert len(comments) == 1
            assert "CHANGES REQUESTED: needs tests" in comments[0].body


def test_barrier_unblock_vs_archive_no_orphan_comment(fresh_home):
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Blocked race")
        assert kb.block_task(conn, tid, reason="waiting on input", kind="needs_input")

    snap = json.loads(_run_cli(fresh_home, "show", tid, "--json").stdout)
    rev = snap["revision"]

    barrier = threading.Barrier(2)
    results: dict[str, subprocess.CompletedProcess[str]] = {}

    def run_archive():
        barrier.wait(timeout=10)
        results["archive"] = _run_cli(
            fresh_home, "archive", tid,
            "--expected-status", "blocked",
            "--expected-revision", rev,
            "--json",
        )

    def run_unblock():
        barrier.wait(timeout=10)
        results["unblock"] = _run_cli(
            fresh_home, "unblock", tid,
            "--reason", "unblocking now",
            "--expected-status", "blocked",
            "--expected-revision", rev,
            "--json",
        )

    t1 = threading.Thread(target=run_archive)
    t2 = threading.Thread(target=run_unblock)
    t1.start()
    t2.start()
    t1.join(timeout=30)
    t2.join(timeout=30)

    a_rec = json.loads(results["archive"].stdout)
    u_rec = json.loads(results["unblock"].stdout)
    assert (a_rec["ok"] ^ u_rec["ok"]) is True
    loser = u_rec if a_rec["ok"] else a_rec
    assert loser["outcome"] == "conflict"
    assert loser["side_effects"]["db_committed"] is False
    assert loser["side_effects"]["comment_written"] is False

    with kbc.connect_closing() as conn:
        comments = kb.list_comments(conn, tid)
        if a_rec["ok"]:
            assert kb.get_task(conn, tid).status == "archived"
            assert comments == []
        else:
            assert kb.get_task(conn, tid).status == "ready"
            assert len(comments) == 1


def test_reclaim_separates_worker_signal_from_failed_precondition(fresh_home):
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Worker reclaim", assignee="worker1")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None
        with kbc.write_txn(conn):
            conn.execute("UPDATE tasks SET worker_pid = 999999 WHERE id = ?", (tid,))

        signals: list[tuple[int, int]] = []

        def fake_signal(pid: int, sig: int) -> None:
            signals.append((pid, sig))

        # Stale precondition MUST NOT signal worker
        with pytest.raises(kp.PreconditionError):
            kb.reclaim_task(
                conn, tid, reason="stale", signal_fn=fake_signal,
                preconditions=kp.OperatorPreconditions(expected_status="blocked"),
            )
        assert signals == []
        assert kb.get_task(conn, tid).status == "running"

        # Matching precondition commits DB then records reclaim_worker_termination
        ok = kb.reclaim_task(
            conn, tid, reason="operator reclaim", signal_fn=fake_signal,
            preconditions=kp.OperatorPreconditions(expected_status="running", expected_claim="claimed"),
        )
        assert ok is True
        assert kb.get_task(conn, tid).status == "ready"
        events = kb.list_events(conn, tid)
        assert any(e.kind == "reclaim_worker_termination" for e in events)

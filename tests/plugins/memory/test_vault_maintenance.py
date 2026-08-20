"""Behavior contracts for fail-closed Vault maintenance."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest

from plugins.memory.vault import maintenance
from plugins.memory.vault.maintenance import (
    apply_prune_plan,
    build_prune_plan,
    lint_vault,
    write_prune_plan,
)


def _db(root: Path) -> sqlite3.Connection:
    root.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(root / "memory.db")
    conn.executescript(
        """
        PRAGMA journal_mode=WAL;
        CREATE TABLE records (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            workspace TEXT NOT NULL,
            kind TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp REAL NOT NULL,
            metadata_json TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE records_fts USING fts5(content, content='records', content_rowid='rowid');
        CREATE TRIGGER records_ai AFTER INSERT ON records BEGIN
          INSERT INTO records_fts(rowid, content) VALUES (new.rowid, new.content);
        END;
        CREATE TRIGGER records_ad AFTER DELETE ON records BEGIN
          INSERT INTO records_fts(records_fts, rowid, content) VALUES ('delete', old.rowid, old.content);
        END;
        CREATE TABLE snapshot_state (
            session_id TEXT, workspace TEXT, position INTEGER,
            fingerprint TEXT, record_id TEXT
        );
        CREATE TABLE snapshot_counters (
            session_id TEXT, workspace TEXT, fingerprint TEXT, next_occurrence INTEGER
        );
        CREATE TABLE projection_state (
            singleton INTEGER PRIMARY KEY, current_generation INTEGER,
            projected_generation INTEGER, projected_sha256 TEXT, projected_bytes INTEGER
        );
        INSERT INTO projection_state VALUES (1, 1, 1, '', 0);
        """
    )
    return conn


def _insert(
    conn,
    rid,
    *,
    content="same",
    timestamp=1.0,
    metadata="{}",
    kind="assistant",
):
    conn.execute(
        "INSERT INTO records VALUES (?, 'session', 'workspace', ?, ?, ?, ?)",
        (rid, kind, content, timestamp, metadata),
    )


def test_lint_reports_integrity_and_duplicate_excess_without_content(tmp_path):
    conn = _db(tmp_path)
    _insert(conn, "one", content="secret-looking-content")
    _insert(conn, "two", content="secret-looking-content")
    _insert(conn, "bad-meta", content="other", metadata="not-json")
    conn.commit()
    conn.close()

    report = lint_vault(tmp_path)

    assert report["quick_check"] == "ok"
    assert report["fts_count_matches"] is True
    assert report["duplicate_excess_records"] == 1
    assert report["invalid_metadata_json"] == 1
    assert "secret-looking-content" not in json.dumps(report)


def test_lint_holds_one_read_snapshot_for_all_integrity_queries(tmp_path, monkeypatch):
    conn = _db(tmp_path)
    _insert(conn, "one", content="value")
    conn.commit()
    conn.close()
    observed_transactions = []
    original_identity = maintenance._identity

    def observe_identity(active_conn):
        observed_transactions.append(active_conn.in_transaction)
        return original_identity(active_conn)

    monkeypatch.setattr(maintenance, "_identity", observe_identity)

    lint_vault(tmp_path)

    assert observed_transactions == [True]


def test_lint_reports_secret_patterns_and_age_without_marking_critical_as_stale(tmp_path):
    conn = _db(tmp_path)
    _insert(conn, "old-ordinary", content="old operation", timestamp=1)
    _insert(
        conn,
        "old-critical",
        content="durable decision",
        timestamp=1,
        kind="pre_compaction_checkpoint",
    )
    _insert(conn, "secret", content="sk-" + "a" * 30, timestamp=20_000_000)
    conn.commit()
    conn.close()

    report = lint_vault(tmp_path, now=20_000_100, stale_days=90)

    assert report["secret_pattern_findings"] == 1
    assert report["stale_age_candidates"] == 1
    assert report["aged_but_protected"] == 1


def test_prune_plan_keeps_referenced_duplicate_and_removes_unreferenced_copies(tmp_path):
    conn = _db(tmp_path)
    _insert(conn, "referenced", timestamp=1)
    _insert(conn, "copy-a", timestamp=1)
    _insert(conn, "copy-b", timestamp=1)
    conn.execute(
        "INSERT INTO snapshot_state VALUES ('session', 'workspace', 0, 'fp', 'referenced')"
    )
    conn.commit()
    conn.close()

    plan = build_prune_plan(tmp_path)

    assert {item["id"] for item in plan["candidates"]} == {"copy-a", "copy-b"}
    assert all(item["reason"] == "exact_duplicate" for item in plan["candidates"])
    assert plan["protected_referenced_records"] == 1
    assert len(plan["plan_sha256"]) == 64


def test_prune_plan_keeps_newest_when_no_duplicate_is_referenced(tmp_path):
    conn = _db(tmp_path)
    _insert(conn, "a-copy", timestamp=1)
    _insert(conn, "z-keeper", timestamp=1)
    conn.commit()
    conn.close()

    plan = build_prune_plan(tmp_path)

    assert [item["id"] for item in plan["candidates"]] == ["a-copy"]


def test_prune_plan_preserves_repeated_content_with_distinct_timeline_or_metadata(tmp_path):
    conn = _db(tmp_path)
    _insert(conn, "first", timestamp=1, metadata='{"turn": 1}')
    _insert(conn, "later", timestamp=2, metadata='{"turn": 2}')
    conn.commit()
    conn.close()

    plan = build_prune_plan(tmp_path)

    assert plan["candidates"] == []


def test_prune_plan_includes_explicitly_expired_unreferenced_record(tmp_path):
    conn = _db(tmp_path)
    _insert(conn, "expired", content="unique", metadata='{"expires_at": 10}')
    conn.commit()
    conn.close()

    plan = build_prune_plan(tmp_path, now=20)

    assert plan["candidates"][0]["id"] == "expired"
    assert plan["candidates"][0]["reason"] == "explicitly_expired"


def test_apply_requires_matching_digest_and_unchanged_database(tmp_path):
    conn = _db(tmp_path)
    _insert(conn, "old", timestamp=1)
    _insert(conn, "new", timestamp=1)
    conn.commit()
    conn.close()
    plan_path = tmp_path / "plan.json"
    plan = build_prune_plan(tmp_path)
    write_prune_plan(plan_path, plan)

    with pytest.raises(ValueError, match="digest"):
        apply_prune_plan(tmp_path, plan_path, expected_sha256="0" * 64)

    conn = sqlite3.connect(tmp_path / "memory.db")
    _insert(conn, "changed", content="new content")
    conn.commit()
    conn.close()

    with pytest.raises(RuntimeError, match="changed since plan"):
        apply_prune_plan(tmp_path, plan_path, expected_sha256=plan["plan_sha256"])


def test_apply_deletes_only_plan_candidates_and_creates_verified_backup(tmp_path):
    conn = _db(tmp_path)
    _insert(conn, "old", timestamp=1)
    _insert(conn, "new", timestamp=1)
    conn.commit()
    conn.close()
    plan_path = tmp_path / "plan.json"
    plan = build_prune_plan(tmp_path)
    write_prune_plan(plan_path, plan)

    result = apply_prune_plan(
        tmp_path,
        plan_path,
        expected_sha256=plan["plan_sha256"],
        backup_dir=tmp_path / "backups",
    )

    conn = sqlite3.connect(tmp_path / "memory.db")
    ids = [row[0] for row in conn.execute("SELECT id FROM records ORDER BY id")]
    records = conn.execute("SELECT count(*) FROM records").fetchone()[0]
    fts = conn.execute("SELECT count(*) FROM records_fts").fetchone()[0]
    conn.close()
    assert ids == ["old"]
    assert records == fts == 1
    assert result["deleted_records"] == 1
    assert Path(result["backup_path"]).is_file()
    assert len(result["backup_sha256"]) == 64

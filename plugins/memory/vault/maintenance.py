"""Fail-closed lint and maintenance utilities for the shared Rust Vault."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

_PLAN_VERSION = 1
_SECRET_PATTERN = re.compile(
    r"(?i)(?:"
    r"sk-[a-z0-9_-]{20,}|"
    r"gh[pousr]_[a-z0-9]{20,}|"
    r"AKIA[A-Z0-9]{16}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"(?:api[_ -]?key|password|token|secret)\s*[:=]\s*[^\s]{8,}"
    r")"
)


def _db_path(root: str | Path) -> Path:
    path = Path(root).expanduser().resolve() / "memory.db"
    if not path.is_file():
        raise FileNotFoundError(f"vault database not found: {path}")
    return path


def _connect(root: str | Path, *, readonly: bool) -> sqlite3.Connection:
    path = _db_path(root)
    if readonly:
        conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=5)
    else:
        conn = sqlite3.connect(path, timeout=0)
    conn.row_factory = sqlite3.Row
    return conn


def _identity(conn: sqlite3.Connection) -> dict[str, Any]:
    row = conn.execute(
        "SELECT count(*) AS records, coalesce(max(rowid), 0) AS max_rowid, "
        "coalesce(max(timestamp), 0) AS max_timestamp, "
        "coalesce(sum(length(content)), 0) AS content_chars FROM records"
    ).fetchone()
    projection = 0
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='projection_state'"
    ).fetchone():
        projection_row = conn.execute(
            "SELECT coalesce(max(current_generation), 0) FROM projection_state"
        ).fetchone()
        projection = int(projection_row[0])
    return {
        "records": int(row["records"]),
        "max_rowid": int(row["max_rowid"]),
        "max_timestamp": float(row["max_timestamp"]),
        "content_chars": int(row["content_chars"]),
        "projection_generation": projection,
    }


def _row_fingerprint(row: sqlite3.Row) -> str:
    payload = {
        "id": row["id"],
        "session_id": row["session_id"],
        "workspace": row["workspace"],
        "kind": row["kind"],
        "content": row["content"],
        "timestamp": row["timestamp"],
        "metadata_json": row["metadata_json"],
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def _canonical_plan_payload(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": plan["version"],
        "vault_root": plan["vault_root"],
        "database_identity": plan["database_identity"],
        "candidates": plan["candidates"],
    }


def _plan_digest(plan: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            _canonical_plan_payload(plan),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lint_vault(
    root: str | Path,
    *,
    now: float | None = None,
    stale_days: int = 180,
) -> dict[str, Any]:
    """Run aggregate, read-only integrity checks without returning memory content."""
    now = time.time() if now is None else float(now)
    if isinstance(stale_days, bool) or not isinstance(stale_days, int) or stale_days < 1:
        raise ValueError("stale_days must be a positive integer")
    path = _db_path(root)
    conn = _connect(root, readonly=True)
    conn.execute("BEGIN")
    try:
        identity = _identity(conn)
        quick = str(conn.execute("PRAGMA quick_check").fetchone()[0])
        fts = int(conn.execute("SELECT count(*) FROM records_fts").fetchone()[0])
        blank = int(
            conn.execute("SELECT count(*) FROM records WHERE trim(content) = ''").fetchone()[0]
        )
        invalid_meta = int(
            conn.execute(
                "SELECT count(*) FROM records WHERE NOT json_valid(metadata_json)"
            ).fetchone()[0]
        )
        future = int(
            conn.execute(
                "SELECT count(*) FROM records WHERE timestamp > ?", (now + 86400,)
            ).fetchone()[0]
        )
        orphan_refs = int(
            conn.execute(
                "SELECT count(*) FROM snapshot_state s LEFT JOIN records r "
                "ON r.id = s.record_id WHERE r.id IS NULL"
            ).fetchone()[0]
        )
        duplicate_groups, duplicate_excess = conn.execute(
            "SELECT count(*), coalesce(sum(n - 1), 0) FROM ("
            "SELECT count(*) AS n FROM records "
            "GROUP BY session_id, workspace, kind, content, timestamp, metadata_json "
            "HAVING count(*) > 1)"
        ).fetchone()
        expired = int(
            conn.execute(
                "SELECT count(*) FROM records WHERE json_valid(metadata_json) "
                "AND json_type(metadata_json, '$.expires_at') IN ('integer', 'real') "
                "AND json_extract(metadata_json, '$.expires_at') <= ?",
                (now,),
            ).fetchone()[0]
        )
        cutoff = now - stale_days * 86400
        protection_sql = (
            "(kind IN ('pre_compaction_checkpoint', 'shared_agent_checkpoint') "
            "OR lower(kind) LIKE '%decision%' OR lower(kind) LIKE '%preference%' "
            "OR EXISTS (SELECT 1 FROM snapshot_state s WHERE s.record_id = records.id))"
        )
        stale_age = int(
            conn.execute(
                f"SELECT count(*) FROM records WHERE timestamp < ? AND NOT {protection_sql}",
                (cutoff,),
            ).fetchone()[0]
        )
        aged_protected = int(
            conn.execute(
                f"SELECT count(*) FROM records WHERE timestamp < ? AND {protection_sql}",
                (cutoff,),
            ).fetchone()[0]
        )
        secret_findings = 0
        cursor = conn.execute("SELECT content FROM records")
        while batch := cursor.fetchmany(500):
            secret_findings += sum(
                1
                for row in batch
                if isinstance(row[0], str) and _SECRET_PATTERN.search(row[0])
            )
        return {
            "success": quick == "ok" and fts == identity["records"] and orphan_refs == 0,
            "quick_check": quick,
            "records": identity["records"],
            "fts_records": fts,
            "fts_count_matches": fts == identity["records"],
            "blank_content": blank,
            "invalid_metadata_json": invalid_meta,
            "future_timestamps": future,
            "orphan_snapshot_refs": orphan_refs,
            "exact_duplicate_groups": int(duplicate_groups),
            "duplicate_excess_records": int(duplicate_excess),
            "explicitly_expired_records": expired,
            "stale_age_days": stale_days,
            "stale_age_candidates": stale_age,
            "aged_but_protected": aged_protected,
            "secret_pattern_findings": secret_findings,
            "db_bytes": path.stat().st_size,
            "database_identity": identity,
        }
    finally:
        if conn.in_transaction:
            conn.rollback()
        conn.close()


def build_prune_plan(root: str | Path, *, now: float | None = None) -> dict[str, Any]:
    """Build a deterministic plan containing only safe duplicate/expired candidates."""
    now = time.time() if now is None else float(now)
    root_path = Path(root).expanduser().resolve()
    conn = _connect(root_path, readonly=True)
    try:
        protected = int(
            conn.execute(
                "SELECT count(DISTINCT r.id) FROM records r JOIN snapshot_state s "
                "ON s.record_id = r.id"
            ).fetchone()[0]
        )
        rows = conn.execute(
            """
            WITH ranked AS (
              SELECT r.*,
                CASE WHEN EXISTS (
                  SELECT 1 FROM snapshot_state s WHERE s.record_id = r.id
                ) THEN 1 ELSE 0 END AS is_referenced,
                SUM(CASE WHEN EXISTS (
                  SELECT 1 FROM snapshot_state s WHERE s.record_id = r.id
                ) THEN 1 ELSE 0 END) OVER (
                  PARTITION BY session_id, workspace, kind, content, timestamp, metadata_json
                ) AS referenced_in_group,
                ROW_NUMBER() OVER (
                  PARTITION BY session_id, workspace, kind, content, timestamp, metadata_json
                  ORDER BY timestamp DESC, id DESC
                ) AS newest_rank,
                COUNT(*) OVER (
                  PARTITION BY session_id, workspace, kind, content, timestamp, metadata_json
                ) AS group_count
              FROM records r
            )
            SELECT id, session_id, workspace, kind, content, timestamp, metadata_json
            FROM ranked
            WHERE group_count > 1 AND is_referenced = 0
              AND (referenced_in_group > 0 OR newest_rank > 1)
            ORDER BY id
            """
        ).fetchall()
        candidates: dict[str, dict[str, Any]] = {
            str(row["id"]): {
                "id": str(row["id"]),
                "reason": "exact_duplicate",
                "row_sha256": _row_fingerprint(row),
            }
            for row in rows
        }
        expired_rows = conn.execute(
            """
            SELECT r.id, r.session_id, r.workspace, r.kind, r.content,
                   r.timestamp, r.metadata_json
            FROM records r
            WHERE json_valid(r.metadata_json)
              AND json_type(r.metadata_json, '$.expires_at') IN ('integer', 'real')
              AND json_extract(r.metadata_json, '$.expires_at') <= ?
              AND NOT EXISTS (
                SELECT 1 FROM snapshot_state s WHERE s.record_id = r.id
              )
            ORDER BY r.id
            """,
            (now,),
        ).fetchall()
        for row in expired_rows:
            rid = str(row["id"])
            candidates.setdefault(
                rid,
                {
                    "id": rid,
                    "reason": "explicitly_expired",
                    "row_sha256": _row_fingerprint(row),
                },
            )
        plan = {
            "version": _PLAN_VERSION,
            "vault_root": str(root_path),
            "generated_at": now,
            "database_identity": _identity(conn),
            "protected_referenced_records": protected,
            "candidates": sorted(candidates.values(), key=lambda item: item["id"]),
        }
        plan["plan_sha256"] = _plan_digest(plan)
        return plan
    finally:
        conn.close()


def write_prune_plan(path: str | Path, plan: dict[str, Any]) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


def _verified_backup(source: sqlite3.Connection, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"backup already exists: {destination}")
    backup = sqlite3.connect(destination)
    try:
        source.backup(backup)
        check = str(backup.execute("PRAGMA quick_check").fetchone()[0])
        if check != "ok":
            raise RuntimeError("backup integrity check failed")
    finally:
        backup.close()
    return _sha256_file(destination)


def apply_prune_plan(
    root: str | Path,
    plan_path: str | Path,
    *,
    expected_sha256: str,
    backup_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Apply exactly one approved plan under an exclusive transaction."""
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    actual_digest = _plan_digest(plan)
    if actual_digest != plan.get("plan_sha256") or expected_sha256 != actual_digest:
        raise ValueError("prune plan digest mismatch")
    root_path = Path(root).expanduser().resolve()
    if str(root_path) != plan.get("vault_root"):
        raise ValueError("prune plan vault root mismatch")
    backup_root = (
        Path(backup_dir).expanduser().resolve()
        if backup_dir is not None
        else root_path / "backups"
    )
    backup_path = backup_root / f"memory-before-prune-{actual_digest[:16]}.db"
    conn = _connect(root_path, readonly=False)
    backup_sha256 = ""
    try:
        backup_sha256 = _verified_backup(conn, backup_path)
        conn.execute("BEGIN EXCLUSIVE")
        if _identity(conn) != plan["database_identity"]:
            conn.rollback()
            raise RuntimeError("vault database changed since plan creation")
        for item in plan["candidates"]:
            row = conn.execute(
                "SELECT id, session_id, workspace, kind, content, timestamp, metadata_json "
                "FROM records WHERE id = ?",
                (item["id"],),
            ).fetchone()
            if row is None or _row_fingerprint(row) != item["row_sha256"]:
                conn.rollback()
                raise RuntimeError("vault database changed since plan creation")
            if conn.execute(
                "SELECT 1 FROM snapshot_state WHERE record_id = ? LIMIT 1",
                (item["id"],),
            ).fetchone():
                conn.rollback()
                raise RuntimeError("planned record became snapshot-referenced")
        conn.executemany(
            "DELETE FROM records WHERE id = ?",
            [(item["id"],) for item in plan["candidates"]],
        )
        records = int(conn.execute("SELECT count(*) FROM records").fetchone()[0])
        fts = int(conn.execute("SELECT count(*) FROM records_fts").fetchone()[0])
        orphans = int(
            conn.execute(
                "SELECT count(*) FROM snapshot_state s LEFT JOIN records r "
                "ON r.id = s.record_id WHERE r.id IS NULL"
            ).fetchone()[0]
        )
        quick = str(conn.execute("PRAGMA quick_check").fetchone()[0])
        if quick != "ok" or records != fts or orphans:
            conn.rollback()
            raise RuntimeError("post-prune integrity verification failed")
        conn.commit()
        return {
            "success": True,
            "deleted_records": len(plan["candidates"]),
            "remaining_records": records,
            "backup_path": str(backup_path),
            "backup_sha256": backup_sha256,
            "plan_sha256": actual_digest,
        }
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        raise
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    lint_parser = sub.add_parser("lint")
    lint_parser.add_argument("--root", required=True)
    plan_parser = sub.add_parser("plan")
    plan_parser.add_argument("--root", required=True)
    plan_parser.add_argument("--output", required=True)
    apply_parser = sub.add_parser("apply")
    apply_parser.add_argument("--root", required=True)
    apply_parser.add_argument("--plan", required=True)
    apply_parser.add_argument("--sha256", required=True)
    apply_parser.add_argument("--backup-dir")
    args = parser.parse_args(argv)
    if args.command == "lint":
        result = lint_vault(args.root)
    elif args.command == "plan":
        result = build_prune_plan(args.root)
        write_prune_plan(args.output, result)
        result = {
            "success": True,
            "plan_path": str(Path(args.output).resolve()),
            "plan_sha256": result["plan_sha256"],
            "candidate_count": len(result["candidates"]),
        }
    else:
        result = apply_prune_plan(
            args.root,
            args.plan,
            expected_sha256=args.sha256,
            backup_dir=args.backup_dir,
        )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

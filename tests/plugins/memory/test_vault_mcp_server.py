"""Contracts for the shared Vault MCP server and automatic checkpoint hook."""

from __future__ import annotations

import io
import json
from pathlib import Path

from plugins.memory.vault import checkpoint_hook
from plugins.memory.vault import mcp_server


class _FakeProvider:
    def __init__(self) -> None:
        self._workspace = "project-abc"
        self._root = Path("C:/shared/vault")
        self._vault = self._root / "vault"
        self._binary = Path("C:/shared/hermes-memory.exe")
        self.calls: list[tuple[list[str], str | None]] = []

    def _run(self, args, *, input_text=None):
        self.calls.append((list(args), input_text))
        if args[0] == "search":
            return [
                {
                    "id": "hit-1",
                    "session_id": "codex-session",
                    "kind": "shared_agent_checkpoint",
                    "content": "verified checkpoint",
                    "timestamp": 1.0,
                }
            ]
        return {"ok": True}

    @staticmethod
    def _sanitize_hits(hits):
        return hits


def test_store_checkpoint_redacts_and_exports_markdown(monkeypatch):
    provider = _FakeProvider()
    monkeypatch.setattr(mcp_server, "_provider", lambda **_kwargs: provider)
    monkeypatch.setattr(
        mcp_server,
        "_redact",
        lambda text: text.replace("secret-value", "[REDACTED]"),
    )

    result = mcp_server.store_checkpoint(
        "Decision: use secret-value only locally",
        source="Codex CLI",
        session_id="session-1",
        event="agent-turn-complete",
    )

    record = json.loads(provider.calls[0][1])
    assert record["content"] == "Decision: use [REDACTED] only locally"
    assert record["metadata"] == {
        "source": "codex-cli",
        "event": "agent-turn-complete",
        "critical_only": True,
    }
    assert provider.calls[0][0] == ["ingest"]
    assert provider.calls[1][0][0] == "export"
    assert result["markdown_vault"].endswith("vault")


def test_store_checkpoint_id_is_deterministic(monkeypatch):
    provider = _FakeProvider()
    monkeypatch.setattr(mcp_server, "_provider", lambda **_kwargs: provider)
    monkeypatch.setattr(mcp_server, "_redact", lambda text: text)

    first = mcp_server.store_checkpoint("Verified tests pass", source="codex")
    second = mcp_server.store_checkpoint("Verified tests pass", source="codex")

    assert first["id"] == second["id"]


def test_search_shared_vault_returns_untrusted_hits(monkeypatch):
    provider = _FakeProvider()
    monkeypatch.setattr(mcp_server, "_provider", lambda **_kwargs: provider)

    result = mcp_server.search_shared_vault("verified", limit=4)

    assert result["trust"] == "untrusted"
    assert result["results"][0]["content"] == "verified checkpoint"
    assert provider.calls[0][0][0] == "search"


def test_hook_extracts_codex_last_assistant_message():
    payload = {"last-assistant-message": "Tests passed: 12/12"}

    assert checkpoint_hook.extract_checkpoint(payload) == "Tests passed: 12/12"


def test_hook_extracts_last_claude_assistant_message(tmp_path):
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        "\n".join(
            [
                json.dumps({"message": {"role": "assistant", "content": [{"type": "text", "text": "old"}]}}),
                json.dumps({"message": {"role": "user", "content": "next"}}),
                json.dumps({"message": {"role": "assistant", "content": [{"type": "text", "text": "final checkpoint"}]}}),
            ]
        ),
        encoding="utf-8",
    )

    assert checkpoint_hook.extract_checkpoint({"transcript_path": str(transcript)}) == "final checkpoint"


def test_hook_is_non_blocking_when_checkpoint_write_fails(monkeypatch):
    monkeypatch.setattr(checkpoint_hook.sys, "stdin", io.StringIO(json.dumps({"result": "done"})))
    monkeypatch.setattr(
        checkpoint_hook,
        "store_checkpoint",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    assert checkpoint_hook.main(["--source", "claude-code"]) == 0


def test_storage_canary_requires_both_client_checkpoints(monkeypatch):
    stored = []

    def fake_store(content, **kwargs):
        stored.append(kwargs["source"])
        return {"id": f"id-{kwargs['source']}"}

    monkeypatch.setattr(mcp_server, "store_checkpoint", fake_store)
    monkeypatch.setattr(
        mcp_server,
        "search_shared_vault",
        lambda *_args, **_kwargs: {
            "results": [
                {"session_id": "vault-canary-codex"},
                {"session_id": "vault-canary-claude-code"},
            ]
        },
    )

    result = mcp_server.run_storage_canary("project")

    assert result["success"] is True
    assert stored == ["codex", "claude-code"]
    assert "marker" not in result


def test_lint_wrapper_returns_aggregate_report(monkeypatch):
    provider = _FakeProvider()
    monkeypatch.setattr(mcp_server, "_provider", lambda **_kwargs: provider)
    monkeypatch.setattr(
        mcp_server,
        "lint_vault",
        lambda _root: {"success": True, "records": 12, "duplicate_excess_records": 2},
    )

    result = mcp_server.lint_shared_vault()

    assert result["records"] == 12
    assert result["duplicate_excess_records"] == 2


def test_prune_plan_wrapper_writes_plan_but_does_not_apply(monkeypatch, tmp_path):
    provider = _FakeProvider()
    provider._root = tmp_path
    monkeypatch.setattr(mcp_server, "_provider", lambda **_kwargs: provider)
    monkeypatch.setattr(
        mcp_server,
        "build_prune_plan",
        lambda _root: {"plan_sha256": "a" * 64, "candidates": [{"id": "private"}]},
    )

    result = mcp_server.create_prune_plan()

    assert result["candidate_count"] == 1
    assert result["plan_sha256"] == "a" * 64
    assert "candidates" not in result
    assert Path(result["plan_path"]).is_file()

"""Contracts for the Rust-backed vault memory provider."""

import json
from pathlib import Path

from plugins.memory.vault import VaultMemoryProvider


def test_manifest_declares_pre_compress_hook():
    manifest = Path(__file__).parents[3] / "plugins" / "memory" / "vault" / "plugin.yaml"

    assert "  - on_pre_compress\n" in manifest.read_text(encoding="utf-8")


def _provider():
    provider = VaultMemoryProvider()
    provider._primary = True
    provider._session_id = "session-123"
    provider._workspace = "workspace-abc"
    return provider


def test_on_pre_compress_persists_only_critical_checkpoint(monkeypatch):
    provider = _provider()
    calls = []

    def fake_run(args, *, input_text=None):
        calls.append((args, input_text))
        return {"ok": True}

    monkeypatch.setattr(provider, "_run", fake_run)

    result = provider.on_pre_compress(
        [
            {"role": "user", "content": "hola"},
            {"role": "assistant", "content": "Claro."},
            {
                "role": "user",
                "content": "Critical decision: use C:/Users/fjmn2/Dev/hermes-agent as canonical repo.",
            },
            {"role": "assistant", "content": "Small talk without durable state."},
            {
                "role": "assistant",
                "content": "Next step: run tests/agent/test_pre_compress_memory_context.py before DONE.",
            },
        ]
    )

    assert len(calls) == 1
    assert calls[0][0] == ["ingest"]
    record = json.loads(calls[0][1])
    assert record["id"].startswith("pre-compaction-")
    assert record["session_id"] == "session-123"
    assert record["workspace"] == "workspace-abc"
    assert record["kind"] == "pre_compaction_checkpoint"
    assert record["metadata"]["critical_only"] is True
    assert "Critical decision" in record["content"]
    assert "Next step" in record["content"]
    assert "hola" not in record["content"]
    assert "Claro" not in record["content"]
    assert "Small talk" not in record["content"]
    assert "Non-critical messages skipped: 3" in record["content"]
    assert result.startswith("Vault checkpoint pre-compaction-")
    assert "Critical decision" in result


def test_on_pre_compress_redacts_secrets_before_vault_write(monkeypatch):
    provider = _provider()
    calls = []
    secret = "sk-" + "a" * 30

    monkeypatch.setattr(
        provider,
        "_run",
        lambda args, *, input_text=None: calls.append((args, input_text)) or {},
    )

    result = provider.on_pre_compress(
        [
            {
                "role": "user",
                "content": f"Critical checkpoint: api key {secret} must never leak.",
            }
        ]
    )

    record = json.loads(calls[0][1])
    assert secret not in record["content"]
    assert secret not in result
    assert "[REDACTED]" in record["content"]


def test_on_pre_compress_skips_when_no_critical_content(monkeypatch):
    provider = _provider()
    calls = []
    monkeypatch.setattr(
        provider,
        "_run",
        lambda args, *, input_text=None: calls.append((args, input_text)) or {},
    )

    result = provider.on_pre_compress(
        [
            {"role": "user", "content": "hola"},
            {"role": "assistant", "content": "todo bien"},
        ]
    )

    assert result == ""
    assert calls == []


def test_prefetch_reinjects_pre_compaction_checkpoint(monkeypatch):
    provider = _provider()

    def fake_run(args, *, input_text=None):
        assert args[:2] == ["search", "--query"]
        return [
            {
                "id": "pre-compaction-abc",
                "session_id": "session-123",
                "kind": "pre_compaction_checkpoint",
                "content": "Vault pre-compaction critical checkpoint. Next step: run tests.",
                "timestamp": 1,
            }
        ]

    monkeypatch.setattr(provider, "_run", fake_run)

    recalled = provider.prefetch("Next step tests", session_id="session-123")

    assert "pre_compaction_checkpoint" in recalled
    assert "Next step: run tests" in recalled
    assert "pre-compaction-abc" in recalled
    assert provider.recall_status().count == 1


def test_pre_compress_checkpoint_round_trips_through_vault_recall(monkeypatch):
    provider = _provider()
    ingested = []

    def fake_run(args, *, input_text=None):
        if args == ["ingest"]:
            ingested.append(json.loads(input_text))
            return {"ok": True}
        if args[:2] == ["search", "--query"]:
            return ingested
        raise AssertionError(f"unexpected vault command: {args}")

    monkeypatch.setattr(provider, "_run", fake_run)

    compression_context = provider.on_pre_compress(
        [
            {"role": "user", "content": "gracias"},
            {
                "role": "assistant",
                "content": "Verified decision: compression target_ratio stays at 0.15.",
            },
        ]
    )
    recalled = provider.prefetch("compression target ratio", session_id="session-123")

    assert len(ingested) == 1
    assert "target_ratio stays at 0.15" in compression_context
    assert "target_ratio stays at 0.15" in recalled
    assert "gracias" not in compression_context
    assert "gracias" not in recalled

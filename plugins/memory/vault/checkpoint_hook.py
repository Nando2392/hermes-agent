"""Automatic Codex/Claude checkpoint hook for the shared Rust Vault."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

# Direct hook execution starts with this directory on sys.path, not the repo.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from plugins.memory.vault.mcp_server import store_checkpoint

_MAX_TRANSCRIPT_BYTES = 512 * 1024


def _text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict) and item.get("type") in {"text", "output_text"}:
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts)


def _last_assistant_from_transcript(path_value: Any) -> str:
    if not isinstance(path_value, str) or not path_value:
        return ""
    path = Path(path_value)
    try:
        if not path.is_file():
            return ""
        with path.open("rb") as stream:
            size = path.stat().st_size
            stream.seek(max(0, size - _MAX_TRANSCRIPT_BYTES))
            raw = stream.read(_MAX_TRANSCRIPT_BYTES)
    except OSError:
        return ""
    text = raw.decode("utf-8", errors="replace")
    candidates: list[str] = []
    for line in text.splitlines():
        try:
            entry = json.loads(line)
        except (TypeError, ValueError):
            continue
        if not isinstance(entry, dict):
            continue
        message = entry.get("message") if isinstance(entry.get("message"), dict) else entry
        role = str(message.get("role") or entry.get("type") or "").lower()
        if role not in {"assistant", "assistant_message"}:
            continue
        content = _text_from_content(message.get("content"))
        if content.strip():
            candidates.append(content.strip())
    return candidates[-1] if candidates else ""


def extract_checkpoint(payload: dict[str, Any]) -> str:
    for key in (
        "last-assistant-message",
        "last_assistant_message",
        "summary",
        "result",
        "output",
    ):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return _last_assistant_from_transcript(payload.get("transcript_path"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--event", default="turn-complete")
    parser.add_argument("--forward-exe", default="")
    parser.add_argument("--forward-arg", default="")
    args, trailing = parser.parse_known_args(argv)
    raw_payload = trailing[-1] if trailing else ""
    if args.forward_exe and raw_payload:
        forward = [args.forward_exe]
        if args.forward_arg:
            forward.append(args.forward_arg)
        forward.append(raw_payload)
        try:
            subprocess.run(forward, check=False, timeout=30)
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        payload = json.loads(raw_payload) if raw_payload else json.load(sys.stdin)
    except (TypeError, ValueError):
        return 0
    if not isinstance(payload, dict):
        return 0
    content = extract_checkpoint(payload)
    if not content:
        return 0
    try:
        result = store_checkpoint(
            content,
            source=args.source,
            session_id=str(
                payload.get("session_id")
                or payload.get("session-id")
                or payload.get("turn-id")
                or ""
            ),
            workspace=str(payload.get("cwd") or "shared-agents"),
            event=str(payload.get("hook_event_name") or args.event),
        )
    except Exception as exc:
        print(f"shared vault checkpoint failed: {type(exc).__name__}", file=sys.stderr)
        return 0
    print(json.dumps({"vault_checkpoint": result["id"]}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

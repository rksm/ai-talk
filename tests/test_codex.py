"""Tests for the headless Codex app-server JSON-RPC client."""

from __future__ import annotations

import asyncio
import stat
import sys
from pathlib import Path

from ai_talk.codex import CodexAppServerClient

FAKE_CODEX_SCRIPT = """#!{python}
import json, sys

argv = sys.argv[1:]
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {{}}
    if method == "initialize":
        print(json.dumps({{"id": req_id, "result": {{"serverInfo": {{"name": "fake-codex"}}}}}}), flush=True)
    elif method == "initialized":
        continue
    elif method == "thread/start":
        print(json.dumps({{
            "id": req_id,
            "result": {{
                "thread": {{"id": "thr-12345678"}},
                "model": params.get("model") or "gpt-6.3-astra",
                "reasoningEffort": "medium",
                "serviceTier": params.get("serviceTier"),
            }},
        }}), flush=True)
    elif method == "turn/start":
        print(json.dumps({{"id": req_id, "result": {{"turn": {{"id": "turn-1"}}}}}}), flush=True)
        print(json.dumps({{"method": "turn/started", "params": {{"threadId": "thr-12345678", "turn": {{"id": "turn-1"}}}}}}), flush=True)
        print(json.dumps({{"method": "item/started", "params": {{"threadId": "thr-12345678", "item": {{"id": "msg-1", "type": "agentMessage"}}}}}}), flush=True)
        reply_parts = [
            f"Args={{' '.join(argv)}}. ",
            f"Tier={{params.get('serviceTier')}}. ",
            f"Prompt={{params['input'][0]['text']}}",
        ]
        for part in reply_parts:
            print(json.dumps({{"method": "item/agentMessage/delta", "params": {{"threadId": "thr-12345678", "itemId": "msg-1", "delta": part}}}}), flush=True)
        print(json.dumps({{"method": "item/completed", "params": {{"threadId": "thr-12345678", "item": {{"id": "msg-1", "type": "agentMessage", "text": "".join(reply_parts)}}}}}}), flush=True)
        print(json.dumps({{"method": "turn/completed", "params": {{"threadId": "thr-12345678", "turn": {{"id": "turn-1", "status": "completed"}}}}}}), flush=True)
"""


def test_codex_client_fast_and_streaming(tmp_path: Path) -> None:
    fake_bin = tmp_path / "fake-codex"
    fake_bin.write_text(FAKE_CODEX_SCRIPT.format(python=sys.executable), encoding="utf-8")
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

    async def scenario() -> None:
        client = CodexAppServerClient(
            cwd=tmp_path,
            model="gpt-6.3-astra",
            fast=True,
            effort="low",
            permission_mode="full-access",
            command=str(fake_bin),
        )
        info = await client.start()
        assert info.thread_id == "thr-12345678"
        assert info.model == "gpt-6.3-astra"
        assert info.service_tier == "fast"

        deltas: list[str] = []
        full = await client.ask("Hello Codex!", on_delta=deltas.append)
        assert len(deltas) == 3
        assert "-c service_tier=fast app-server" in full
        assert "Tier=fast." in full
        assert "Prompt=Hello Codex!" in full
        await client.close()

    asyncio.run(scenario())

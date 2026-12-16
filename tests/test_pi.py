"""Exercise Pi's RPC lifecycle through a real subprocess with a fake server."""

import asyncio
import json
import stat
import sys
from pathlib import Path

import pytest

from ai_talk.config import DEFAULT_VOICE_INSTRUCTIONS
from ai_talk.pi import PiRPCClient

FAKE_PI = r'''
import json, sys

def emit(event):
    print(json.dumps(event), flush=True)

def message(text, reason="stop"):
    emit({"type": "message_start", "message": {"role": "assistant"}})
    emit({"type": "message_end", "message": {
        "role": "assistant", "content": [{"type": "text", "text": text}],
        "stopReason": reason, "errorMessage": "provider unavailable",
    }})

for raw in sys.stdin:
    req = json.loads(raw)
    command = req["type"]
    if command == "extension_ui_response":
        assert req["cancelled"] is True
        message("Dialog cancelled.")
        emit({"type": "agent_settled", "aborted": False})
        continue
    response = {"type": "response", "id": req["id"], "command": command, "success": True}
    if command == "get_state":
        response["data"] = {"sessionId": "session-123", "model": {"provider": "test", "id": "model"}, "thinkingLevel": "off"}
        emit(response)
    elif command == "abort":
        emit({"type": "agent_settled", "aborted": True})
        emit(response)
    elif command == "prompt":
        text = req["message"]
        if text == "exit":
            sys.exit(7)
        if text == "reject":
            emit({**response, "success": False, "error": "invalid prompt"})
            continue
        if text == "handled":
            emit({**response, "data": {"disposition": "handled"}})
            continue
        # Events can precede command acknowledgement.
        if text == "wait":
            emit(response)
            emit({"type": "tool_execution_start", "toolName": "read"})
            continue
        if text == "dialog":
            emit(response)
            emit({"type": "extension_ui_request", "id": "dialog-1", "method": "confirm", "title": "Trust project?"})
            continue
        if text in ("failure", "retry"):
            message("", "error")
            emit({"type": "agent_end", "messages": [], "willRetry": text == "retry"})
            if text == "retry":
                emit({"type": "auto_retry_start", "errorMessage": "provider unavailable"})
                message("Recovered.")
                emit({"type": "auto_retry_end", "success": True})
        elif text == "fallback":
            message("Completed without deltas.")
        else:
            emit({"type": "message_start", "message": {"role": "assistant"}})
            emit({"type": "message_update", "assistantMessageEvent": {"type": "thinking_delta", "delta": "private reasoning"}})
            for delta in ["Hello ", "world!\u2028"]:
                emit({"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": delta}})
            emit({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "Hello world!\u2028"}]}})
            emit({"type": "tool_execution_start", "toolName": "read"})
            message(json.dumps(sys.argv[1:]))
        emit({"type": "agent_settled", "aborted": False})
        emit(response)
'''


@pytest.fixture
def pi_client(tmp_path: Path):
    executable = tmp_path / "fake-pi"
    executable.write_text(f"#!{sys.executable}\n" + FAKE_PI)
    executable.chmod(executable.stat().st_mode | stat.S_IEXEC)
    return PiRPCClient(
        cwd=tmp_path, command=str(executable), model="test/model", effort="none",
        instructions=DEFAULT_VOICE_INSTRUCTIONS, resume_session="existing-session",
    )


def test_pi_streaming_and_configuration(pi_client):
    async def scenario():
        try:
            info = await pi_client.start()
            assert info.thread_id == "session-123"
            assert info.model == "test/model"
            assert info.effort == "off"
            deltas, tools = [], []
            reply = await asyncio.wait_for(pi_client.ask("hello", on_delta=deltas.append, on_tool=tools.append), 3)
            assert deltas[:2] == ["Hello ", "world!\u2028"]
            assert "private reasoning" not in reply
            assert reply == "".join(deltas)
            assert tools == ["calling read"]
            assert json.loads(deltas[2]) == [
                "--mode", "rpc", "--model", "test/model", "--thinking", "off",
                "--append-system-prompt", DEFAULT_VOICE_INSTRUCTIONS,
                "--session", "existing-session",
            ]
            # Repeated prompts reuse the same subprocess/session.
            assert await pi_client.ask("fallback", on_delta=lambda _: None) == "Completed without deltas."
        finally:
            await pi_client.close()
    asyncio.run(scenario())


@pytest.mark.parametrize("prompt, expected", [
    ("failure", "provider unavailable"), ("reject", "invalid prompt"), ("exit", "stdout closed"),
])
def test_pi_errors(pi_client, prompt, expected):
    async def scenario():
        try:
            await pi_client.start()
            with pytest.raises(RuntimeError, match=expected):
                await asyncio.wait_for(pi_client.ask(prompt, on_delta=lambda _: None), 3)
        finally:
            await pi_client.close()
    asyncio.run(scenario())


def test_pi_retry_handled_prompt_and_extension_dialog(pi_client):
    async def scenario():
        try:
            await pi_client.start()
            for prompt, expected in [("retry", "Recovered."), ("handled", ""), ("dialog", "Dialog cancelled.")]:
                reply = await asyncio.wait_for(pi_client.ask(prompt, on_delta=lambda _: None), 3)
                assert reply == expected
        finally:
            await pi_client.close()
    asyncio.run(scenario())


def test_pi_interrupt_then_next_turn(pi_client):
    async def scenario():
        try:
            await pi_client.start()
            started = asyncio.Event()
            turn = asyncio.create_task(pi_client.ask("wait", on_delta=lambda _: None, on_tool=lambda _: started.set()))
            await asyncio.wait_for(started.wait(), 3)
            await asyncio.wait_for(pi_client.interrupt(), 3)
            assert await asyncio.wait_for(turn, 3) == ""
            assert await pi_client.ask("fallback", on_delta=lambda _: None) == "Completed without deltas."
        finally:
            await pi_client.close()
    asyncio.run(scenario())

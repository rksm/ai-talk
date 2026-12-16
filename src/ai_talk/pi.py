"""Pi RPC subprocess client using newline-delimited JSON commands and events."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional


@dataclass
class PiSessionInfo:
    thread_id: str
    model: str
    effort: Optional[str]
    service_tier: Optional[str] = None


class PiRPCClient:
    def __init__(
        self,
        *,
        cwd: Path,
        model: Optional[str] = None,
        effort: Optional[str] = None,
        instructions: Optional[str] = None,
        resume_session: Optional[str] = None,
        command: str = "pi",
        on_log: Optional[Callable[[str], None]] = None,
    ):
        self.cwd = cwd
        self.model = model
        self.effort = effort
        self.instructions = instructions
        self.resume_session = resume_session
        self.command = command
        self._log = on_log or (lambda _msg: None)
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._reader_task: Optional[asyncio.Task] = None
        self._stderr_task: Optional[asyncio.Task] = None
        self._pending: dict[str, asyncio.Future] = {}
        self._next_id = 0
        self._ended: Optional[str] = None
        self._ready = False
        self._turn_done: Optional[asyncio.Future] = None
        self._turn_error: Optional[str] = None
        self._on_delta: Optional[Callable[[str], None]] = None
        self._on_tool: Optional[Callable[[str], None]] = None
        self._streamed = False

    async def start(self) -> PiSessionInfo:
        argv = [self.command, "--mode", "rpc"]
        if self.model is not None:
            argv.extend(["--model", self.model])
        if self.effort is not None:
            argv.extend(["--thinking", "off" if self.effort == "none" else self.effort])
        if self.instructions is not None:
            argv.extend(["--append-system-prompt", self.instructions])
        if self.resume_session:
            argv.extend(["--session", self.resume_session])
        self._log("pi: spawning RPC subprocess")
        self._proc = await asyncio.create_subprocess_exec(
            *argv, cwd=self.cwd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=16 * 1024 * 1024,
        )
        self._reader_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._read_stderr())
        try:
            state = await asyncio.wait_for(self._request("get_state"), timeout=30)
            model = state.get("model") or {}
            self._ready = True
            return PiSessionInfo(
                thread_id=state["sessionId"],
                model="/".join(filter(None, (model.get("provider"), model.get("id")))),
                effort=state.get("thinkingLevel"),
            )
        except BaseException:
            await self.close()
            raise

    async def ask(
        self,
        text: str,
        *,
        on_delta: Callable[[str], None],
        on_tool: Optional[Callable[[str], None]] = None,
    ) -> str:
        if not self._ready or self._ended:
            raise RuntimeError(self._ended or "PiRPCClient.start() must be called before ask().")
        if self._turn_done is not None:
            raise RuntimeError("Pi already has an active turn.")
        collected: list[str] = []

        def emit(delta: str) -> None:
            collected.append(delta)
            on_delta(delta)

        self._turn_done = asyncio.get_running_loop().create_future()
        self._turn_error = None
        self._streamed = False
        self._on_delta = emit
        self._on_tool = on_tool
        try:
            result = await self._request("prompt", message=text)
            if result.get("disposition") != "handled":
                await self._turn_done
            if self._turn_error:
                raise RuntimeError(f"pi: {self._turn_error}")
            return "".join(collected)
        finally:
            if self._turn_done.done() and not self._turn_done.cancelled():
                self._turn_done.exception()  # Retrieve an exit error if prompt acceptance also failed.
            self._turn_done = None
            self._on_delta = None
            self._on_tool = None

    async def interrupt(self) -> None:
        if self._turn_done is not None and not self._ended:
            await self._request("abort")

    async def close(self) -> None:
        self._ready = False
        proc = self._proc
        if proc is not None and proc.returncode is None:
            if proc.stdin:
                proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        tasks = [task for task in (self._reader_task, self._stderr_task) if task]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._proc = None

    def _send(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("Pi RPC process is not running.")
        self._proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))

    async def _request(self, command: str, **params: Any) -> Any:
        if self._ended:
            raise RuntimeError(self._ended)
        self._next_id += 1
        req_id = str(self._next_id)
        future = asyncio.get_running_loop().create_future()
        self._pending[req_id] = future
        try:
            self._send({"id": req_id, "type": command, **params})
            assert self._proc is not None and self._proc.stdin is not None
            await self._proc.stdin.drain()
            return await future
        finally:
            self._pending.pop(req_id, None)
            if future.done() and not future.cancelled():
                future.exception()

    async def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        proc = self._proc
        reason = "Pi RPC stdout closed"
        try:
            while raw := await proc.stdout.readline():
                msg = json.loads(raw)
                if not isinstance(msg, dict):
                    raise ValueError("expected a JSON object")
                self._handle_message(msg)
        except (ValueError, OSError) as exc:
            reason = f"Pi RPC read failed: {exc}"
        finally:
            self._ended = reason
            for future in [*self._pending.values(), self._turn_done]:
                if future is not None and not future.done():
                    future.set_exception(RuntimeError(reason))

    async def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        while raw := await self._proc.stderr.readline():
            self._log(f"pi stderr: {raw.decode('utf-8', errors='replace').rstrip()}")

    def _handle_message(self, msg: dict[str, Any]) -> None:
        event = msg.get("type")
        if event == "response":
            future = self._pending.get(str(msg.get("id")))
            if future is not None and not future.done():
                if msg.get("success"):
                    future.set_result(msg.get("data") or {})
                else:
                    future.set_exception(RuntimeError(f"pi: {msg.get('error', 'command failed')}"))
        elif event == "extension_ui_request":
            method = msg.get("method")
            if method in ("select", "confirm", "input", "editor"):
                # Voice mode has no extension dialog UI. Cancel rather than leave Pi blocked.
                self._send({"type": "extension_ui_response", "id": msg["id"], "cancelled": True})
                self._status(f"Pi dialog cancelled: {msg.get('title', method)}")
            elif method == "notify":
                self._status(str(msg.get("message", "")))
            elif method == "setStatus" and msg.get("statusText"):
                self._status(str(msg["statusText"]))
        elif self._turn_done is not None:
            if event == "message_start":
                self._streamed = False
                if msg.get("message", {}).get("role") == "assistant":
                    self._turn_error = None
            elif event == "message_update":
                update = msg.get("assistantMessageEvent") or {}
                delta = update.get("delta")
                if update.get("type") == "text_delta" and isinstance(delta, str) and delta:
                    self._streamed = True
                    if self._on_delta:
                        self._on_delta(delta)
            elif event == "message_end":
                message = msg.get("message") or {}
                if message.get("role") == "assistant":
                    if not self._streamed and self._on_delta:
                        for block in message.get("content", []):
                            if block.get("type") == "text" and block.get("text"):
                                self._on_delta(block["text"])
                    if message.get("stopReason") == "error":
                        self._turn_error = message.get("errorMessage") or "model response failed"
            elif event == "tool_execution_start":
                self._status(f"calling {msg.get('toolName', 'tool')}")
            elif event == "auto_retry_start":
                self._status(f"retrying: {msg.get('errorMessage', '')}")
            elif event == "auto_retry_end" and not msg.get("success"):
                self._turn_error = msg.get("finalError") or "retries exhausted"
            elif event == "agent_settled" and not self._turn_done.done():
                self._turn_done.set_result(None)

    def _status(self, text: str) -> None:
        if self._on_tool:
            self._on_tool(text)
        else:
            self._log(text)

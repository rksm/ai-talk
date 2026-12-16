"""Headless Codex app-server JSON-RPC client (modeled on all-my-agents's codex.ts)."""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

CODEX_MODES: Dict[str, Dict[str, Any]] = {
    "full-access": {
        "approvalPolicy": "never",
        "sandboxPolicy": {"type": "dangerFullAccess"},
    },
    "auto": {
        "approvalPolicy": "on-request",
        "sandboxPolicy": {"type": "workspaceWrite"},
    },
    "read-only": {
        "approvalPolicy": "on-request",
        "sandboxPolicy": {"type": "readOnly"},
    },
    "plan": {
        "approvalPolicy": "on-request",
        "sandboxPolicy": {"type": "readOnly"},
    },
}


@dataclass
class CodexSessionInfo:
    thread_id: str
    model: str
    effort: Optional[str]
    service_tier: Optional[str]


class CodexAppServerClient:
    """Drives a headless `codex app-server` subprocess over stdio JSON-RPC."""

    def __init__(
        self,
        *,
        cwd: Path,
        model: Optional[str] = None,
        fast: bool = False,
        effort: Optional[str] = None,
        permission_mode: str = "full-access",
        instructions: Optional[str] = None,
        resume_thread_id: Optional[str] = None,
        command: str = "codex",
        on_log: Optional[Callable[[str], None]] = None,
    ):
        if permission_mode not in CODEX_MODES:
            raise ValueError(f"Unknown permission mode: {permission_mode!r}")
        self.cwd = str(cwd)
        self.model = model
        self.fast = fast
        self.effort = effort
        self.permission_mode = permission_mode
        self.instructions = instructions
        self.resume_thread_id = resume_thread_id
        self.command = command
        self._log = on_log or (lambda _msg: None)

        self._proc: Optional[asyncio.subprocess.Process] = None
        self._reader_task: Optional[asyncio.Task[None]] = None
        self._stderr_task: Optional[asyncio.Task[None]] = None
        self._tag = uuid.uuid4().hex[:8]
        self._next_id = 1
        self._pending: Dict[str, asyncio.Future[Any]] = {}

        self.thread_id: str = ""
        self._own_model: str = ""
        self._own_effort: Optional[str] = None
        self._own_service_tier: Optional[str] = None

        self._active_turn_id: Optional[str] = None
        self._writing_item_id: Optional[str] = None
        self._emitted_for_item: set[str] = set()
        self._turn_done: Optional[asyncio.Future[None]] = None
        self._on_delta: Optional[Callable[[str], None]] = None
        self._on_tool: Optional[Callable[[str], None]] = None
        self._ended: Optional[str] = None

    async def start(self) -> CodexSessionInfo:
        argv = [self.command]
        if self.fast:
            argv.extend(["-c", "service_tier=fast"])
        argv.append("app-server")

        self._log(f"codex: spawning {' '.join(argv)}")
        self._proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=self.cwd,
            env=os.environ.copy(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=16 * 1024 * 1024,  # 16 MiB lines for large tool payloads
        )
        self._reader_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._read_stderr())

        try:
            await self._request(
                "initialize",
                {
                    "clientInfo": {"name": "ai-talk", "version": "0.1.0"},
                    "capabilities": {"experimentalApi": True},
                },
            )
            self._send({"method": "initialized"})

            thread_params: Dict[str, Any] = {"cwd": self.cwd}
            if self.model is not None:
                thread_params["model"] = self.model
            if self.fast:
                thread_params["serviceTier"] = "fast"
            if self.instructions is not None:
                thread_params["developerInstructions"] = self.instructions

            if self.resume_thread_id:
                opened = await self._request(
                    "thread/resume",
                    {
                        "threadId": self.resume_thread_id,
                        "excludeTurns": True,
                        **thread_params,
                    },
                )
            else:
                opened = await self._request("thread/start", thread_params)

            self.thread_id = str(opened["thread"]["id"])
            self._own_model = str(opened.get("model") or self.model or "")
            self._own_effort = opened.get("reasoningEffort")
            self._own_service_tier = opened.get("serviceTier") or ("fast" if self.fast else None)
            return CodexSessionInfo(
                thread_id=self.thread_id,
                model=self.model or self._own_model,
                effort=self.effort or self._own_effort,
                service_tier="fast" if self.fast else self._own_service_tier,
            )
        except Exception:
            await self.close()
            raise

    async def ask(
        self,
        text: str,
        *,
        on_delta: Callable[[str], None],
        on_tool: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Send a user utterance as a turn, streaming text deltas until turn/completed."""
        if self._ended:
            raise RuntimeError(self._ended)
        if not self.thread_id:
            raise RuntimeError("CodexAppServerClient.start() must be called before ask().")

        collected: list[str] = []

        def handle_delta(chunk: str) -> None:
            collected.append(chunk)
            on_delta(chunk)

        self._on_delta = handle_delta
        self._on_tool = on_tool
        self._writing_item_id = None
        self._emitted_for_item.clear()
        loop = asyncio.get_running_loop()
        self._turn_done = loop.create_future()

        policy = CODEX_MODES[self.permission_mode]
        effective_model = self.model or self._own_model
        effective_effort = self.effort if self.effort is not None else self._own_effort
        settings: Dict[str, Any] = {
            "model": effective_model,
            "reasoning_effort": effective_effort,
            "developer_instructions": None,
        }
        turn_params: Dict[str, Any] = {
            "threadId": self.thread_id,
            "input": [{"type": "text", "text": text}],
            "model": effective_model,
            "effort": effective_effort,
            "approvalPolicy": policy["approvalPolicy"],
            "sandboxPolicy": policy["sandboxPolicy"],
            "collaborationMode": {
                "mode": "plan" if self.permission_mode == "plan" else "default",
                "settings": settings,
            },
        }
        if self.fast:
            turn_params["serviceTier"] = "fast"

        try:
            result = await self._request("turn/start", turn_params)
            turn_obj = result.get("turn") if isinstance(result, dict) else None
            if isinstance(turn_obj, dict) and turn_obj.get("id"):
                self._active_turn_id = str(turn_obj["id"])
            await self._turn_done
            return "".join(collected)
        finally:
            self._active_turn_id = None
            self._writing_item_id = None
            self._on_delta = None
            self._on_tool = None
            self._turn_done = None

    async def interrupt(self) -> None:
        """Interrupt the currently running Codex turn (e.g. on user barge-in)."""
        turn_id = self._active_turn_id
        if not turn_id or not self.thread_id or self._ended:
            return
        try:
            await self._request(
                "turn/interrupt",
                {"threadId": self.thread_id, "turnId": turn_id},
            )
        except Exception as exc:
            self._log(f"codex: interrupt error: {exc}")

    async def close(self) -> None:
        proc = self._proc
        self._proc = None
        for task in (self._reader_task, self._stderr_task):
            if task and not task.done():
                task.cancel()
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()

    def _send(self, payload: Dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("Codex app-server process is not running.")
        data = (json.dumps(payload) + "\n").encode("utf-8")
        self._proc.stdin.write(data)

    async def _request(self, method: str, params: Dict[str, Any]) -> Any:
        if self._ended:
            raise RuntimeError(self._ended)
        req_id = f"{self._tag}-{self._next_id}"
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[req_id] = fut
        self._send({"id": req_id, "method": method, "params": params})
        if self._proc and self._proc.stdin:
            await self._proc.stdin.drain()
        return await fut

    async def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                raw = await self._proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    self._log(f"codex: non-json stdout: {line[:120]}")
                    continue
                self._handle_message(msg)
        finally:
            code = await self._proc.wait() if self._proc else None
            self._ended = f"codex app-server exited (code {code})"
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(RuntimeError(self._ended))
            self._pending.clear()
            if self._turn_done and not self._turn_done.done():
                self._turn_done.set_exception(RuntimeError(self._ended))

    async def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        while True:
            raw = await self._proc.stderr.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                self._log(f"codex stderr: {line}")

    def _handle_message(self, msg: Dict[str, Any]) -> None:
        method = msg.get("method")
        if method is None:
            req_id = str(msg.get("id"))
            fut = self._pending.pop(req_id, None)
            if fut is None or fut.done():
                return
            if "error" in msg and msg["error"] is not None:
                err = msg["error"]
                err_msg = err.get("message") if isinstance(err, dict) else str(err)
                fut.set_exception(RuntimeError(f"codex: {err_msg}"))
            else:
                fut.set_result(msg.get("result"))
            return

        params = msg.get("params") or {}

        # Server-initiated JSON-RPC requests carry an `id` and expect a response.
        if "id" in msg and msg["id"] is not None:
            self._handle_server_request(msg["id"], method, params)
            return

        # Ignore notifications belonging to sub-agent threads.
        msg_thread = params.get("threadId")
        if msg_thread is not None and self.thread_id and str(msg_thread) != self.thread_id:
            return

        if method == "turn/started":
            turn = params.get("turn") or {}
            if turn.get("id"):
                self._active_turn_id = str(turn["id"])

        elif method == "item/started":
            item = params.get("item") or {}
            itype = item.get("type")
            if itype == "agentMessage":
                if item.get("id"):
                    self._writing_item_id = str(item["id"])
            elif itype in ("commandExecution", "fileChange", "mcpToolCall", "webSearch"):
                if self._on_tool:
                    self._on_tool(_format_tool_status(item))

        elif method == "item/agentMessage/delta":
            delta = params.get("delta")
            if isinstance(delta, str) and delta and self._on_delta:
                item_id = params.get("itemId") or self._writing_item_id
                if item_id:
                    self._emitted_for_item.add(str(item_id))
                self._on_delta(delta)

        elif method == "item/completed":
            item = params.get("item") or {}
            if item.get("type") == "agentMessage":
                item_id = str(item.get("id") or "")
                text = item.get("text")
                # Fallback if Codex sent a completed agentMessage without streaming deltas.
                if (
                    isinstance(text, str)
                    and text
                    and item_id not in self._emitted_for_item
                    and self._on_delta
                ):
                    self._on_delta(text)
                if item_id == self._writing_item_id:
                    self._writing_item_id = None

        elif method == "turn/completed":
            turn = params.get("turn") or {}
            status = turn.get("status")
            err = turn.get("error")
            if self._turn_done and not self._turn_done.done():
                if status == "failed" and err:
                    err_msg = err.get("message") if isinstance(err, dict) else str(err)
                    self._turn_done.set_exception(RuntimeError(f"codex turn failed: {err_msg}"))
                else:
                    self._turn_done.set_result(None)

        elif method == "error":
            err = params.get("error") or params
            will_retry = params.get("willRetry", False)
            self._log(f"codex error (willRetry={will_retry}): {err}")
            if not will_retry and self._turn_done and not self._turn_done.done():
                err_msg = err.get("message") if isinstance(err, dict) else str(err)
                self._turn_done.set_exception(RuntimeError(f"codex error: {err_msg}"))

    def _handle_server_request(self, req_id: Any, method: str, params: Dict[str, Any]) -> None:
        self._log(f"codex server request: {method}")
        if method in (
            "item/commandExecution/requestApproval",
            "item/fileChange/requestApproval",
            "applyPatchApproval",
            "execCommandApproval",
        ):
            decision = "accept" if self.permission_mode == "full-access" else "decline"
            self._send({"id": req_id, "result": {"decision": decision}})
        elif method == "item/tool/requestUserInput":
            self._send({"id": req_id, "result": {"answers": {}}})
        else:
            self._send(
                {
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unsupported client request: {method}"},
                }
            )


def _format_tool_status(item: Dict[str, Any]) -> str:
    itype = item.get("type", "tool")
    if itype == "commandExecution":
        cmd = item.get("command") or item.get("parsedCmd") or ""
        if isinstance(cmd, list):
            cmd = " ".join(str(x) for x in cmd)
        cmd = str(cmd).strip()
        if len(cmd) > 64:
            cmd = cmd[:61] + "..."
        return f"running: {cmd}" if cmd else "running command"
    if itype == "fileChange":
        return "editing files"
    if itype == "mcpToolCall":
        tool = item.get("tool") or item.get("name") or "mcp"
        return f"calling {tool}"
    if itype == "webSearch":
        query = item.get("query") or ""
        return f"searching: {query}" if query else "searching web"
    return str(itype)

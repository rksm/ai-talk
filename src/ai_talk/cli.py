"""Interactive voice conversation CLI tying together AssemblyAI, agents, and streaming speech."""

from __future__ import annotations

import asyncio
import re
import select
import shutil
import sys
import termios
import time
import tty
import unicodedata
from contextlib import contextmanager
from typing import Iterator, List, Optional

from .assemblyai_tts import AssemblyAITTS
from .codex import CodexAppServerClient
from .config import TalkConfig, parse_args, resolve_assemblyai_api_key
from .pi import PiRPCClient
from .stretch import SPEED_STEP
from .stt import AssemblyAIRealtimeSTT, listen_hands_free, record_push_to_talk
from .text_chunker import SpeechChunker
from .tts import StreamingCaramelTTS


class _KeyReader:
    """Async single-keypress reader using POSIX cbreak mode."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._fd = sys.stdin.fileno()
        self._old_settings: Optional[list] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def start(self) -> None:
        if not sys.stdin.isatty():
            return
        self._old_settings = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        self._loop = asyncio.get_running_loop()
        self._loop.add_reader(self._fd, self._on_readable)

    def stop(self) -> None:
        if self._loop is not None:
            try:
                self._loop.remove_reader(self._fd)
            except Exception:
                pass
            self._loop = None
        if self._old_settings is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)
            except Exception:
                pass
            self._old_settings = None

    @contextmanager
    def suspended(self) -> Iterator[None]:
        """Temporarily restore normal cooked terminal mode (for typed input)."""
        self.stop()
        try:
            yield
        finally:
            self.start()

    def flush(self) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def next_key(self) -> str:
        return await self._queue.get()

    def _on_readable(self) -> None:
        try:
            ch = sys.stdin.read(1)
        except OSError:
            return
        if not ch:
            return
        # Swallow CSI escape sequences (arrow keys, etc.) so Esc stays distinct.
        if ch == "\x1b":
            while select.select([self._fd], [], [], 0.005)[0]:
                sys.stdin.read(1)
        self._queue.put_nowait(ch)


_status_text = ""


def _write_status(msg: str) -> None:
    global _status_text
    # Return to the first row of the previous update, including soft wraps.
    width = shutil.get_terminal_size().columns
    rows = column = 0
    for char in _status_text:
        if char == "\n":
            rows += 1
            column = 0
        elif not unicodedata.combining(char):
            cells = 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
            if column + cells > width:
                rows += 1
                column = 0
            column += cells
    up = f"\x1b[{rows}A" if rows else ""
    sys.stderr.write(f"\r{up}\x1b[J{msg}")
    sys.stderr.flush()
    _status_text = re.sub(r"\x1b\[[0-9;]*m", "", msg)


def _clear_status() -> None:
    _write_status("")


class TalkSession:
    def __init__(self, cfg: TalkConfig):
        self.cfg = cfg
        self._log = (
            (lambda m: sys.stderr.write(f"\x1b[2m[{m}]\x1b[0m\n"))
            if cfg.verbose
            else (lambda _m: None)
        )
        self.agent_name = "Pi" if cfg.agent == "pi" else "Codex"
        agent_options = dict(
            cwd=cfg.cwd,
            model=cfg.model,
            effort=cfg.effort,
            instructions=cfg.instructions,
            on_log=self._log,
        )
        if cfg.agent == "pi":
            self.agent = PiRPCClient(
                **agent_options, resume_session=cfg.resume, command=cfg.pi_command,
            )
        else:
            self.agent = CodexAppServerClient(
                **agent_options, fast=cfg.fast, permission_mode=cfg.permission_mode,
                resume_thread_id=cfg.resume, command=cfg.codex_command,
            )
        self.tts: StreamingCaramelTTS | AssemblyAITTS | None = None
        if not cfg.no_tts and cfg.tts_model == "caramel-2":
            self.tts = StreamingCaramelTTS(
                voice=cfg.voice,
                tone=cfg.tone,
                steps=cfg.steps,
                seed=cfg.seed,
                device=cfg.device,
                compile_model=cfg.compile_tts,
                weights_dir=cfg.weights_dir,
                speaker_device=cfg.speaker_device,
                gain=cfg.gain,
                speed=cfg.speed,
                on_log=self._log,
            )
        self.stt: Optional[AssemblyAIRealtimeSTT] = None
        self._key_source = "unused"

    async def start(self) -> None:
        needs_stt = self.cfg.text is None
        remote_tts = not self.cfg.no_tts and self.cfg.tts_model != "caramel-2"
        if needs_stt or remote_tts:
            api_key, source = resolve_assemblyai_api_key(explicit_key=self.cfg.assemblyai_key)
            if not api_key:
                raise RuntimeError(
                    "No AssemblyAI API key found. Add one in Freestyle, set ASSEMBLYAI_API_KEY, "
                    "or pass --assemblyai-key."
                )
            self._key_source = source
            if remote_tts:
                self.tts = AssemblyAITTS(self.cfg, api_key)
            if needs_stt:
                self.stt = AssemblyAIRealtimeSTT(
                    api_key=api_key,
                    speech_model=self.cfg.stt_model,
                    languages=self.cfg.languages,
                    keyterms=self.cfg.keyterms,
                    on_log=self._log,
                )

        local_tts = isinstance(self.tts, StreamingCaramelTTS)
        tts_status = " & loading Caramel-2" if local_tts else ""
        _write_status(f"Starting headless {self.agent_name}{tts_status}...")
        t0 = time.perf_counter()

        if local_tts:
            session_info, tts_device = await asyncio.gather(
                self.agent.start(), asyncio.to_thread(self.tts.load)
            )
        else:
            session_info = await self.agent.start()
            tts_device = self.cfg.tts_model if remote_tts else "disabled"
        _clear_status()

        tier_label = " [fast]" if session_info.service_tier == "fast" else ""
        effort_label = f" effort={session_info.effort}" if session_info.effort else ""
        if self.tts is not None:
            tone = f", tone={self.cfg.tone}" if local_tts else ""
            tts_device += f" (voice={self.cfg.voice}{tone}, speed={self.tts.player.speed:.2g}x)"
        sys.stderr.write(
            f"\x1b[1mai-talk ready\x1b[0m ({time.perf_counter() - t0:.1f}s)\n"
            f"  {self.agent_name}:  {session_info.model}{tier_label}{effort_label} "
            f"(mode={self.cfg.permission_mode}, session={session_info.thread_id})\n"
            f"  TTS:    {tts_device}\n"
        )
        if needs_stt:
            mode_str = "hands-free (AssemblyAI end_of_turn)" if self.cfg.hands_free else "press Space/Enter to talk"
            sys.stderr.write(
                f"  STT:    {self.cfg.stt_model} (key: {self._key_source}) · {mode_str}\n"
            )
            sys.stderr.write(
                "  Keys:   Space/Enter = talk or interrupt · >/< = speed (= reset) · t = type · q / Ctrl-C = quit\n\n"
            )
        else:
            sys.stderr.write("\n")
        sys.stderr.flush()

    def _handle_speed_key(self, ch: str, *, inline: bool = False) -> bool:
        """Apply >/< (and +/-/=) playback speed adjustments. Returns True if handled."""
        if self.tts is None:
            return False
        if ch in (">", "+"):
            new_speed = self.tts.player.adjust_speed(SPEED_STEP)
        elif ch in ("<", "-"):
            new_speed = self.tts.player.adjust_speed(-SPEED_STEP)
        elif ch == "=":
            new_speed = self.tts.player.set_speed(1.0)
        else:
            return False
        if inline:
            sys.stderr.write(f" \x1b[2m[speed: {new_speed:.2g}x]\x1b[0m")
            sys.stderr.flush()
        else:
            _write_status(f"Playback speed: {new_speed:.2g}x")
        return True

    async def close(self) -> None:
        if self.tts is not None:
            self.tts.close()
        await self.agent.close()

    async def run_turn(
        self,
        user_text: str,
        *,
        keys: Optional[_KeyReader] = None,
    ) -> bool:
        """Send `user_text` to the agent and stream its reply to stdout and TTS.

        Returns True if the user barged in (interrupted), False if the turn finished normally.
        """
        chunker = SpeechChunker()
        gen = self.tts.begin_turn() if self.tts is not None else 0
        interrupted = False
        first_token = True

        def on_delta(delta: str) -> None:
            nonlocal first_token
            if first_token:
                _clear_status()
                sys.stdout.write(f"\x1b[1;36m{self.agent_name}:\x1b[0m ")
                first_token = False
            sys.stdout.write(delta)
            sys.stdout.flush()
            if self.tts is not None:
                for chunk in chunker.feed(delta):
                    self.tts.enqueue(gen, chunk)

        def on_tool(status: str) -> None:
            if first_token:
                _write_status(f"\x1b[2m[{status}]\x1b[0m")
            else:
                sys.stderr.write(f"\n\x1b[2m[{status}]\x1b[0m\n")
                sys.stderr.flush()

        _write_status("\x1b[2mThinking...\x1b[0m")

        async def run_agent_and_tts() -> None:
            try:
                await self.agent.ask(user_text, on_delta=on_delta, on_tool=on_tool)
            finally:
                if self.tts is not None and not interrupted:
                    for tail in chunker.flush():
                        self.tts.enqueue(gen, tail)
                    self.tts.mark_turn_end(gen)
            if self.tts is not None and not interrupted:
                await self.tts.wait_turn_done()

        turn_task = asyncio.create_task(run_agent_and_tts())
        key_task: Optional[asyncio.Task[str]] = None
        if keys is not None:
            keys.flush()
            key_task = asyncio.create_task(self._wait_barge_in(keys))

        try:
            waiters = {turn_task} | ({key_task} if key_task is not None else set())
            done, _ = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            if key_task is not None and key_task in done and not turn_task.done():
                key = key_task.result()
                interrupted = True
                if self.tts is not None:
                    self.tts.cancel()
                await self.agent.interrupt()
                turn_task.cancel()
                try:
                    await turn_task
                except (asyncio.CancelledError, Exception):
                    pass
                _clear_status()
                sys.stdout.write("\n\x1b[33m[interrupted]\x1b[0m\n")
                sys.stdout.flush()
                if key in ("q", "\x03"):
                    raise KeyboardInterrupt()
                return key in (" ", "\r", "\n")

            if key_task is not None and not key_task.done():
                key_task.cancel()
            await turn_task
            _clear_status()
            if not first_token:
                sys.stdout.write("\n\n")
                sys.stdout.flush()
            return False
        finally:
            if key_task is not None and not key_task.done():
                key_task.cancel()

    async def _wait_barge_in(self, keys: _KeyReader) -> str:
        while True:
            ch = await keys.next_key()
            if self._handle_speed_key(ch, inline=True):
                continue
            if ch in (" ", "\r", "\n", "\x1b", "q", "\x03"):
                return ch

    async def run_interactive(self) -> None:
        assert self.stt is not None
        keys = _KeyReader()
        keys.start()
        try:
            if self.cfg.hands_free:
                await self._loop_hands_free(keys)
            else:
                await self._loop_toggle(keys)
        finally:
            _clear_status()
            keys.stop()

    async def _loop_toggle(self, keys: _KeyReader) -> None:
        assert self.stt is not None
        start_recording_now = False
        while True:
            if not start_recording_now:
                speed_hint = f" · {self.tts.player.speed:.2g}x" if self.tts is not None else ""
                _write_status(
                    f"Ready — Space/Enter to talk (>/< speed{speed_hint} · t = type · q = quit)"
                )
                ch = await keys.next_key()
                if self._handle_speed_key(ch, inline=False):
                    continue
                if ch in ("q", "\x03"):
                    return
                if ch == "t":
                    _clear_status()
                    with keys.suspended():
                        try:
                            typed = await asyncio.to_thread(input, "\x1b[1;32mYou:\x1b[0m ")
                        except EOFError:
                            return
                    if typed.strip():
                        start_recording_now = await self.run_turn(typed.strip(), keys=keys)
                    continue
                if ch not in (" ", "\r", "\n"):
                    continue
            start_recording_now = False

            stop_event = asyncio.Event()
            _write_status("\x1b[1;31m● Recording...\x1b[0m (press Space/Enter to send, Esc to cancel)")
            cancelled = False

            async def watch_stop() -> None:
                nonlocal cancelled
                while not stop_event.is_set():
                    ch = await keys.next_key()
                    if ch in (" ", "\r", "\n"):
                        stop_event.set()
                        return
                    if ch == "\x1b":
                        cancelled = True
                        stop_event.set()
                        return
                    if ch in ("q", "\x03"):
                        cancelled = True
                        stop_event.set()
                        raise KeyboardInterrupt()

            stop_task = asyncio.create_task(watch_stop())
            try:
                transcript = await record_push_to_talk(
                    self.stt,
                    stop_event,
                    mic_device=self.cfg.mic_device,
                    on_partial=lambda t: _write_status(f"\x1b[1;31m●\x1b[0m {t}"),
                )
            finally:
                stop_event.set()
                if not stop_task.done():
                    stop_task.cancel()
                try:
                    await stop_task
                except asyncio.CancelledError:
                    pass

            _clear_status()
            if cancelled or not transcript.strip():
                if not cancelled:
                    sys.stderr.write("\x1b[2m(no speech detected)\x1b[0m\n")
                continue

            sys.stdout.write(f"\x1b[1;32mYou:\x1b[0m {transcript}\n")
            sys.stdout.flush()
            start_recording_now = await self.run_turn(transcript, keys=keys)

    async def _loop_hands_free(self, keys: _KeyReader) -> None:
        assert self.stt is not None
        while True:
            cancel_event = asyncio.Event()
            _write_status("\x1b[32m● Listening (hands-free)...\x1b[0m (speak anytime · t = type · q = quit)")
            typed_prompt: Optional[str] = None
            quit_now = False

            async def watch_keys() -> None:
                nonlocal typed_prompt, quit_now
                while not cancel_event.is_set():
                    ch = await keys.next_key()
                    if self._handle_speed_key(ch, inline=False):
                        continue
                    if ch in ("q", "\x03"):
                        quit_now = True
                        cancel_event.set()
                        return
                    if ch == "t":
                        cancel_event.set()
                        typed_prompt = ""
                        return

            key_task = asyncio.create_task(watch_keys())
            try:
                transcript = await listen_hands_free(
                    self.stt,
                    cancel_event,
                    mic_device=self.cfg.mic_device,
                    vad_threshold=self.cfg.vad_threshold,
                    prebuffer_ms=self.cfg.vad_prebuffer_ms,
                    turn_silence_ms=self.cfg.turn_silence_ms,
                    on_speech_start=lambda: _write_status("\x1b[1;31m● Hearing speech...\x1b[0m"),
                    on_partial=lambda t: _write_status(f"\x1b[1;31m●\x1b[0m {t}"),
                )
            finally:
                cancel_event.set()
                if not key_task.done():
                    key_task.cancel()
                try:
                    await key_task
                except asyncio.CancelledError:
                    pass

            _clear_status()
            if quit_now:
                return
            if typed_prompt is not None:
                with keys.suspended():
                    try:
                        typed = await asyncio.to_thread(input, "\x1b[1;32mYou:\x1b[0m ")
                    except EOFError:
                        return
                if typed.strip():
                    await self.run_turn(typed.strip(), keys=keys)
                continue

            if not transcript.strip():
                continue

            sys.stdout.write(f"\x1b[1;32mYou:\x1b[0m {transcript}\n")
            sys.stdout.flush()
            await self.run_turn(transcript, keys=keys)


async def _async_main(cfg: TalkConfig) -> int:
    session = TalkSession(cfg)
    try:
        await session.start()
        if cfg.text is not None:
            sys.stdout.write(f"\x1b[1;32mYou:\x1b[0m {cfg.text}\n")
            sys.stdout.flush()
            keys = _KeyReader() if sys.stdin.isatty() else None
            if keys is not None:
                keys.start()
            try:
                await session.run_turn(cfg.text, keys=keys)
            finally:
                if keys is not None:
                    keys.stop()
        else:
            await session.run_interactive()
        return 0
    except KeyboardInterrupt:
        _clear_status()
        sys.stderr.write("\nBye!\n")
        return 0
    finally:
        await session.close()


def main(argv: Optional[List[str]] = None) -> None:
    cfg = parse_args(argv)
    try:
        code = asyncio.run(_async_main(cfg))
    except KeyboardInterrupt:
        code = 0
    except Exception as exc:
        _clear_status()
        sys.stderr.write(f"error: {exc}\n")
        code = 1
    sys.exit(code)

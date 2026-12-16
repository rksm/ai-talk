"""AssemblyAI STT 3.7 Realtime Agent streaming client (mirroring Freestyle)."""

from __future__ import annotations

import asyncio
import collections
import json
from typing import Callable, Deque, Dict, List, Optional
from urllib.parse import urlencode

import websockets

from .audio import (
    CAPTURE_CHUNK_BYTES,
    CAPTURE_CHUNK_MS,
    CAPTURE_SAMPLE_RATE,
    AudioRecorder,
    pcm16_rms,
)
from .config import DEFAULT_STT_MODEL

STREAMING_URL = "wss://streaming.assemblyai.com/v3/ws"
COMMIT_TIMEOUT_S = 5.0
INACTIVITY_TIMEOUT_S = 30

# Languages accepted by AssemblyAI STT 3.7 Realtime and Universal-3.6 Pro.
STREAMING_LANGUAGES = frozenset(
    (
        "af ar yue ca da nl en et fi fr gl de he hi it ja "
        "ko zh mr no nn fa pt ro ru es sv tr ur vi xh zu"
    ).split()
)


def build_streaming_url(
    speech_model: str = DEFAULT_STT_MODEL,
    languages: Optional[List[str]] = None,
    keyterms: Optional[List[str]] = None,
    inactivity_timeout: int = INACTIVITY_TIMEOUT_S,
    base_url: str = STREAMING_URL,
    turn_silence_ms: Optional[int] = None,
) -> str:
    """Build the AssemblyAI v3 streaming WebSocket URL with query parameters."""
    model_name = speech_model.split("/", 1)[-1]
    params: Dict[str, str] = {
        "speech_model": model_name,
        "encoding": "pcm_s16le",
        "sample_rate": str(CAPTURE_SAMPLE_RATE),
        "inactivity_timeout": str(inactivity_timeout),
    }
    if turn_silence_ms is not None:
        params["min_turn_silence"] = str(turn_silence_ms)
        params["max_turn_silence"] = str(turn_silence_ms)
    if model_name.startswith("universal-streaming"):
        params["format_turns"] = "true"
    else:
        valid_codes = [c for c in (languages or []) if c in STREAMING_LANGUAGES]
        if valid_codes:
            params["language_codes"] = json.dumps(valid_codes)
    if keyterms:
        cleaned = [t.strip() for t in keyterms if t and len(t.strip()) <= 50][:100]
        if cleaned:
            params["keyterms_prompt"] = json.dumps(cleaned)
    return f"{base_url}?{urlencode(params)}"


class AssemblyAIRealtimeSTT:
    """One-session-per-utterance streaming client for AssemblyAI v3 WebSocket STT."""

    def __init__(
        self,
        api_key: str,
        speech_model: str = DEFAULT_STT_MODEL,
        languages: Optional[List[str]] = None,
        keyterms: Optional[List[str]] = None,
        base_url: str = STREAMING_URL,
        on_log: Optional[Callable[[str], None]] = None,
    ):
        self.api_key = api_key
        self.speech_model = speech_model
        self.languages = languages or []
        self.keyterms = keyterms or []
        self.base_url = base_url
        self._log = on_log or (lambda _msg: None)

    async def transcribe_stream(
        self,
        audio_iter,
        stop_event: asyncio.Event,
        *,
        auto_endpoint: bool = False,
        on_partial: Optional[Callable[[str], None]] = None,
        initial_chunks: Optional[List[bytes]] = None,
        turn_silence_ms: Optional[int] = None,
    ) -> str:
        """Stream PCM audio chunks to AssemblyAI and return the finalized transcript.

        - In toggle/push-to-talk mode (`auto_endpoint=False`), streams audio until
          `stop_event` is set, sends `{"type": "Terminate"}`, and waits for
          `{"type": "Termination"}` (with a 5 s timeout).
        - In hands-free mode (`auto_endpoint=True`), also ends automatically when
          AssemblyAI emits a `Turn` with `end_of_turn=True` and non-empty text.
        """
        url = build_streaming_url(
            speech_model=self.speech_model,
            languages=self.languages,
            keyterms=self.keyterms,
            base_url=self.base_url,
            turn_silence_ms=turn_silence_ms if auto_endpoint else None,
        )
        turns: Dict[int, str] = {}
        commit_requested = False
        termination_done = asyncio.Event()
        auto_turn_done = asyncio.Event()
        error_msg: Optional[str] = None

        def current_text() -> str:
            return " ".join(turns[k] for k in sorted(turns)).strip()

        async with websockets.connect(
            url,
            additional_headers={"Authorization": self.api_key},
            max_size=2**20,
        ) as ws:
            self._log(f"stt: connected ({self.speech_model})")

            async def receiver() -> None:
                nonlocal error_msg
                try:
                    async for raw in ws:
                        if isinstance(raw, bytes):
                            continue
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        mtype = msg.get("type")
                        if mtype == "Turn":
                            transcript = msg.get("transcript") or ""
                            turn_order = msg.get("turn_order")
                            if transcript and turn_order is not None:
                                turns[int(turn_order)] = transcript
                                text = current_text()
                                if on_partial and not commit_requested:
                                    on_partial(text)
                            if auto_endpoint and msg.get("end_of_turn") and current_text():
                                auto_turn_done.set()
                        elif mtype == "Termination":
                            termination_done.set()
                            return
                        elif mtype == "Error":
                            error_msg = str(msg.get("error") or "AssemblyAI error")
                            self._log(f"stt: server error: {error_msg}")
                except websockets.ConnectionClosed as exc:
                    if not commit_requested and exc.code not in (1000, 1001):
                        detail = error_msg or exc.reason or f"code {exc.code}"
                        raise RuntimeError(f"AssemblyAI closed the session: {detail}") from exc
                    termination_done.set()

            async def sender() -> None:
                nonlocal commit_requested
                if initial_chunks:
                    for chunk in initial_chunks:
                        if stop_event.is_set() or auto_turn_done.is_set():
                            break
                        await ws.send(chunk)

                async for chunk in audio_iter:
                    if stop_event.is_set() or auto_turn_done.is_set():
                        break
                    await ws.send(chunk)

                commit_requested = True
                try:
                    await ws.send(json.dumps({"type": "Terminate"}))
                except websockets.ConnectionClosed:
                    termination_done.set()

            recv_task = asyncio.create_task(receiver())
            send_task = asyncio.create_task(sender())
            try:
                # Wait until either the user stops recording, auto_endpoint fires, or sender finishes.
                stop_wait = asyncio.create_task(stop_event.wait())
                auto_wait = asyncio.create_task(auto_turn_done.wait())
                done, pending = await asyncio.wait(
                    {send_task, recv_task, stop_wait, auto_wait},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in (stop_wait, auto_wait):
                    if not task.done():
                        task.cancel()

                if recv_task in done and recv_task.exception():
                    send_task.cancel()
                    raise recv_task.exception()  # type: ignore[misc]

                # Ensure sender sends Terminate and exits.
                if not send_task.done():
                    stop_event.set()
                    try:
                        await asyncio.wait_for(send_task, timeout=1.5)
                    except (asyncio.TimeoutError, asyncio.CancelledError):
                        send_task.cancel()
                        commit_requested = True
                        try:
                            await ws.send(json.dumps({"type": "Terminate"}))
                        except Exception:
                            pass

                # Wait for Termination frame (0.5-1.1s in live tests, capped at 5s).
                if not recv_task.done():
                    try:
                        await asyncio.wait_for(termination_done.wait(), timeout=COMMIT_TIMEOUT_S)
                    except asyncio.TimeoutError:
                        self._log("stt: timed out waiting for Termination; using transcript so far")
                    recv_task.cancel()
                    try:
                        await recv_task
                    except asyncio.CancelledError:
                        pass
            finally:
                for task in (send_task, recv_task):
                    if not task.done():
                        task.cancel()

        return current_text()


async def record_push_to_talk(
    stt: AssemblyAIRealtimeSTT,
    stop_event: asyncio.Event,
    *,
    mic_device: Optional[str] = None,
    on_partial: Optional[Callable[[str], None]] = None,
) -> str:
    """Record from mic and stream to AssemblyAI until `stop_event` is set."""
    recorder = AudioRecorder(device=mic_device, chunk_bytes=CAPTURE_CHUNK_BYTES)
    await recorder.start()

    async def stop_watcher() -> None:
        await stop_event.wait()
        await recorder.stop()

    watcher = asyncio.create_task(stop_watcher())
    try:
        return await stt.transcribe_stream(
            recorder.chunks(),
            stop_event,
            auto_endpoint=False,
            on_partial=on_partial,
        )
    finally:
        watcher.cancel()
        await recorder.stop()


async def listen_hands_free(
    stt: AssemblyAIRealtimeSTT,
    cancel_event: asyncio.Event,
    *,
    mic_device: Optional[str] = None,
    vad_threshold: float = 0.012,
    prebuffer_ms: int = 500,
    turn_silence_ms: Optional[int] = None,
    on_speech_start: Optional[Callable[[], None]] = None,
    on_partial: Optional[Callable[[str], None]] = None,
) -> str:
    """Wait locally for speech activity, then open AssemblyAI until `end_of_turn`.

    Opening AssemblyAI only once mic energy rises above `vad_threshold` (while
    prepending a 500 ms ring buffer so the first syllable is preserved) avoids
    idle WebSocket billing and inactivity disconnects.
    """
    recorder = AudioRecorder(device=mic_device, chunk_bytes=CAPTURE_CHUNK_BYTES)
    await recorder.start()
    prebuf_len = max(1, prebuffer_ms // CAPTURE_CHUNK_MS)
    ring: Deque[bytes] = collections.deque(maxlen=prebuf_len)

    async def cancel_watcher() -> None:
        await cancel_event.wait()
        await recorder.stop()

    watcher = asyncio.create_task(cancel_watcher())
    try:
        chunk_iter = recorder.chunks()
        async for chunk in chunk_iter:
            if cancel_event.is_set():
                return ""
            ring.append(chunk)
            if pcm16_rms(chunk) >= vad_threshold:
                if on_speech_start:
                    on_speech_start()
                return await stt.transcribe_stream(
                    chunk_iter,
                    cancel_event,
                    auto_endpoint=True,
                    on_partial=on_partial,
                    initial_chunks=list(ring),
                    turn_silence_ms=turn_silence_ms,
                )
        return ""
    finally:
        watcher.cancel()
        await recorder.stop()

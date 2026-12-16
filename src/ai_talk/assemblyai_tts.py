"""Stream one agent reply over an AssemblyAI TTS WebSocket."""

import asyncio
import base64
import json
import sys
import textwrap
from urllib.parse import urlencode

import numpy as np
from websockets.asyncio.client import ClientConnection, connect

from .audio import PLAYBACK_SAMPLE_RATE, StreamingAudioPlayer
from .config import TalkConfig


async def _receive(ws: ClientConnection) -> dict:
    async with asyncio.timeout(30):
        frame = json.loads(await ws.recv())
    if frame["type"] == "Error":
        raise RuntimeError(frame["error"])
    return frame


async def _next_text(ws: ClientConnection, queue: asyncio.Queue[str | None]) -> str | None:
    # Tool calls can outlast AssemblyAI's two-minute idle timeout.
    while True:
        try:
            async with asyncio.timeout(60):
                return await queue.get()
        except TimeoutError:
            await ws.send('{"type":"KeepAlive"}')


class AssemblyAITTS:
    def __init__(self, cfg: TalkConfig, api_key: str):
        params = {
            "voice_id": cfg.voice,
            "language": "english",
            "sample_rate": PLAYBACK_SAMPLE_RATE,
            "encoding": "pcm_s16le",
        }
        if cfg.tts_model != "assemblyai":
            params["model_id"] = cfg.tts_model
        self._url = "wss://tts.us.assemblyai.com/v1/ws?" + urlencode(params)
        self._key = api_key
        self.player = StreamingAudioPlayer(device=cfg.speaker_device, gain=cfg.gain, speed=cfg.speed)
        self._gen = 0
        self._task: asyncio.Task | None = None

    def begin_turn(self) -> int:
        self._gen = self.player.begin_turn()
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._task = asyncio.create_task(self._stream(self._gen, self._queue))
        return self._gen

    def enqueue(self, gen: int, text: str) -> None:
        if gen == self._gen:
            # SpeechChunker can emit a whole paragraph. Bound each billable request.
            for piece in textwrap.wrap(text, width=180, break_on_hyphens=False):
                self._queue.put_nowait(piece)

    def mark_turn_end(self, gen: int) -> None:
        if gen == self._gen:
            self._queue.put_nowait(None)

    async def wait_turn_done(self) -> None:
        assert self._task is not None
        await self._task
        await asyncio.to_thread(self.player.wait_turn_done)

    def cancel(self) -> None:
        self._gen = 0
        if self._task is not None:
            self._task.cancel()
        self.player.stop_immediately()

    def close(self) -> None:
        self.cancel()
        self.player.close()

    async def _stream(self, gen: int, queue: asyncio.Queue[str | None]) -> None:
        try:
            text = await queue.get()
            if text is None:
                return
            async with connect(
                self._url, additional_headers={"Authorization": self._key}, close_timeout=1
            ) as ws:
                if (await _receive(ws))["type"] != "Begin":
                    raise RuntimeError("Expected AssemblyAI Begin frame")
                try:
                    while text is not None:
                        await self._speak(ws, gen, text)
                        text = await _next_text(ws, queue)
                except asyncio.CancelledError:
                    await ws.send('{"type":"Cancel"}')
                    raise
                await ws.send('{"type":"Terminate"}')
        except Exception as exc:
            print(f"\nAssemblyAI TTS failed: {exc}", file=sys.stderr)
        finally:
            if gen == self._gen:
                self.player.finish_turn(gen)

    async def _speak(self, ws: ClientConnection, gen: int, text: str) -> None:
        # Cancel cannot undo charges for text already sent to synthesis.
        while self.player.pending_seconds > 0.5:
            await asyncio.sleep(0.04)
        await ws.send(json.dumps({"type": "Generate", "text": text}))
        await ws.send('{"type":"Flush"}')
        while True:
            frame = await _receive(ws)
            if frame["type"] == "FlushDone":
                return
            if frame["type"] == "Audio":
                pcm = base64.b64decode(frame["audio"], validate=True)
                samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
                self.player.enqueue(gen, samples / 32768.0)

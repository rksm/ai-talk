"""In-process Caramel-2 GPU streaming TTS worker feeding paced PipeWire playback."""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

from .audio import PLAYBACK_SAMPLE_RATE, StreamingAudioPlayer

_FADE_SAMPLES = int(PLAYBACK_SAMPLE_RATE * 0.004)  # 4 ms click-free fade
_INTER_SENTENCE_SILENCE = np.zeros(int(PLAYBACK_SAMPLE_RATE * 0.06), dtype=np.float32)


def _apply_edge_fade(samples: np.ndarray, *, fade_in: bool, fade_out: bool) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    n = arr.size
    if n == 0 or (not fade_in and not fade_out):
        return arr
    out = arr.copy()
    k = min(_FADE_SAMPLES, n // 2)
    if k > 0:
        if fade_in:
            out[:k] *= np.linspace(0.0, 1.0, k, dtype=np.float32)
        if fade_out:
            out[-k:] *= np.linspace(1.0, 0.0, k, dtype=np.float32)
    return out


class StreamingCaramelTTS:
    """Keeps Caramel-2 warm on GPU and streams queued sentences to the speaker."""

    def __init__(
        self,
        *,
        voice: str = "caramel-2-female",
        tone: str = "normal",
        steps: int = 16,
        seed: int = 697,
        device: str = "auto",
        compile_model: bool = False,
        weights_dir: Optional[Path] = None,
        speaker_device: Optional[str] = None,
        gain: float = 1.0,
        speed: float = 1.0,
        on_log: Optional[Callable[[str], None]] = None,
    ):
        self.voice = voice
        self.tone = tone
        self.steps = steps
        self.seed = seed
        self.device = device
        self.compile_model = compile_model
        self.weights_dir = weights_dir
        self._log = on_log or (lambda _msg: None)

        self.player = StreamingAudioPlayer(
            device=speaker_device, gain=gain, speed=speed
        )
        self._engine = None
        self.device_label = "unloaded"

        self._queue: queue.Queue[Optional[Tuple[int, int, Optional[str]]]] = queue.Queue()
        self._gen_lock = threading.Lock()
        self._generation = 0
        self._player_gen = 0
        self._cancel_event = threading.Event()
        self._speaking = threading.Event()
        self._turn_done_event = threading.Event()
        self._turn_done_event.set()
        self._worker: Optional[threading.Thread] = None

    @property
    def is_speaking(self) -> bool:
        return self._speaking.is_set()

    @property
    def speed(self) -> float:
        return self.player.speed

    def set_speed(self, speed: float) -> float:
        return self.player.set_speed(speed)

    def adjust_speed(self, delta: float) -> float:
        return self.player.adjust_speed(delta)

    def load(self) -> str:
        """Load Caramel-2 weights into GPU memory (call once at startup)."""
        from caramel import CaramelEngine, default_weights_dir

        weights_dir = self.weights_dir or default_weights_dir()
        if not (weights_dir / "model.safetensors").exists():
            raise RuntimeError(
                f"Caramel-2 weights not found in {weights_dir}. "
                "Run `caramel-download` once to fetch them (~2.3 GB)."
            )
        t0 = time.perf_counter()
        self._engine = CaramelEngine(
            weights_dir=weights_dir,
            device=self.device,
            compile_model=self.compile_model,
        )
        self.device_label = self._engine.device_label
        self._log(f"tts: loaded {self.device_label} in {time.perf_counter() - t0:.2f}s")
        self._worker = threading.Thread(target=self._run_worker, name="caramel-tts", daemon=True)
        self._worker.start()
        return self.device_label

    def begin_turn(self) -> int:
        """Start a new playback generation and return its ID."""
        with self._gen_lock:
            self._generation += 1
            gen = self._generation
            self._player_gen = self.player.begin_turn()
            self._cancel_event.clear()
            self._turn_done_event.clear()
            self._drain_queue_locked()
        return gen

    def enqueue(self, gen: int, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        with self._gen_lock:
            if gen != self._generation:
                return
            self._queue.put((gen, self._player_gen, cleaned))

    def mark_turn_end(self, gen: int) -> None:
        """Signal that no more text chunks will be enqueued for `gen`."""
        with self._gen_lock:
            if gen != self._generation:
                self._turn_done_event.set()
                return
            self._queue.put((gen, self._player_gen, None))

    async def wait_turn_done(self) -> None:
        await asyncio.to_thread(self._wait_turn_done_sync)

    def _wait_turn_done_sync(self) -> None:
        self._turn_done_event.wait()
        self.player.wait_turn_done()

    def cancel(self) -> None:
        """Immediately stop synthesizing and playing audio (for barge-in)."""
        with self._gen_lock:
            self._generation += 1
            self._cancel_event.set()
            self._drain_queue_locked()
        self.player.stop_immediately()
        self._speaking.clear()
        self._turn_done_event.set()

    def close(self) -> None:
        self.cancel()
        self._queue.put(None)
        if self._worker is not None:
            self._worker.join(timeout=2.0)
        self.player.close()

    def _drain_queue_locked(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _is_stale(self, gen: int) -> bool:
        return self._cancel_event.is_set() or gen != self._generation

    def _run_worker(self) -> None:
        assert self._engine is not None
        active_gen: Optional[int] = None
        utterance_idx = 0

        while True:
            item = self._queue.get()
            if item is None:
                self.player.stop_immediately()
                return

            gen, pgen, text = item
            if self._is_stale(gen):
                continue

            if text is None:
                self.player.finish_turn(pgen)
                active_gen = None
                self._speaking.clear()
                self._turn_done_event.set()
                continue

            if active_gen != gen:
                active_gen = gen
                utterance_idx = 0

            self._speaking.set()
            t0 = time.perf_counter()
            first_chunk = True
            prev_chunk: Optional[np.ndarray] = None
            seed = self.seed + (utterance_idx % 17)
            utterance_idx += 1

            try:
                for chunk in self._engine.stream(
                    text,
                    voice=self.voice,
                    seed=seed,
                    steps=self.steps,
                    style=self.tone,
                ):
                    if self._is_stale(gen):
                        prev_chunk = None
                        break
                    if first_chunk:
                        self._log(
                            f"tts: first audio in {(time.perf_counter() - t0) * 1000:.0f}ms "
                            f"for {text[:50]!r}"
                        )
                    if prev_chunk is not None:
                        if not self.player.enqueue(pgen, prev_chunk):
                            prev_chunk = None
                            break
                    if first_chunk:
                        prev_chunk = _apply_edge_fade(chunk, fade_in=True, fade_out=False)
                        first_chunk = False
                    else:
                        prev_chunk = chunk

                if prev_chunk is not None and not self._is_stale(gen):
                    self.player.enqueue(
                        pgen, _apply_edge_fade(prev_chunk, fade_in=False, fade_out=True)
                    )
                    self.player.enqueue(pgen, _INTER_SENTENCE_SILENCE)
            except Exception as exc:
                self._log(f"tts: error synthesizing {text[:40]!r}: {exc}")

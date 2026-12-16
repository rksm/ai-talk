"""Low-latency Linux audio capture and paced streaming playback with live speed control."""

from __future__ import annotations

import asyncio
import queue
import shutil
import subprocess
import threading
import time
from typing import AsyncIterator, Optional, Tuple

import numpy as np

from .stretch import RubberBandTimeStretcher, clamp_speed

CAPTURE_SAMPLE_RATE = 16000
CAPTURE_CHANNELS = 1
CAPTURE_SAMPLE_WIDTH = 2  # int16 (s16le)
CAPTURE_CHUNK_MS = 100
CAPTURE_CHUNK_BYTES = (
    CAPTURE_SAMPLE_RATE * CAPTURE_CHANNELS * CAPTURE_SAMPLE_WIDTH * CAPTURE_CHUNK_MS // 1000
)  # 3200 bytes = 100ms

PLAYBACK_SAMPLE_RATE = 48000
PLAYBACK_CHANNELS = 1
_PLAYBACK_FRAME_SAMPLES = int(PLAYBACK_SAMPLE_RATE * 0.04)  # 40 ms frames for live speed updates
_MAX_BUFFER_AHEAD_S = 0.06  # Keep ~60 ms ahead of playback so >/< applies within ~80 ms


def pcm16_rms(chunk: bytes) -> float:
    """Compute normalized RMS amplitude (0.0..1.0) for mono signed 16-bit LE PCM."""
    if len(chunk) < 2:
        return 0.0
    usable = len(chunk) - (len(chunk) % 2)
    samples = np.frombuffer(chunk[:usable], dtype="<i2").astype(np.float32) / 32768.0
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


def _capture_command(device: Optional[str] = None) -> list[str]:
    if shutil.which("pacat"):
        cmd = [
            "pacat",
            "--record",
            "--raw",
            f"--rate={CAPTURE_SAMPLE_RATE}",
            f"--channels={CAPTURE_CHANNELS}",
            "--format=s16le",
            "--latency-msec=40",
            "--client-name=ai-talk",
            "--stream-name=ai-talk-mic",
        ]
        if device:
            cmd.append(f"--device={device}")
        return cmd
    if shutil.which("pw-record"):
        cmd = [
            "pw-record",
            f"--rate={CAPTURE_SAMPLE_RATE}",
            f"--channels={CAPTURE_CHANNELS}",
            "--format=s16",
            "--latency=40ms",
            "-",
        ]
        if device:
            cmd.insert(1, f"--target={device}")
        return cmd
    raise RuntimeError(
        "No supported audio capture binary found (expected `pacat` or `pw-record` on PATH)."
    )


def _playback_command(device: Optional[str] = None) -> list[str]:
    if shutil.which("pacat"):
        cmd = [
            "pacat",
            "--playback",
            "--raw",
            f"--rate={PLAYBACK_SAMPLE_RATE}",
            f"--channels={PLAYBACK_CHANNELS}",
            "--format=float32le",
            "--latency-msec=40",
            "--client-name=ai-talk",
            "--stream-name=ai-talk-speaker",
        ]
        if device:
            cmd.append(f"--device={device}")
        return cmd
    if shutil.which("pw-play"):
        cmd = [
            "pw-play",
            f"--rate={PLAYBACK_SAMPLE_RATE}",
            f"--channels={PLAYBACK_CHANNELS}",
            "--format=f32",
            "--latency=40ms",
            "-",
        ]
        if device:
            cmd.insert(1, f"--target={device}")
        return cmd
    raise RuntimeError(
        "No supported audio playback binary found (expected `pacat` or `pw-play` on PATH)."
    )


class AudioRecorder:
    """Async raw 16 kHz mono s16le microphone capture."""

    def __init__(self, device: Optional[str] = None, chunk_bytes: int = CAPTURE_CHUNK_BYTES):
        self.device = device
        self.chunk_bytes = chunk_bytes
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._stopped = False

    async def start(self) -> None:
        self._stopped = False
        cmd = _capture_command(self.device)
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    async def chunks(self) -> AsyncIterator[bytes]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("AudioRecorder.start() must be called before chunks().")
        stdout = self._proc.stdout
        while not self._stopped:
            try:
                data = await stdout.readexactly(self.chunk_bytes)
            except asyncio.IncompleteReadError as exc:
                if exc.partial:
                    yield exc.partial
                break
            yield data

    async def stop(self) -> None:
        self._stopped = True
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()


class StreamingAudioPlayer:
    """Paced 48 kHz mono float32 audio player with live pitch-preserving speed control.

    Raw PCM chunks are queued by the TTS synthesizer and stretched frame-by-frame
    (40 ms slices) on a dedicated playback thread, pacing PipeWire writes to keep
    only ~60 ms buffered ahead so live speed changes (`>` / `<`) take effect
    almost immediately and barge-in stops audio cleanly.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        gain: float = 1.0,
        speed: float = 1.0,
    ):
        self.device = device
        self.gain = float(gain)
        self._speed = clamp_speed(speed)
        self._speed_lock = threading.Lock()

        self._proc_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[bytes]] = None

        self._gen_lock = threading.Lock()
        self._generation = 0
        self._pending_samples = 0
        self._cancel_event = threading.Event()
        self._turn_done_event = threading.Event()
        self._turn_done_event.set()
        self._queue: queue.Queue[Optional[Tuple[int, Optional[np.ndarray]]]] = queue.Queue()
        self._pump = threading.Thread(
            target=self._run_pump, name="audio-playback", daemon=True
        )
        self._pump.start()

    @property
    def speed(self) -> float:
        with self._speed_lock:
            return self._speed

    def set_speed(self, speed: float) -> float:
        with self._speed_lock:
            self._speed = clamp_speed(speed)
            return self._speed

    def adjust_speed(self, delta: float) -> float:
        with self._speed_lock:
            self._speed = clamp_speed(self._speed + delta)
            return self._speed

    @property
    def pending_seconds(self) -> float:
        with self._gen_lock:
            return self._pending_samples / PLAYBACK_SAMPLE_RATE / self.speed

    def begin_turn(self) -> int:
        with self._gen_lock:
            self._generation += 1
            gen = self._generation
            self._cancel_event.clear()
            self._turn_done_event.clear()
            self._drain_queue_locked()
        return gen

    def enqueue(self, gen: int, samples: np.ndarray) -> bool:
        if samples.size == 0:
            return True
        with self._gen_lock:
            if gen != self._generation or self._cancel_event.is_set():
                return False
            self._pending_samples += samples.size
            self._queue.put((gen, np.asarray(samples, dtype=np.float32)))
            return True

    def finish_turn(self, gen: int) -> None:
        with self._gen_lock:
            if gen != self._generation or self._cancel_event.is_set():
                self._turn_done_event.set()
                return
            self._queue.put((gen, None))

    def wait_turn_done(self) -> None:
        self._turn_done_event.wait()

    def stop_immediately(self) -> None:
        """Abort current playback immediately (for barge-in / interrupt)."""
        with self._gen_lock:
            self._generation += 1
            self._cancel_event.set()
            self._drain_queue_locked()
        with self._proc_lock:
            self._cleanup_proc_locked(kill=True)
        self._turn_done_event.set()

    def close(self) -> None:
        self.stop_immediately()
        self._queue.put(None)
        self._pump.join(timeout=2.0)

    def _drain_queue_locked(self) -> None:
        self._pending_samples = 0
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _is_stale(self, gen: int) -> bool:
        return self._cancel_event.is_set() or gen != self._generation

    def _ensure_proc_locked(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        cmd = _playback_command(self.device)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        return self._proc

    def _write_raw(self, samples: np.ndarray) -> bool:
        if samples.size == 0:
            return True
        arr = np.asarray(samples, dtype=np.float32)
        if self.gain != 1.0:
            arr = np.clip(arr * self.gain, -0.99, 0.99)
        raw = arr.astype("<f4", copy=False).tobytes()
        with self._proc_lock:
            proc = self._ensure_proc_locked()
            stdin = proc.stdin
            if stdin is None:
                return False
            try:
                stdin.write(raw)
                stdin.flush()
                return True
            except (BrokenPipeError, OSError, ValueError):
                self._cleanup_proc_locked(kill=True)
                return False

    def _drain_proc(self) -> None:
        with self._proc_lock:
            proc = self._proc
            self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def _cleanup_proc_locked(self, kill: bool) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            if kill:
                proc.kill()
            else:
                proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def _run_pump(self) -> None:
        stretcher: Optional[RubberBandTimeStretcher] = None
        active_gen: Optional[int] = None
        play_until = 0.0

        try:
            while True:
                item = self._queue.get()
                if item is None:
                    with self._proc_lock:
                        self._cleanup_proc_locked(kill=True)
                    return

                gen, samples = item
                if self._is_stale(gen):
                    continue

                if samples is None:
                    if active_gen == gen:
                        if stretcher is not None:
                            tail = stretcher.flush()
                            if tail.size > 0 and not self._is_stale(gen):
                                self._write_raw(tail)
                        self._drain_proc()
                        active_gen = None
                    self._turn_done_event.set()
                    continue

                if active_gen != gen:
                    active_gen = gen
                    play_until = 0.0
                    if stretcher is None:
                        stretcher = RubberBandTimeStretcher(
                            sample_rate=PLAYBACK_SAMPLE_RATE,
                            initial_speed=self.speed,
                        )
                    else:
                        stretcher.reset(self.speed)

                assert stretcher is not None
                for offset in range(0, samples.size, _PLAYBACK_FRAME_SAMPLES):
                    if self._is_stale(gen):
                        with self._proc_lock:
                            self._cleanup_proc_locked(kill=True)
                        active_gen = None
                        break
                    frame = samples[offset : offset + _PLAYBACK_FRAME_SAMPLES]
                    stretched = stretcher.process(frame, speed=self.speed)
                    if stretched.size == 0:
                        continue
                    if not self._write_raw(stretched):
                        break
                    # Don't count network gaps as time spent playing audio.
                    now = time.monotonic()
                    play_until = max(play_until, now) + stretched.size / PLAYBACK_SAMPLE_RATE
                    ahead = play_until - now
                    if ahead > _MAX_BUFFER_AHEAD_S:
                        # Interruptible sleep keeps PipeWire fed without building a long backlog.
                        if self._cancel_event.wait(ahead - (_MAX_BUFFER_AHEAD_S * 0.5)):
                            with self._proc_lock:
                                self._cleanup_proc_locked(kill=True)
                            active_gen = None
                            break
                with self._gen_lock:
                    if gen == self._generation:
                        self._pending_samples -= samples.size
        finally:
            if stretcher is not None:
                stretcher.close()

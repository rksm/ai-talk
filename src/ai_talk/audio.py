"""Low-latency Linux audio capture and streaming playback via PipeWire / PulseAudio."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import threading
from typing import AsyncIterator, Optional

import numpy as np

CAPTURE_SAMPLE_RATE = 16000
CAPTURE_CHANNELS = 1
CAPTURE_SAMPLE_WIDTH = 2  # int16 (s16le)
CAPTURE_CHUNK_MS = 100
CAPTURE_CHUNK_BYTES = (
    CAPTURE_SAMPLE_RATE * CAPTURE_CHANNELS * CAPTURE_SAMPLE_WIDTH * CAPTURE_CHUNK_MS // 1000
)  # 3200 bytes = 100ms

PLAYBACK_SAMPLE_RATE = 48000
PLAYBACK_CHANNELS = 1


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
    """Thread-safe streaming 48 kHz mono float32 audio player with instant stop."""

    def __init__(self, device: Optional[str] = None, gain: float = 1.0):
        self.device = device
        self.gain = float(gain)
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[bytes]] = None

    def _ensure_started_locked(self) -> subprocess.Popen[bytes]:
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

    def write(self, samples: np.ndarray) -> bool:
        """Write float32 mono samples to the playback stream. Returns False if stopped/closed."""
        if samples.size == 0:
            return True
        arr = np.asarray(samples, dtype=np.float32)
        if self.gain != 1.0:
            arr = np.clip(arr * self.gain, -0.99, 0.99)
        raw = arr.astype("<f4", copy=False).tobytes()
        with self._lock:
            proc = self._ensure_started_locked()
            stdin = proc.stdin
            if stdin is None:
                return False
            try:
                stdin.write(raw)
                stdin.flush()
                return True
            except (BrokenPipeError, OSError, ValueError):
                self._cleanup_locked(kill=True)
                return False

    def drain(self) -> None:
        """Close stdin and wait for queued audio to finish playing naturally."""
        with self._lock:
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

    def stop_immediately(self) -> None:
        """Kill playback immediately (for barge-in / interrupt)."""
        with self._lock:
            self._cleanup_locked(kill=True)

    def _cleanup_locked(self, kill: bool) -> None:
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

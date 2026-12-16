"""Tests for real-time pitch-preserving time stretching and live speed control."""

from __future__ import annotations

import time
import numpy as np

from ai_talk.audio import PLAYBACK_SAMPLE_RATE, StreamingAudioPlayer
from ai_talk.config import parse_args
from ai_talk.stretch import (
    MAX_SPEED,
    MIN_SPEED,
    RubberBandTimeStretcher,
    clamp_speed,
)


def test_clamp_speed_and_cli_flag() -> None:
    assert clamp_speed(0.1) == MIN_SPEED
    assert clamp_speed(9.9) == MAX_SPEED
    assert clamp_speed(1.2000000001) == 1.2

    cfg = parse_args(["--speed", "1.4"])
    assert cfg.speed == 1.4


def test_rubberband_constant_and_dynamic_midstream_speed() -> None:
    sr = PLAYBACK_SAMPLE_RATE
    t = np.arange(sr * 2, dtype=np.float32) / sr
    tone = 0.25 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)

    stretcher = RubberBandTimeStretcher(sample_rate=sr, initial_speed=1.0)
    try:
        # 1 s at 1.0x (~48k samples) + 1 s at 2.0x (~24k samples) => ~72k samples total.
        pieces = []
        frame = 1920  # 40 ms
        for off in range(0, tone.size, frame):
            speed = 1.0 if off < sr else 2.0
            pieces.append(stretcher.process(tone[off : off + frame], speed=speed))
        pieces.append(stretcher.flush())
        out = np.concatenate(pieces)
    finally:
        stretcher.close()

    expected = int(sr * 1.5)
    assert abs(out.size - expected) < int(sr * 0.12)
    rms = float(np.sqrt(np.mean(out * out)))
    assert rms > 0.12

    # Verify pitch stayed near 220 Hz (not 440 Hz chipmunk!) during the 2.0x second half.
    second_half = out[-sr // 4 :]
    freqs = np.fft.rfftfreq(second_half.size, d=1.0 / sr)
    peak_hz = float(freqs[int(np.argmax(np.abs(np.fft.rfft(second_half))))])
    assert 200.0 <= peak_hz <= 240.0


def test_player_live_speed_change_mid_playback(monkeypatch) -> None:
    """Verify StreamingAudioPlayer dynamically shortens playback when speed increases mid-turn."""
    written: list[np.ndarray] = []

    player = StreamingAudioPlayer(gain=1.0, speed=1.0)
    monkeypatch.setattr(player, "_write_raw", lambda arr: (written.append(arr.copy()) or True))
    monkeypatch.setattr(player, "_drain_proc", lambda: None)

    try:
        gen = player.begin_turn()
        sr = PLAYBACK_SAMPLE_RATE
        # Enqueue 1.2s of audio up front (simulating fast GPU synthesis).
        t = np.arange(int(sr * 1.2), dtype=np.float32) / sr
        audio = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        for off in range(0, audio.size, 15360):
            player.enqueue(gen, audio[off : off + 15360])
        player.finish_turn(gen)

        # Wait ~200ms into playback, then crank speed to 2.0x live!
        time.sleep(0.2)
        assert player.adjust_speed(1.0) == 2.0
        player.wait_turn_done()
    finally:
        player.close()

    total_samples = sum(chunk.size for chunk in written)
    # ~0.2s played at 1.0x + ~1.0s played at 2.0x (~0.5s output) => ~0.7s (~33.6k samples), well under 1.2s (57.6k).
    assert total_samples < int(PLAYBACK_SAMPLE_RATE * 0.95)
    assert total_samples > int(PLAYBACK_SAMPLE_RATE * 0.55)

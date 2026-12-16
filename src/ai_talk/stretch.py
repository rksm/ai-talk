"""Real-time pitch-preserving playback speed adjustment via librubberband."""

from __future__ import annotations

import ctypes
import os
from typing import Optional

import numpy as np

MIN_SPEED = 0.5
MAX_SPEED = 2.5
SPEED_STEP = 0.1

_RB_OPTION_PROCESS_REALTIME = 0x00000001
_RB_OPTION_FORMANT_PRESERVED = 0x01000000
_RB_OPTION_ENGINE_FINER = 0x20000000

_c_float_p = ctypes.POINTER(ctypes.c_float)
_c_float_pp = ctypes.POINTER(_c_float_p)


def clamp_speed(speed: float) -> float:
    clamped = max(MIN_SPEED, min(MAX_SPEED, float(speed)))
    return round(clamped, 2)


def _load_rubberband(lib_path: Optional[str] = None) -> ctypes.CDLL:
    candidates = []
    if lib_path:
        candidates.append(lib_path)
    env_path = os.environ.get("RUBBERBAND_LIB")
    if env_path:
        candidates.append(env_path)
    candidates.extend(["librubberband.so.3", "librubberband.so"])

    last_err: Optional[Exception] = None
    for candidate in candidates:
        try:
            lib = ctypes.CDLL(candidate)
            break
        except OSError as exc:
            last_err = exc
    else:
        raise RuntimeError(
            f"Could not load librubberband (tried {candidates}): {last_err}"
        ) from last_err

    lib.rubberband_new.argtypes = [
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.rubberband_new.restype = ctypes.c_void_p
    lib.rubberband_delete.argtypes = [ctypes.c_void_p]
    lib.rubberband_reset.argtypes = [ctypes.c_void_p]
    lib.rubberband_set_time_ratio.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.rubberband_set_max_process_size.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    lib.rubberband_get_preferred_start_pad.argtypes = [ctypes.c_void_p]
    lib.rubberband_get_preferred_start_pad.restype = ctypes.c_uint
    lib.rubberband_get_start_delay.argtypes = [ctypes.c_void_p]
    lib.rubberband_get_start_delay.restype = ctypes.c_uint
    lib.rubberband_process.argtypes = [
        ctypes.c_void_p,
        _c_float_pp,
        ctypes.c_uint,
        ctypes.c_int,
    ]
    lib.rubberband_available.argtypes = [ctypes.c_void_p]
    lib.rubberband_available.restype = ctypes.c_int
    lib.rubberband_retrieve.argtypes = [
        ctypes.c_void_p,
        _c_float_pp,
        ctypes.c_uint,
    ]
    lib.rubberband_retrieve.restype = ctypes.c_uint
    return lib


class RubberBandTimeStretcher:
    """Streaming mono float32 pitch-preserving time stretcher.

    Supports changing `speed` dynamically on every frame without clicks or pitch shift.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        initial_speed: float = 1.0,
        max_block_size: int = 4096,
        lib_path: Optional[str] = None,
    ):
        self.sample_rate = int(sample_rate)
        self.max_block_size = int(max_block_size)
        self._lib = _load_rubberband(lib_path)
        self._speed = clamp_speed(initial_speed)
        opts = (
            _RB_OPTION_PROCESS_REALTIME
            | _RB_OPTION_ENGINE_FINER
            | _RB_OPTION_FORMANT_PRESERVED
        )
        self._state = self._lib.rubberband_new(
            self.sample_rate, 1, opts, 1.0 / self._speed, 1.0
        )
        if not self._state:
            raise RuntimeError("rubberband_new() returned NULL")
        self._lib.rubberband_set_max_process_size(self._state, self.max_block_size)
        self._primed = False
        self._skip_remaining = 0

    def reset(self, speed: Optional[float] = None) -> None:
        if not self._state:
            return
        self._lib.rubberband_reset(self._state)
        if speed is not None:
            self._speed = clamp_speed(speed)
            self._lib.rubberband_set_time_ratio(self._state, 1.0 / self._speed)
        self._primed = False
        self._skip_remaining = 0

    def set_speed(self, speed: float) -> float:
        new_speed = clamp_speed(speed)
        if new_speed != self._speed and self._state:
            self._speed = new_speed
            self._lib.rubberband_set_time_ratio(self._state, 1.0 / new_speed)
        return self._speed

    def process(self, samples: np.ndarray, speed: Optional[float] = None) -> np.ndarray:
        if not self._state or samples.size == 0:
            return np.empty(0, dtype=np.float32)
        if speed is not None:
            self.set_speed(speed)
        if not self._primed:
            self._prime()

        arr = np.ascontiguousarray(samples, dtype=np.float32)
        pieces = []
        for offset in range(0, arr.size, self.max_block_size):
            block = arr[offset : offset + self.max_block_size]
            out = self._process_block(block, final=0)
            if out.size > 0:
                pieces.append(out)
        if not pieces:
            return np.empty(0, dtype=np.float32)
        return self._trim_delay(np.concatenate(pieces))

    def flush(self) -> np.ndarray:
        if not self._state or not self._primed:
            return np.empty(0, dtype=np.float32)
        empty = np.empty(0, dtype=np.float32)
        out = self._trim_delay(self._process_block(empty, final=1))
        self.reset(self._speed)
        return out

    def close(self) -> None:
        if self._state:
            self._lib.rubberband_delete(self._state)
            self._state = None

    def _prime(self) -> None:
        self._primed = True
        pad = int(self._lib.rubberband_get_preferred_start_pad(self._state))
        self._skip_remaining = int(self._lib.rubberband_get_start_delay(self._state))
        if pad > 0:
            zeros = np.zeros(pad, dtype=np.float32)
            for offset in range(0, pad, self.max_block_size):
                self._process_block(zeros[offset : offset + self.max_block_size], final=0)

    def _process_block(self, block: np.ndarray, final: int) -> np.ndarray:
        ptrs = (_c_float_p * 1)(block.ctypes.data_as(_c_float_p))
        self._lib.rubberband_process(self._state, ptrs, block.size, final)
        avail = int(self._lib.rubberband_available(self._state))
        if avail <= 0:
            return np.empty(0, dtype=np.float32)
        out = np.empty(avail, dtype=np.float32)
        out_ptrs = (_c_float_p * 1)(out.ctypes.data_as(_c_float_p))
        got = int(self._lib.rubberband_retrieve(self._state, out_ptrs, avail))
        return out[:got]

    def _trim_delay(self, samples: np.ndarray) -> np.ndarray:
        if self._skip_remaining <= 0 or samples.size == 0:
            return samples
        if samples.size <= self._skip_remaining:
            self._skip_remaining -= samples.size
            return np.empty(0, dtype=np.float32)
        trimmed = samples[self._skip_remaining :]
        self._skip_remaining = 0
        return trimmed

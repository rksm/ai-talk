"""Configuration, CLI parsing, and AssemblyAI API key resolution."""

from __future__ import annotations

import argparse
import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from .stretch import MAX_SPEED, MIN_SPEED, clamp_speed

DEFAULT_STT_MODEL = "assemblyai-stt-3-7-realtime-agent"
DEFAULT_FREESTYLE_DB = Path("~/.config/Freestyle/freestyle.db").expanduser()
DEFAULT_ENV_FILE = Path("~/.config/ai-talk/env").expanduser()

DEFAULT_VOICE_INSTRUCTIONS = """\
You are participating in a live spoken voice conversation with the user.
Your text responses are streamed directly to a text-to-speech engine and played aloud.
Guidelines for spoken replies:
- Be concise, direct, and conversational. Lead with the answer.
- Avoid markdown tables, heavy formatting, raw URLs, long file paths, or walls of code unless the user asks for them.
- When you perform tool calls, edits, or shell commands, briefly summarize the result in plain spoken language.
- Write out numbers or symbols naturally when clarity helps, and use normal punctuation so phrasing sounds natural when read aloud.
"""

VOICES = ("caramel-2-female", "caramel-2-male")
TONES = ("normal", "thinking", "happy", "excited", "serious", "shout")
PERMISSION_MODES = ("full-access", "auto", "read-only", "plan")


@dataclass
class TalkConfig:
    agent: str = "codex"
    pi_command: str = "pi"
    model: Optional[str] = None
    fast: bool = False
    effort: Optional[str] = None
    permission_mode: str = "full-access"
    cwd: Path = field(default_factory=lambda: Path.cwd())
    resume: Optional[str] = None
    instructions: Optional[str] = DEFAULT_VOICE_INSTRUCTIONS
    codex_command: str = "codex"

    hands_free: bool = False
    turn_silence_ms: Optional[int] = None
    stt_model: str = DEFAULT_STT_MODEL
    languages: List[str] = field(default_factory=list)
    keyterms: List[str] = field(default_factory=list)
    assemblyai_key: Optional[str] = None
    vad_threshold: float = 0.012
    vad_prebuffer_ms: int = 500

    tts_model: str = "caramel-2"
    voice: str = "caramel-2-female"
    tone: str = "normal"
    steps: int = 16
    seed: int = 697
    device: str = "auto"
    compile_tts: bool = False
    weights_dir: Optional[Path] = None
    gain: float = 1.0
    speed: float = 1.0

    mic_device: Optional[str] = None
    speaker_device: Optional[str] = None

    text: Optional[str] = None
    no_tts: bool = False
    verbose: bool = False


def _read_key_from_freestyle_db(db_path: Path) -> Optional[str]:
    """Read the AssemblyAI API key from Freestyle's SQLite database (read-only)."""
    if not db_path.exists():
        return None
    con: Optional[sqlite3.Connection] = None
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
        row = con.execute(
            "SELECT key FROM api_keys WHERE provider = ? LIMIT 1",
            ("assemblyai",),
        ).fetchone()
        if row and isinstance(row[0], str) and row[0].strip():
            return row[0].strip()
    except sqlite3.Error:
        return None
    finally:
        if con is not None:
            con.close()
    return None


def _read_key_from_env_file(path: Path) -> Optional[str]:
    """Parse ASSEMBLYAI_API_KEY from a simple KEY=VALUE env file."""
    if not path.is_file():
        return None
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == "ASSEMBLYAI_API_KEY":
                cleaned = val.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    except OSError:
        return None
    return None


def resolve_assemblyai_api_key(
    explicit_key: Optional[str] = None,
    freestyle_db: Optional[Path] = None,
    env_files: Optional[List[Path]] = None,
) -> Tuple[Optional[str], str]:
    """Resolve the AssemblyAI API key.

    Priority:
      1. Explicit CLI flag (--assemblyai-key)
      2. Freestyle's SQLite database (~/.config/Freestyle/freestyle.db)
      3. ASSEMBLYAI_API_KEY environment variable
      4. .env in current working directory / ~/.config/ai-talk/env
    """
    if explicit_key and explicit_key.strip():
        return explicit_key.strip(), "--assemblyai-key"

    db_path = freestyle_db if freestyle_db is not None else DEFAULT_FREESTYLE_DB
    db_key = _read_key_from_freestyle_db(db_path)
    if db_key:
        return db_key, f"Freestyle ({db_path})"

    env_key = os.environ.get("ASSEMBLYAI_API_KEY", "").strip()
    if env_key:
        return env_key, "ASSEMBLYAI_API_KEY"

    candidates = env_files if env_files is not None else [Path.cwd() / ".env", DEFAULT_ENV_FILE]
    for path in candidates:
        file_key = _read_key_from_env_file(path)
        if file_key:
            return file_key, str(path)

    return None, "missing"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-talk",
        description=(
            "Talk to a headless Codex or Pi agent via AssemblyAI STT 3.7 Realtime Agent "
            "and streaming Caramel-2 or AssemblyAI text-to-speech."
        ),
    )

    agent = parser.add_argument_group("Agent")
    agent.add_argument(
        "--agent",
        choices=("codex", "pi"),
        default="codex",
        help="Agent backend (default: codex).",
    )
    agent.add_argument(
        "--pi-command",
        default="pi",
        help="Path or name of the Pi binary (default: pi).",
    )
    agent.add_argument(
        "-m",
        "--model",
        default=None,
        help="Model override (Pi accepts provider/model; defaults to the agent configuration).",
    )
    agent.add_argument(
        "--fast",
        action="store_true",
        help="Enable Codex fast mode (service_tier=fast).",
    )
    agent.add_argument(
        "--effort",
        choices=("none", "off", "minimal", "low", "medium", "high", "xhigh", "max"),
        default=None,
        help="Reasoning effort override (Pi also accepts off and max; none maps to off for Pi).",
    )
    agent.add_argument(
        "--permission-mode",
        choices=PERMISSION_MODES,
        default="full-access",
        help="Codex approval/sandbox preset (default: full-access, like ama).",
    )
    agent.add_argument(
        "--cwd",
        type=Path,
        default=Path.cwd(),
        help="Working directory for the agent (default: current directory).",
    )
    agent.add_argument(
        "--resume",
        default=None,
        metavar="SESSION",
        help="Resume a Codex thread ID or a Pi session path/ID.",
    )
    agent.add_argument(
        "--raw-instructions",
        action="store_true",
        help="Do not add the default voice instructions.",
    )
    agent.add_argument(
        "--instructions",
        default=None,
        help="Custom voice instructions (appended to the system prompt for Pi).",
    )
    agent.add_argument(
        "--codex-command",
        default="codex",
        help="Path or name of the codex binary (default: codex).",
    )

    stt = parser.add_argument_group("Speech-to-text (AssemblyAI)")
    stt.add_argument(
        "--hands-free",
        action="store_true",
        help="Continuous hands-free conversation using AssemblyAI end_of_turn detection.",
    )
    stt.add_argument(
        "--turn-silence-ms",
        type=int,
        default=None,
        metavar="MS",
        help="Hands-free silence before sending (50–10000 ms; default: AssemblyAI preset).",
    )
    stt.add_argument(
        "--stt-model",
        default=DEFAULT_STT_MODEL,
        help=f"AssemblyAI streaming speech model (default: {DEFAULT_STT_MODEL}).",
    )
    stt.add_argument(
        "--language",
        dest="languages",
        action="append",
        default=[],
        help="Language code hint for AssemblyAI (repeatable, e.g. --language en).",
    )
    stt.add_argument(
        "--keyterm",
        dest="keyterms",
        action="append",
        default=[],
        help="Vocabulary biasing term for AssemblyAI (repeatable).",
    )
    stt.add_argument(
        "--assemblyai-key",
        default=None,
        help="Explicit AssemblyAI API key (defaults to Freestyle DB, then ASSEMBLYAI_API_KEY).",
    )
    stt.add_argument(
        "--vad-threshold",
        type=float,
        default=0.012,
        help="Mic RMS threshold (0..1) that wakes AssemblyAI in --hands-free mode (default: 0.012).",
    )

    tts = parser.add_argument_group("Text-to-speech")
    tts.add_argument(
        "--tts-model",
        choices=("caramel-2", "assemblyai", "assemblyai-tts-1-1", "assemblyai-tts-1"),
        default="caramel-2",
        help="Local Caramel-2 (default) or AssemblyAI (service default or specific model).",
    )
    tts.add_argument(
        "-v",
        "--voice",
        help="Caramel-2 voice (caramel-2-female or caramel-2-male) or AssemblyAI voice ID (default: aai-montgomery).",
    )
    tts.add_argument(
        "--tone",
        choices=TONES,
        default="normal",
        help="Caramel-2 delivery tone (default: normal).",
    )
    tts.add_argument(
        "--steps",
        type=int,
        default=16,
        help="Caramel-2 flow steps (default: 16; 10 is slightly faster).",
    )
    tts.add_argument(
        "--seed",
        type=int,
        default=697,
        help="Caramel-2 RNG seed (default: 697).",
    )
    tts.add_argument(
        "--device",
        default="auto",
        help="Caramel-2 compute device: auto, cuda, rocm, cpu (default: auto).",
    )
    tts.add_argument(
        "--compile",
        dest="compile_tts",
        action="store_true",
        help="Enable torch.compile for Caramel-2 flow steps.",
    )
    tts.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="Override Caramel-2 weights directory.",
    )
    tts.add_argument(
        "--gain",
        type=float,
        default=1.0,
        help="Playback gain multiplier for audio (default: 1.0).",
    )
    tts.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help=(
            f"Initial playback speed multiplier ({MIN_SPEED:.1f}..{MAX_SPEED:.1f}, default: 1.0). "
            "Can be changed live with '>' and '<' during playback."
        ),
    )

    audio = parser.add_argument_group("Audio devices")
    audio.add_argument(
        "--mic-device",
        default=None,
        help="PulseAudio/PipeWire input source name (default: system default mic).",
    )
    audio.add_argument(
        "--speaker-device",
        default=None,
        help="PulseAudio/PipeWire output sink name (default: system default speaker).",
    )

    mode = parser.add_argument_group("Testing & debugging")
    mode.add_argument(
        "--text",
        default=None,
        help="Send a single text prompt instead of recording from mic (plays streaming TTS and exits).",
    )
    mode.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable audio synthesis and playback (text output only).",
    )
    mode.add_argument(
        "--verbose",
        action="store_true",
        help="Print verbose protocol and timing diagnostics to stderr.",
    )
    return parser


def parse_args(argv: Optional[List[str]] = None) -> TalkConfig:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.tts_model == "caramel-2":
        if args.voice is not None and args.voice not in VOICES:
            parser.error(f"--voice must be one of {', '.join(VOICES)} for Caramel-2")
        args.voice = args.voice or VOICES[0]
    else:
        args.voice = args.voice or "aai-montgomery"
    if args.agent == "pi":
        if args.fast:
            parser.error("--fast is only supported by Codex")
        if args.permission_mode != "full-access":
            parser.error("Pi does not support Codex approval/sandbox modes; use --permission-mode full-access")
    elif args.effort in ("off", "max"):
        parser.error("--effort off/max are only supported by Pi")
    if args.turn_silence_ms is not None and not 50 <= args.turn_silence_ms <= 10000:
        parser.error("--turn-silence-ms must be between 50 and 10000")
    if args.instructions is not None:
        instructions: Optional[str] = args.instructions
    elif args.raw_instructions:
        instructions = None
    else:
        instructions = DEFAULT_VOICE_INSTRUCTIONS

    return TalkConfig(
        agent=args.agent,
        pi_command=args.pi_command,
        model=args.model,
        fast=args.fast,
        effort=args.effort,
        permission_mode=args.permission_mode,
        cwd=args.cwd.resolve(),
        resume=args.resume,
        instructions=instructions,
        codex_command=args.codex_command,
        hands_free=args.hands_free,
        turn_silence_ms=args.turn_silence_ms,
        stt_model=args.stt_model,
        languages=args.languages,
        keyterms=args.keyterms,
        assemblyai_key=args.assemblyai_key,
        vad_threshold=args.vad_threshold,
        tts_model=args.tts_model,
        voice=args.voice,
        tone=args.tone,
        steps=args.steps,
        seed=args.seed,
        device=args.device,
        compile_tts=args.compile_tts,
        weights_dir=args.weights_dir,
        gain=args.gain,
        speed=clamp_speed(args.speed),
        mic_device=args.mic_device,
        speaker_device=args.speaker_device,
        text=args.text,
        no_tts=args.no_tts,
        verbose=args.verbose,
    )

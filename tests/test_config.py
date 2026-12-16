"""Tests for CLI config parsing and AssemblyAI API key resolution."""

from __future__ import annotations

import shlex
import sqlite3

import pytest
from pathlib import Path

from ai_talk.config import (
    DEFAULT_STT_MODEL,
    DEFAULT_VOICE_INSTRUCTIONS,
    build_parser,
    parse_args,
    resolve_assemblyai_api_key,
)


def test_parse_args_model_and_fast(tmp_path: Path) -> None:
    cfg = parse_args(["-m", "gpt-6.3-astra", "--fast", "--hands-free", "--cwd", str(tmp_path)])
    assert cfg.model == "gpt-6.3-astra"
    assert cfg.fast is True
    assert cfg.hands_free is True
    assert cfg.permission_mode == "full-access"
    assert cfg.stt_model == DEFAULT_STT_MODEL
    assert cfg.instructions == DEFAULT_VOICE_INSTRUCTIONS
    assert cfg.cwd == tmp_path.resolve()


def test_turn_silence_setting() -> None:
    assert parse_args([]).turn_silence_ms is None
    assert parse_args(["--turn-silence-ms", "3000"]).turn_silence_ms == 3000
    for value in ("49", "10001"):
        with pytest.raises(SystemExit):
            parse_args(["--turn-silence-ms", value])


def test_parse_args_raw_instructions() -> None:
    cfg = parse_args(["--raw-instructions"])
    assert cfg.instructions is None


def test_resolve_key_prefers_freestyle_db_over_env(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "freestyle.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE api_keys (provider TEXT, key TEXT)")
    con.execute("INSERT INTO api_keys VALUES ('assemblyai', 'from-freestyle-db')")
    con.commit()
    con.close()

    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "from-env")
    key, source = resolve_assemblyai_api_key(freestyle_db=db, env_files=[])
    assert key == "from-freestyle-db"
    assert "Freestyle" in source


def test_resolve_key_falls_back_to_env_and_file(tmp_path: Path, monkeypatch) -> None:
    missing_db = tmp_path / "nope.db"
    env_file = tmp_path / ".env"
    env_file.write_text('export ASSEMBLYAI_API_KEY="from-dotenv"\n', encoding="utf-8")

    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "from-env")
    key, source = resolve_assemblyai_api_key(freestyle_db=missing_db, env_files=[env_file])
    assert key == "from-env"
    assert source == "ASSEMBLYAI_API_KEY"

    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)
    key2, source2 = resolve_assemblyai_api_key(freestyle_db=missing_db, env_files=[env_file])
    assert key2 == "from-dotenv"
    assert source2 == str(env_file)


def test_pi_options() -> None:
    cfg = parse_args(["--agent", "pi", "--pi-command", "/custom/pi", "--model", "anthropic/claude-sonnet-4-5",
                      "--effort", "off", "--resume", "session.jsonl"])
    assert cfg.agent == "pi"
    assert cfg.pi_command == "/custom/pi"
    assert cfg.model == "anthropic/claude-sonnet-4-5"
    assert cfg.effort == "off"
    assert cfg.resume == "session.jsonl"
    assert parse_args([]).agent == "codex"


@pytest.mark.parametrize("options", [
    ["--agent", "pi", "--fast"],
    ["--agent", "pi", "--permission-mode", "read-only"],
    ["--agent", "pi", "--permission-mode", "auto"],
    ["--agent", "pi", "--permission-mode", "plan"],
    ["--effort", "off"],
    ["--effort", "max"],
])
def test_incompatible_agent_options(options) -> None:
    with pytest.raises(SystemExit):
        parse_args(options)


def test_help_examples_are_valid():
    help_text = build_parser().format_help()
    examples = [line.strip() for line in help_text.splitlines() if line.startswith("  ai-talk ")]
    assert examples
    for example in examples:
        cfg = parse_args(shlex.split(example)[1:])
        assert cfg.voice in help_text

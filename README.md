# ai-talk

Talk to a headless Codex agent from your terminal:

1. **Speech-to-text**: Streams microphone audio (`16 kHz` PCM via PipeWire/PulseAudio) to AssemblyAI `assemblyai-stt-3-7-realtime-agent` (reusing Freestyle's stored API key or `ASSEMBLYAI_API_KEY`).
2. **Agent**: Drives `codex app-server` headlessly over stdio JSON-RPC (the same protocol used by `all-my-agents`), with `--model` and `--fast` (`service_tier=fast`) support.
3. **Text-to-speech**: Streams Codex text deltas sentence-by-sentence directly into [Caramel-2 for Linux](https://github.com/rksm/caramel-2-linux) running in-process on your GPU (`CaramelEngine.stream`), playing audio aloud as the response is generated.

## Quick start

```bash
cd ~/projects/ai/ai-talk

# Default: press Space/Enter to start & stop talking, Codex default model
nix run . -- --fast

# Pick a specific Codex model + fast service tier
nix run . -- -m gpt-6.3-astra --fast

# Continuous hands-free mode (uses AssemblyAI end_of_turn detection)
nix run . -- --hands-free --turn-silence-ms 3000 --fast

# Single-turn non-interactive test (skip mic, play streaming GPU TTS)
nix run . -- --fast --text "Give me a two-sentence summary of what makes Rust memory-safe."
```

## Controls (interactive mode)

- **`Space` / `Enter`**: Start recording → press again to send. Press while Codex is speaking to interrupt and immediately start talking (barge-in).
- **`>` / `<`** (or `+` / `-`): Increase / decrease playback speed by `0.1x` (`0.5x`–`2.5x`, pitch-preserved via Rubber Band) — works live while speech is playing.
- **`=`**: Reset playback speed to `1.0x`.
- **`Esc`**: Cancel recording, or stop playback without starting a new recording.
- **`t`**: Type a prompt instead of speaking.
- **`q` / `Ctrl-C`**: Quit.

## Useful flags

| Flag | Description |
| --- | --- |
| `-m, --model MODEL` | Codex model override (defaults to `~/.codex/config.toml`) |
| `--fast` | Enable Codex fast service tier (`service_tier=fast`) |
| `--effort LEVEL` | Codex reasoning effort (`none\|minimal\|low\|medium\|high\|xhigh`) |
| `--permission-mode MODE` | `full-access` (default, like `ama`), `auto`, `read-only`, `plan` |
| `--cwd DIR` | Working directory for Codex (default: current directory) |
| `--resume THREAD_ID` | Resume an existing Codex thread |
| `--raw-instructions` | Skip the default voice-friendly developer instructions |
| `--hands-free` | Continuous voice conversation via AssemblyAI `end_of_turn` |
| `--turn-silence-ms MS` | Hands-free pause before sending, in milliseconds (50–10000; default: AssemblyAI preset) |
| `--language CODE` | AssemblyAI language hint (repeatable, e.g. `--language en --language de`) |
| `-v, --voice VOICE` | `caramel-2-female` (default) or `caramel-2-male` |
| `--tone TONE` | `normal\|thinking\|happy\|excited\|serious\|shout` |
| `--steps N` | Caramel-2 flow steps (default: `16`; `10` is slightly faster) |
| `--speed X` | Initial playback speed multiplier (`0.5`–`2.5`, default: `1.0`) |
| `--no-tts` | Print Codex responses without audio playback |
| `--verbose` | Show STT, Codex, and TTS latency diagnostics |

## AssemblyAI API key lookup

`ai-talk` resolves the key in this order:
1. `--assemblyai-key`
2. Freestyle's local database (`~/.config/Freestyle/freestyle.db`, read-only)
3. `ASSEMBLYAI_API_KEY` environment variable
4. `.env` in the current directory or `~/.config/ai-talk/env`

## Running tests

```bash
nix develop -c pytest
```

# ai-talk

Talk to a headless Codex or Pi agent from your terminal:

1. **Speech-to-text**: Streams microphone audio (`16 kHz` PCM via PipeWire/PulseAudio) to AssemblyAI `assemblyai-stt-3-7-realtime-agent` (reusing Freestyle's stored API key or `ASSEMBLYAI_API_KEY`).
2. **Agent**: Drives `codex app-server` over stdio JSON-RPC (default), or `pi --mode rpc` with `--agent pi`. Both support model selection, streaming replies, interruption, and session resuming. See [Pi usage](docs/pi.org).
3. **Text-to-speech** streams replies through [Caramel-2 for Linux](https://github.com/rksm/caramel-2-linux) on your GPU by default. Choose AssemblyAI to send reply text to its US service for English speech instead.

## Quick start

```bash
cd ~/projects/ai/ai-talk

# Default: press Space/Enter to start & stop talking, Codex default model
nix run . -- --fast

# Stream AssemblyAI speech using the same API key as transcription
nix run . -- --tts-model assemblyai

# Pick a specific Codex model + fast service tier
nix run . -- -m gpt-6.3-astra --fast

# Use Pi with its configured model and credentials
nix run . -- --agent pi

# Continuous hands-free mode (uses AssemblyAI end_of_turn detection)
nix run . -- --hands-free --turn-silence-ms 3000 --fast

# Single-turn non-interactive test (skip mic, play streaming GPU TTS)
nix run . -- --fast --text "Give me a two-sentence summary of what makes Rust memory-safe."
```

## Controls (interactive mode)

- **`Space` / `Enter`**: Start recording → press again to send. Press while the agent is speaking to interrupt and immediately start talking (barge-in).
- **`>` / `<`** (or `+` / `-`): Increase / decrease playback speed by `0.1x` (`0.5x`–`2.5x`, pitch-preserved via Rubber Band) — works live while speech is playing.
- **`=`**: Reset playback speed to `1.0x`.
- **`Esc`**: Cancel recording, or stop playback without starting a new recording.
- **`t`**: Type a prompt instead of speaking.
- **`q` / `Ctrl-C`**: Quit.

## Useful flags

| Flag | Description |
| --- | --- |
| `--agent AGENT` | `codex` (default) or `pi` |
| `--pi-command PATH` | Pi executable (default: `pi`, must be on PATH) |
| `-m, --model MODEL` | Model override; Pi accepts `provider/model` (defaults to the agent configuration) |
| `--fast` | Enable Codex fast service tier (`service_tier=fast`) |
| `--effort LEVEL` | Reasoning effort (`none\|minimal\|low\|medium\|high\|xhigh`); Pi also accepts `off` and `max`, with `none` mapped to `off` |
| `--permission-mode MODE` | Codex: `full-access` (default, like `ama`), `auto`, `read-only`, `plan`; Pi supports only `full-access` |
| `--cwd DIR` | Working directory for the agent (default: current directory) |
| `--resume THREAD_ID` | Resume a Codex thread or Pi session path/ID |
| `--raw-instructions` | Skip the default voice-friendly developer instructions |
| `--hands-free` | Continuous voice conversation via AssemblyAI `end_of_turn` |
| `--turn-silence-ms MS` | Hands-free pause before sending, in milliseconds (50–10000; default: AssemblyAI preset) |
| `--language CODE` | AssemblyAI language hint (repeatable, e.g. `--language en --language de`) |
| `--tts-model MODEL` | `caramel-2` (default), `assemblyai` (service default), `assemblyai-tts-1-1` or `assemblyai-tts-1` |
| `-v, --voice VOICE` | `caramel-2-female` (default) or `caramel-2-male` for Caramel-2. AssemblyAI accepts a voice ID and defaults to `aai-montgomery`. |
| `--tone TONE` | `normal\|thinking\|happy\|excited\|serious\|shout` |
| `--steps N` | Caramel-2 flow steps (default: `16`; `10` is slightly faster) |
| `--speed X` | Initial playback speed multiplier (`0.5`–`2.5`, default: `1.0`) |
| `--no-tts` | Print agent responses without audio playback |
| `--verbose` | Show STT, agent, and TTS latency diagnostics |

## Interrupting AssemblyAI speech

AssemblyAI [bills for text passed to synthesis](https://www.assemblyai.com/docs/tts/message-frames#cancel), including speech you interrupt. To limit that cost, ai-talk sends up to 180 characters at a time and waits until at most half a second of audio remains in its queue before requesting more. Interrupting stops playback, cancels active synthesis and discards unsent text. Slow connections can introduce pauses between chunks.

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

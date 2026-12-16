"""Tests for the AssemblyAI STT 3.7 Realtime Agent WebSocket client."""

from __future__ import annotations

import asyncio
import json
from urllib.parse import parse_qs, urlsplit

import websockets

from ai_talk.stt import AssemblyAIRealtimeSTT, build_streaming_url


def test_build_streaming_url_defaults() -> None:
    url = build_streaming_url(languages=["en", "de", "invalid"], keyterms=["Codex", "Caramel"])
    assert "speech_model=assemblyai-stt-3-7-realtime-agent" in url
    assert "encoding=pcm_s16le" in url
    assert "sample_rate=16000" in url
    assert "language_codes=%5B%22en%22%2C+%22de%22%5D" in url or "language_codes" in url
    assert "keyterms_prompt" in url
    assert "invalid" not in url


def test_assemblyai_push_to_talk_and_hands_free() -> None:
    seen_headers: list[str] = []
    seen_paths: list[str] = []

    async def handler(ws) -> None:
        seen_headers.append(ws.request.headers.get("Authorization", ""))
        seen_paths.append(ws.request.path)
        await ws.send(json.dumps({"type": "Begin", "id": "sess-1"}))
        chunks = 0
        async for msg in ws:
            if isinstance(msg, bytes):
                chunks += 1
                if chunks == 1:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "Turn",
                                "turn_order": 0,
                                "transcript": "Hello",
                                "end_of_turn": False,
                            }
                        )
                    )
                elif chunks == 2:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "Turn",
                                "turn_order": 0,
                                "transcript": "Hello Codex!",
                                "end_of_turn": True,
                            }
                        )
                    )
            else:
                data = json.loads(msg)
                if data.get("type") == "Terminate":
                    await ws.send(json.dumps({"type": "Termination"}))
                    return

    async def scenario() -> None:
        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            stt = AssemblyAIRealtimeSTT(
                api_key="test-aai-key",
                base_url=f"ws://127.0.0.1:{port}/v3/ws",
            )

            # 1. Push-to-talk mode
            stop = asyncio.Event()
            partials: list[str] = []

            async def audio_ptt():
                yield b"\x00\x01" * 1600
                await asyncio.sleep(0.05)
                yield b"\x00\x01" * 1600
                await asyncio.sleep(0.05)
                stop.set()

            transcript = await stt.transcribe_stream(
                audio_ptt(), stop, auto_endpoint=False, on_partial=partials.append,
                turn_silence_ms=3000,
            )
            assert transcript == "Hello Codex!"
            assert partials[-1] == "Hello Codex!"

            # 2. Hands-free mode (ends on end_of_turn=True without stop being set)
            cancel = asyncio.Event()

            async def audio_hf():
                for _ in range(20):
                    yield b"\x00\x01" * 1600
                    await asyncio.sleep(0.03)

            transcript_hf = await stt.transcribe_stream(
                audio_hf(), cancel, auto_endpoint=True, turn_silence_ms=3000
            )
            assert transcript_hf == "Hello Codex!"

        assert seen_headers == ["test-aai-key", "test-aai-key"]
        ptt_params, hands_free_params = (parse_qs(urlsplit(path).query) for path in seen_paths)
        assert "min_turn_silence" not in ptt_params
        assert "max_turn_silence" not in ptt_params
        assert hands_free_params["min_turn_silence"] == ["3000"]
        assert hands_free_params["max_turn_silence"] == ["3000"]
        assert all("speech_model=assemblyai-stt-3-7-realtime-agent" in p for p in seen_paths)

    asyncio.run(scenario())

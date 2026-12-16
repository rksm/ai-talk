import asyncio
import base64
import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from ai_talk import assemblyai_tts
from ai_talk.config import parse_args


def test_tts_model_and_voice():
    assert parse_args([]).voice == "caramel-2-female"
    with pytest.raises(SystemExit):
        parse_args(["--voice", "aai-montgomery"])
    assert parse_args(["--tts-model", "assemblyai"]).voice == "aai-montgomery"
    assert parse_args(["--tts-model", "assemblyai-tts-1", "-v", "aai-kyla"]).voice == "aai-kyla"


@pytest.mark.asyncio
async def test_stream_and_interrupt(monkeypatch):
    incoming = asyncio.Queue()
    outgoing = asyncio.Queue()
    socket = MagicMock()
    socket.recv = incoming.get
    socket.send = outgoing.put
    connect = MagicMock()
    connect.return_value.__aenter__.return_value = socket
    monkeypatch.setattr(assemblyai_tts, "connect", connect)
    player = MagicMock(pending_seconds=0)
    monkeypatch.setattr(assemblyai_tts, "StreamingAudioPlayer", lambda **kwargs: player)
    tts = assemblyai_tts.AssemblyAITTS(parse_args(["--tts-model", "assemblyai"]), "test")
    gen = tts.begin_turn()
    tts.enqueue(gen, "First.")
    tts.enqueue(gen, "Second.")
    tts.enqueue(gen, "Unsent.")
    tts.mark_turn_end(gen)

    async def sent():
        return json.loads(await asyncio.wait_for(outgoing.get(), timeout=1))

    incoming.put_nowait('{"type":"Begin"}')
    assert await sent() == {"type": "Generate", "text": "First."}
    assert await sent() == {"type": "Flush"}
    audio = base64.b64encode(b"\x00\x80\x00\x40").decode()
    played = asyncio.Event()
    player.enqueue.side_effect = lambda *_: played.set()
    incoming.put_nowait(json.dumps({"type": "Audio", "audio": audio}))
    await asyncio.wait_for(played.wait(), timeout=1)
    np.testing.assert_array_equal(player.enqueue.call_args.args[1], [-1, 0.5])

    # The server finished, but the speaker still has several seconds queued.
    player.pending_seconds = 3
    incoming.put_nowait('{"type":"FlushDone"}')
    await asyncio.sleep(0)
    assert outgoing.empty()
    player.pending_seconds = 0
    assert await sent() == {"type": "Generate", "text": "Second."}
    assert await sent() == {"type": "Flush"}
    tts.cancel()
    player.stop_immediately.assert_called_once()
    assert await sent() == {"type": "Cancel"}
    assert outgoing.empty()

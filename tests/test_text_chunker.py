"""Tests for streaming markdown cleanup and sentence chunking."""

from ai_talk.text_chunker import SpeechChunker, clean_for_speech


def test_clean_for_speech_strips_markdown() -> None:
    raw = "## Summary\n- Check **this** [link](https://example.com) and `foo_bar`."
    assert clean_for_speech(raw) == "Summary Check this link and foo_bar."


def test_chunker_streams_sentences_incrementally() -> None:
    chunker = SpeechChunker(min_chars=20, max_chars=140)
    chunks = []
    for token in [
        "First sentence is long enough to speak. ",
        "Second sentence arrives right after! ",
        "And a trailing thought",
    ]:
        chunks.extend(chunker.feed(token))
    assert chunks == [
        "First sentence is long enough to speak.",
        "Second sentence arrives right after!",
    ]
    assert chunker.flush() == ["And a trailing thought"]


def test_chunker_skips_fenced_code_blocks() -> None:
    chunker = SpeechChunker(min_chars=15, max_chars=140)
    out = []
    text = (
        "Here is the fix you need.\n"
        "```python\n"
        "def secret_code():\n"
        "    return 42\n"
        "```\n"
        "That resolves the bug cleanly."
    )
    for i in range(0, len(text), 5):
        out.extend(chunker.feed(text[i : i + 5]))
    out.extend(chunker.flush())
    assert out == [
        "Here is the fix you need.",
        "That resolves the bug cleanly.",
    ]


def test_chunker_code_only_response_gives_spoken_fallback() -> None:
    chunker = SpeechChunker()
    out = chunker.feed("```sh\necho hi\n```")
    out.extend(chunker.flush())
    assert out == ["I wrote the code output in the terminal."]

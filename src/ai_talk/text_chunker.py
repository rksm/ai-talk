"""Streaming markdown cleaner and sentence/clause chunker for low-latency TTS."""

from __future__ import annotations

import re
from typing import List

_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_BARE_URL_RE = re.compile(r"https?://\S+")
_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*+]|\d+\.)\s+")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_BOLD_ITALIC_RE = re.compile(r"(\*\*|__|\*|_)(?=\S)(.+?)(?<=\S)\1")
_STRIKE_RE = re.compile(r"~~(.+?)~~")
_HORIZONTAL_RULE_RE = re.compile(r"(?m)^\s*(?:[-*_]\s*){3,}$")
_WHITESPACE_RE = re.compile(r"\s+")

# Split after sentence-ending punctuation followed by whitespace (avoiding common abbreviations).
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|(?<=[.!?])\s*\n+")
_ABBREV_END_RE = re.compile(
    r"(?:\b(?:e\.g|i\.e|vs|etc|Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|No|Fig|approx)|\b[A-Z])\.$"
)
_CLAUSE_BREAK_RE = re.compile(r"(?<=[,;:\u2014])\s+|\s+-\s+")


def clean_for_speech(text: str) -> str:
    """Convert markdown prose into clean, natural text for Caramel-2."""
    text = _MARKDOWN_LINK_RE.sub(r"\1", text)
    text = _BARE_URL_RE.sub("", text)
    text = _HORIZONTAL_RULE_RE.sub(" ", text)
    text = _HEADING_RE.sub("", text)
    text = _BULLET_RE.sub("", text)
    text = _INLINE_CODE_RE.sub(r"\1", text)
    text = _STRIKE_RE.sub(r"\1", text)
    # Apply bold/italic twice for nested emphasis like ***word***.
    text = _BOLD_ITALIC_RE.sub(r"\2", text)
    text = _BOLD_ITALIC_RE.sub(r"\2", text)
    text = text.replace("\u2013", ", ").replace("\u2014", ", ")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


class SpeechChunker:
    """Incrementally turns streaming LLM deltas into speakable chunks.

    - Skips fenced code blocks (``` ... ```) so code isn't read verbatim.
    - Flushes complete sentences once they reach `min_chars` for natural prosody
      and fast time-to-first-audio.
    - Soft-splits very long sentences (> `max_chars`) at clause boundaries.
    """

    def __init__(self, min_chars: int = 24, max_chars: int = 180):
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._buf = ""
        self._in_code_block = False
        self._code_blocks_seen = 0
        self._emitted_any = False

    def feed(self, delta: str) -> List[str]:
        if not delta:
            return []
        self._buf += delta
        out: List[str] = []
        self._process_code_fences(out)
        if not self._in_code_block:
            self._drain_ready_chunks(out, final=False)
        return out

    def flush(self) -> List[str]:
        out: List[str] = []
        self._process_code_fences(out)
        if not self._in_code_block:
            self._drain_ready_chunks(out, final=True)
        self._buf = ""
        self._in_code_block = False
        if not self._emitted_any and self._code_blocks_seen > 0:
            self._emitted_any = True
            out.append("I wrote the code output in the terminal.")
        return out

    def reset(self) -> None:
        self._buf = ""
        self._in_code_block = False
        self._code_blocks_seen = 0
        self._emitted_any = False

    def _process_code_fences(self, out: List[str]) -> None:
        while True:
            idx = self._buf.find("```")
            if idx == -1:
                # Hold up to 2 trailing backticks in case a fence spans deltas.
                return
            if not self._in_code_block:
                before = self._buf[:idx]
                self._buf = self._buf[idx + 3 :]
                self._in_code_block = True
                self._code_blocks_seen += 1
                self._emit_text_block(before, out, final=True)
            else:
                # Discard everything inside the fenced code block.
                self._buf = self._buf[idx + 3 :]
                self._in_code_block = False

    def _emit_text_block(self, raw: str, out: List[str], final: bool) -> None:
        saved = self._buf
        self._buf = raw
        self._drain_ready_chunks(out, final=final)
        self._buf = saved

    def _drain_ready_chunks(self, out: List[str], final: bool) -> None:
        # Hold trailing backticks during streaming so we don't split a ``` fence.
        held_tail = ""
        if not final:
            if self._buf.endswith("``"):
                held_tail = "``"
                self._buf = self._buf[:-2]
            elif self._buf.endswith("`"):
                held_tail = "`"
                self._buf = self._buf[:-1]

        while self._buf:
            # 1. Paragraph break always flushes.
            para_idx = self._buf.find("\n\n")
            if para_idx != -1:
                piece = self._buf[:para_idx]
                self._buf = self._buf[para_idx + 2 :]
                cleaned = clean_for_speech(piece)
                if cleaned:
                    self._emitted_any = True
                    out.append(cleaned)
                continue

            # 2. Sentence boundary once min_chars is met.
            sent_split = self._find_sentence_split(self._buf)
            if sent_split is not None:
                piece = self._buf[:sent_split]
                self._buf = self._buf[sent_split:].lstrip()
                cleaned = clean_for_speech(piece)
                if cleaned:
                    self._emitted_any = True
                    out.append(cleaned)
                continue

            # 3. Long buffer without a period: split on a clause boundary.
            if len(self._buf) >= self.max_chars:
                clause_split = self._find_clause_split(self._buf)
                if clause_split is not None:
                    piece = self._buf[:clause_split]
                    self._buf = self._buf[clause_split:].lstrip()
                    cleaned = clean_for_speech(piece)
                    if cleaned:
                        self._emitted_any = True
                        out.append(cleaned)
                    continue

            if final:
                cleaned = clean_for_speech(self._buf)
                self._buf = ""
                if cleaned:
                    self._emitted_any = True
                    out.append(cleaned)
            break

        if held_tail:
            self._buf += held_tail

    def _find_sentence_split(self, text: str) -> int | None:
        for match in _SENTENCE_BREAK_RE.finditer(text):
            end = match.start()
            candidate = text[:end].strip()
            if len(candidate) < self.min_chars:
                continue
            if _ABBREV_END_RE.search(candidate):
                continue
            return match.end()
        return None

    def _find_clause_split(self, text: str) -> int | None:
        best: int | None = None
        for match in _CLAUSE_BREAK_RE.finditer(text):
            if match.start() >= self.min_chars:
                best = match.end()
                if match.start() >= self.max_chars // 2:
                    break
        if best is not None:
            return best
        # Fall back to last whitespace before max_chars.
        ws = text.rfind(" ", self.min_chars, self.max_chars)
        return ws + 1 if ws != -1 else None

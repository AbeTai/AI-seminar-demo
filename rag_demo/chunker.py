from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


_SENT_SPLIT = re.compile(
    r"""
    (?:
        (?<=[。．.!?])\s+   # break after sentence-ending punctuation
      | (?<=\n)\n+          # or after a blank line
    )
    """,
    re.VERBOSE,
)


def _split_sentences(text: str) -> List[str]:
    # naive splitter that works ok for JA/EN mixed text
    sents = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    return sents if sents else [text]


def _window(items: List[str], size: int, overlap: int) -> List[List[str]]:
    if size <= 0:
        return [items]
    if overlap >= size:
        overlap = max(0, size - 1)
    step = max(1, size - overlap)
    chunks = []
    for i in range(0, len(items), step):
        window = items[i : i + size]
        if window:
            chunks.append(window)
    return chunks


@dataclass
class Chunk:
    id: int
    text: str


def chunk_text(
    text: str,
    method: str = "sentences",
    size: int = 120,
    overlap: int = 20,
) -> List[Chunk]:
    method = (method or "sentences").lower()
    if method == "sentences":
        sents = _split_sentences(text)
        grouped = _window(sents, size=max(1, size // 1), overlap=overlap)
        chunks = [" ".join(g) for g in grouped]
    elif method == "words":
        words = re.findall(r"\w+|[一-龠ぁ-んァ-ヶー々]+|\S", text)
        grouped = _window(words, size=size, overlap=overlap)
        chunks = ["".join(g) for g in grouped]
    elif method == "characters":
        chars = list(text)
        grouped = _window(chars, size=size, overlap=overlap)
        chunks = ["".join(g) for g in grouped]
    else:
        chunks = [text]

    return [Chunk(i, c) for i, c in enumerate(chunks)]

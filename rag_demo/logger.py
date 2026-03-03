from __future__ import annotations

import datetime as _dt
from typing import List


class InMemoryLogger:
    def __init__(self) -> None:
        self._lines: List[str] = []

    def log(self, msg: str) -> None:
        ts = _dt.datetime.now().strftime("%H:%M:%S")
        self._lines.append(f"[{ts}] {msg}")

    def dump(self) -> str:
        return "\n".join(self._lines)

    def as_list(self) -> List[str]:
        return list(self._lines)


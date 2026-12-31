"""Append-only JSONL record of every hourly evaluation, including bars with no setup."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path


class Journal:
    def __init__(self, path: Path) -> None:
        self.path = path

    def records(self) -> Iterator[dict]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # A line cut short by an interrupted write should not hide the rest.
                    continue

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

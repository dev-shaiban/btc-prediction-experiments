"""Lenient parsing for third-party JSON: bad values become None or [], never exceptions."""

from __future__ import annotations

import json


def maybe_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def json_list(value: object) -> list:
    """A list, or a JSON-encoded list (Gamma returns both), else an empty list."""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []

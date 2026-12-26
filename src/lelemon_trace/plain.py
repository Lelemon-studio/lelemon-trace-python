from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Callable, Mapping
from typing import Any

MAX_DEPTH = 40
MAX_INLINE_BLOB = 1000
SAMPLE = 256
UNCHANGED = object()
PRINTED_BYTES = ("b'", 'b"')

ENCODED = re.compile(r"[A-Za-z0-9+/_=-]+")

Recurse = Callable[[Any], Any]
Converter = Callable[[Any, Recurse], Any]


def plain(value: Any, convert: Converter | None = None) -> Any:
    return _plain(value, (), convert)


def left_out(text: str) -> str:
    return f"[{len(text)} characters left out]"


def describe(value: Any) -> str:
    try:
        return str(value)
    except Exception:
        return type(value).__name__


def _plain(value: Any, ancestors: tuple[int, ...], convert: Converter | None) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return left_out(value) if _is_encoded_file(value) else value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"[{len(value)} bytes left out]"
    if id(value) in ancestors:
        return "[circular]"
    if len(ancestors) >= MAX_DEPTH:
        return "[too deep]"
    path = (*ancestors, id(value))

    def recurse(item: Any) -> Any:
        return _plain(item, path, convert)

    if convert is not None:
        converted = convert(value, recurse)
        if converted is not UNCHANGED:
            return converted
    if isinstance(value, Mapping):
        return {describe(key): recurse(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        if _is_byte_list(value):
            return f"[{len(value)} bytes left out]"
        return [recurse(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: recurse(getattr(value, item.name, None))
            for item in dataclasses.fields(value)
        }
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return recurse(dump())
        except Exception:
            return describe(value)
    return describe(value)


def _is_encoded_file(text: str) -> bool:
    if len(text) <= MAX_INLINE_BLOB:
        return False
    if text[:5].lower() == "data:" or text[:2] in PRINTED_BYTES:
        return True
    return bool(ENCODED.fullmatch(text[:SAMPLE]) and ENCODED.fullmatch(text[-SAMPLE:]))


def _is_byte_list(values: Any) -> bool:
    if not isinstance(values, (list, tuple)) or len(values) <= MAX_INLINE_BLOB:
        return False
    return all(
        isinstance(item, int) and not isinstance(item, bool) and 0 <= item <= 255
        for item in values[:SAMPLE]
    )

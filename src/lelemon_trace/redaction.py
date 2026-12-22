from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .plain import left_out, plain

MAX_TEXT_LENGTH = 100_000
MATCH_MARGIN = 1_000
HIDDEN = "[REDACTED]"

TEXT_FIELDS = (
    "name",
    "model",
    "toolCallId",
    "sessionId",
    "userId",
    "errorMessage",
    "thinking",
)
NESTED_FIELDS = ("input", "output", "metadata", "tags")

CREDENTIAL_KEYS = (
    "api_key",
    "apikey",
    "password",
    "secret",
    "authorization",
    "access_token",
    "auth_token",
    "bearer_token",
    "refresh_token",
    "id_token",
    "session_token",
)
TOKEN_COUNT_KEYS = frozenset(
    {
        "inputtokens",
        "outputtokens",
        "totaltokens",
        "prompttokens",
        "completiontokens",
        "cachereadtokens",
        "cachewritetokens",
        "cachereadinputtokens",
        "cachewriteinputtokens",
        "reasoningtokens",
    }
)

EMAIL = re.compile(r"(?<![a-zA-Z0-9._%+-])[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE = re.compile(r"\b\d{9,}\b")
EMBEDDED_FILE = re.compile(r"(?i)data:[\w.+-]+/[\w.+-]+;base64,[A-Za-z0-9+/=_-]{200,}")


@dataclass(frozen=True)
class Redaction:
    patterns: Sequence[str | re.Pattern[str]] = ()
    keys: Sequence[str] = ()
    emails: bool = False
    phones: bool = False

    def __post_init__(self) -> None:
        patterns = self.patterns
        if isinstance(patterns, (str, re.Pattern)):
            patterns = (patterns,)
        compiled = []
        for pattern in patterns:
            source = pattern.pattern if isinstance(pattern, re.Pattern) else pattern
            if not isinstance(source, str):
                raise TypeError("Redaction patterns must be text patterns")
            compiled.append(re.compile(pattern))
        keys = (self.keys,) if isinstance(self.keys, str) else tuple(self.keys)
        object.__setattr__(self, "patterns", tuple(compiled))
        object.__setattr__(self, "keys", tuple(key.lower() for key in keys))


class Sanitizer:
    def __init__(self, redaction: Redaction | None = None) -> None:
        rules = redaction or Redaction()
        self._patterns: tuple[re.Pattern[str], ...] = tuple(
            pattern for pattern in rules.patterns if isinstance(pattern, re.Pattern)
        )
        self._credential_keys = (*CREDENTIAL_KEYS, *rules.keys)
        self._emails = rules.emails
        self._phones = rules.phones

    def event(self, event: dict[str, Any]) -> dict[str, Any]:
        clean = dict(event)
        for name in TEXT_FIELDS:
            if isinstance(clean.get(name), str):
                clean[name] = self._hide(clean[name])
        for name in NESTED_FIELDS:
            if name in clean:
                clean[name] = self.value(plain(clean[name]))
        return clean

    def value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {
                self._hide(str(key)): HIDDEN if self._is_credential(key) else self.value(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self.value(item) for item in value]
        return value

    def text(self, text: str) -> str:
        parsed = self._parsed(text)
        if parsed is not None:
            return self._cut(json.dumps(self.value(plain(parsed)), ensure_ascii=False))
        return self._hide(text)

    def _parsed(self, text: str) -> Any:
        if len(text) > MAX_TEXT_LENGTH or text[:1] not in "{[" or text[-1:] not in "}]":
            return None
        try:
            parsed = json.loads(text)
        except ValueError:
            return None
        return parsed if isinstance(parsed, (dict, list)) else None

    def _hide(self, text: str) -> str:
        text = EMBEDDED_FILE.sub(lambda found: left_out(found.group()), text)
        text = text[: MAX_TEXT_LENGTH + MATCH_MARGIN]
        for pattern in self._patterns:
            text = pattern.sub(HIDDEN, text)
        if self._emails and "@" in text:
            text = EMAIL.sub("[EMAIL]", text)
        if self._phones:
            text = PHONE.sub("[PHONE]", text)
        return self._cut(text)

    def _cut(self, text: str) -> str:
        if len(text) > MAX_TEXT_LENGTH:
            return text[:MAX_TEXT_LENGTH] + "...[truncated]"
        return text

    def _is_credential(self, key: Any) -> bool:
        lowered = str(key).lower()
        if lowered in TOKEN_COUNT_KEYS:
            return False
        return any(marker in lowered for marker in self._credential_keys)

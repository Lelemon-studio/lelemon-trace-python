from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import TracebackType
from typing import Any, Protocol

from .plain import describe, plain

logger = logging.getLogger("lelemon_trace")


class EventSink(Protocol):
    def capture(self, event: dict[str, Any]) -> None: ...


def new_id() -> str:
    return str(uuid.uuid4())


def describe_error(error: str | BaseException | None, with_content: bool) -> str | None:
    if error is None:
        return None
    if isinstance(error, BaseException):
        name = type(error).__name__
        return (describe(error) or name) if with_content else name
    return error if with_content else "error"


@dataclass(frozen=True)
class TraceContext:
    trace_id: str
    name: str
    session_id: str | None = None
    user_id: str | None = None
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def event(
        self,
        span_type: str,
        name: str,
        *,
        span_id: str,
        parent_span_id: str | None,
        status: str,
        duration_ms: int,
        started_at: datetime,
        metadata: dict[str, Any] | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        if started_at.tzinfo is None:
            started_at = started_at.replace(tzinfo=UTC)
        event: dict[str, Any] = {
            "spanType": span_type,
            "name": name,
            "traceId": self.trace_id,
            "spanId": span_id,
            "status": status,
            "durationMs": duration_ms,
            "timestamp": started_at.isoformat(),
            "metadata": {**self.metadata, "_traceName": self.name, **(metadata or {})},
        }
        if span_type == "agent":
            event["provider"] = "agent"
            event["model"] = name
        if parent_span_id:
            event["parentSpanId"] = parent_span_id
        if self.session_id:
            event["sessionId"] = self.session_id
        if self.user_id:
            event["userId"] = self.user_id
        if self.tags:
            event["tags"] = list(self.tags)
        event.update({key: value for key, value in fields.items() if value is not None})
        return event


class Trace:
    def __init__(
        self,
        sink: EventSink,
        name: str,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        tags: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
        input: Any = None,
        capture_content: bool = True,
    ) -> None:
        self.sink = sink
        self.capture_content = capture_content
        self.context = TraceContext(
            trace_id=new_id(),
            name=name,
            session_id=session_id,
            user_id=user_id,
            tags=tuple(tags or ()),
            metadata=plain(metadata) if metadata else {},
        )
        self.span_id = new_id()
        self._input = plain(input) if capture_content else None
        self._output: Any = None
        self._started_at = datetime.now(UTC)
        self._started_clock = time.monotonic()
        self._ended = False
        self._ending = threading.Lock()

    @property
    def trace_id(self) -> str:
        return self.context.trace_id

    def set_output(self, output: Any) -> None:
        self._output = output

    def span(
        self,
        span_type: str,
        name: str,
        *,
        input: Any = None,
        output: Any = None,
        status: str = "success",
        error: str | BaseException | None = None,
        duration_ms: int = 0,
        started_at: datetime | None = None,
        metadata: dict[str, Any] | None = None,
        **fields: Any,
    ) -> str:
        span_id = new_id()
        try:
            self.sink.capture(
                self.context.event(
                    span_type,
                    name,
                    span_id=span_id,
                    parent_span_id=self.span_id,
                    status=status,
                    duration_ms=duration_ms,
                    started_at=started_at or datetime.now(UTC),
                    metadata=plain(metadata) if metadata else None,
                    input=plain(input) if self.capture_content else None,
                    output=plain(output) if self.capture_content else None,
                    errorMessage=describe_error(error, self.capture_content),
                    **fields,
                )
            )
        except Exception:
            logger.warning("Lelemon Trace could not record the span %s", name, exc_info=True)
        return span_id

    def end(self, output: Any = None, error: str | BaseException | None = None) -> None:
        with self._ending:
            if self._ended:
                return
            self._ended = True
        try:
            result = output if output is not None else self._output
            self.sink.capture(
                self.context.event(
                    "agent",
                    self.context.name,
                    span_id=self.span_id,
                    parent_span_id=None,
                    status="error" if error is not None else "success",
                    duration_ms=int((time.monotonic() - self._started_clock) * 1000),
                    started_at=self._started_at,
                    input=self._input,
                    output=plain(result) if self.capture_content else None,
                    errorMessage=describe_error(error, self.capture_content),
                )
            )
        except Exception:
            logger.warning("Lelemon Trace could not record the end of the trace", exc_info=True)

    def __enter__(self) -> Trace:
        return self

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.end(error=error)

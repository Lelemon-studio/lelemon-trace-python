from __future__ import annotations

import atexit
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
import weakref
from collections.abc import Sequence
from typing import Any

from ._version import __version__
from .redaction import Redaction, Sanitizer
from .trace import Trace

logger = logging.getLogger("lelemon_trace")

DEFAULT_ENDPOINT = "https://api.lelemon.dev"
INGEST_PATH = "/api/v1/ingest"

_clients: weakref.WeakSet[LelemonTrace] = weakref.WeakSet()
_default_client: LelemonTrace | None = None
_default_client_lock = threading.Lock()


class LelemonTrace:
    _pending: list[dict[str, Any]]
    _oldest_pending_at: float
    _wakeup: threading.Condition
    _sending: threading.Lock
    _shutting_down: threading.Lock
    _worker: threading.Thread | None

    def __init__(
        self,
        api_key: str | None = None,
        endpoint: str | None = None,
        *,
        batch_size: int = 10,
        flush_interval: float = 1.0,
        request_timeout: float = 10.0,
        max_pending: int = 10_000,
        redaction: Redaction | None = None,
        disabled: bool = False,
    ) -> None:
        self._api_key = api_key or os.environ.get("LELEMON_API_KEY") or ""
        self._url = (endpoint or DEFAULT_ENDPOINT).rstrip("/") + INGEST_PATH
        self._batch_size = max(1, batch_size)
        self._flush_interval = max(0.0, flush_interval)
        self._request_timeout = request_timeout
        self._max_pending = max(1, max_pending)
        self._disabled = disabled
        self._sanitizer = Sanitizer(redaction)
        self._overflowed = False
        self._closed = False
        self._shut_down = False
        self._reset_state()
        _clients.add(self)

    @property
    def enabled(self) -> bool:
        return not self._disabled and bool(self._api_key)

    @property
    def pending(self) -> int:
        with self._wakeup:
            return len(self._pending)

    def capture(self, event: dict[str, Any]) -> None:
        if not self.enabled:
            return
        with self._wakeup:
            if self._closed:
                return
            if len(self._pending) >= self._max_pending:
                self._report_overflow()
                return
            if not self._pending:
                self._oldest_pending_at = time.monotonic()
            self._pending.append(event)
            self._ensure_worker()
            self._wakeup.notify_all()

    def trace(
        self,
        name: str,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        tags: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
        input: Any = None,
        capture_content: bool = True,
    ) -> Trace:
        return Trace(
            self,
            name,
            session_id=session_id,
            user_id=user_id,
            tags=tags,
            metadata=metadata,
            input=input,
            capture_content=capture_content,
        )

    def flush(self, timeout: float | None = None) -> None:
        if not self.enabled:
            return
        self._drain(None if timeout is None else time.monotonic() + timeout, for_worker=False)

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._shutting_down:
            if self._shut_down:
                return
            with self._wakeup:
                self._closed = True
                self._wakeup.notify_all()
            if self.enabled:
                self._drain(time.monotonic() + timeout, for_worker=False)
            self._shut_down = True

    def _reset_state(self) -> None:
        self._pending = []
        self._oldest_pending_at = 0.0
        self._wakeup = threading.Condition()
        self._sending = threading.Lock()
        self._shutting_down = threading.Lock()
        self._worker = None

    def _report_overflow(self) -> None:
        if self._overflowed:
            return
        self._overflowed = True
        logger.warning(
            "Lelemon Trace is dropping events: %d are already waiting to be sent",
            self._max_pending,
        )

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._run, name="lelemon-trace", daemon=True)
        self._worker.start()

    def _run(self) -> None:
        while True:
            with self._wakeup:
                while not self._closed and not self._is_due():
                    self._wakeup.wait(self._time_until_due())
                if self._closed:
                    return
            self._drain(None, for_worker=True)

    def _is_due(self) -> bool:
        if not self._pending:
            return False
        if len(self._pending) >= self._batch_size:
            return True
        return time.monotonic() - self._oldest_pending_at >= self._flush_interval

    def _time_until_due(self) -> float | None:
        if not self._pending:
            return None
        elapsed = time.monotonic() - self._oldest_pending_at
        return max(0.0, self._flush_interval - elapsed)

    def _drain(self, deadline: float | None, *, for_worker: bool) -> None:
        wait = -1.0 if deadline is None else max(0.0, deadline - time.monotonic())
        if not self._sending.acquire(timeout=wait):
            return
        try:
            while True:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return
                with self._wakeup:
                    if for_worker and self._closed:
                        return
                    batch = self._pending[: self._batch_size]
                    del self._pending[: self._batch_size]
                    self._oldest_pending_at = time.monotonic()
                if not batch:
                    return
                self._send(batch, remaining)
        finally:
            self._sending.release()

    def _encode(self, event: dict[str, Any]) -> str | None:
        try:
            return json.dumps(self._sanitizer.event(event), default=str, allow_nan=False)
        except Exception as error:
            logger.warning("Lelemon Trace skipped an event it could not encode: %s", error)
            return None

    def _send(self, events: list[dict[str, Any]], time_left: float | None) -> None:
        encoded = [text for text in map(self._encode, events) if text is not None]
        if not encoded:
            return
        timeout = self._request_timeout
        if time_left is not None:
            timeout = min(timeout, time_left)
        try:
            request = urllib.request.Request(
                self._url,
                data=('{"events":[' + ",".join(encoded) + "]}").encode("utf-8"),
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                    "User-Agent": f"lelemon-trace-python/{__version__}",
                },
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                response.read()
        except urllib.error.HTTPError as error:
            logger.warning("Lelemon Trace rejected %d events: HTTP %d", len(encoded), error.code)
        except Exception as error:
            logger.warning("Lelemon Trace could not send %d events: %s", len(encoded), error)


def default_client() -> LelemonTrace:
    global _default_client
    with _default_client_lock:
        if _default_client is None:
            _default_client = LelemonTrace()
        return _default_client


def _shutdown_all() -> None:
    for client in list(_clients):
        client.shutdown()


def _reset_all_after_fork() -> None:
    global _default_client_lock
    _default_client_lock = threading.Lock()
    for client in list(_clients):
        client._reset_state()


atexit.register(_shutdown_all)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_all_after_fork)

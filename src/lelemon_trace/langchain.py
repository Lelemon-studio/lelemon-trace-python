from __future__ import annotations

import functools
import logging
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, TypeVar

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

from .client import default_client
from .plain import UNCHANGED, Recurse, plain
from .trace import EventSink, Trace, TraceContext, describe_error, new_id

logger = logging.getLogger("lelemon_trace")

SESSION_METADATA_KEYS = ("lelemon_session_id", "thread_id")
USER_METADATA_KEYS = ("lelemon_user_id",)

PROVIDERS = {
    "amazon_bedrock": "bedrock",
    "bedrock": "bedrock",
    "bedrock_converse": "bedrock",
    "anthropic": "anthropic",
    "openai": "openai",
    "azure": "openai",
    "openrouter": "openrouter",
    "google_genai": "gemini",
    "google_vertexai": "gemini",
}
PROVIDERS_WITH_DISJOINT_TOKENS = {"bedrock", "anthropic"}
PROVIDERS_WITH_SEPARATE_REASONING = {"gemini"}

ROLES = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}
CACHE_WRITE_KEYS = ("cache_creation", "ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
STOP_REASON_KEYS = ("stop_reason", "stopReason", "finish_reason")
PAUSE_EXCEPTIONS = {"GraphBubbleUp"}
CONTENT_FIELDS = ("input", "output", "thinking")

Callback = TypeVar("Callback", bound=Callable[..., Any])


@dataclass
class _Run:
    trace: TraceContext
    kind: str
    span_id: str | None
    parent_span_id: str | None
    name: str
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    started_clock: float = field(default_factory=time.monotonic)
    fields: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def elapsed_ms(self) -> int:
        return int((time.monotonic() - self.started_clock) * 1000)


def _never_raises(callback: Callback) -> Callback:
    @functools.wraps(callback)
    def guarded(*args: Any, **kwargs: Any) -> None:
        try:
            callback(*args, **kwargs)
        except Exception:
            logger.warning("Lelemon Trace could not record %s", callback.__name__, exc_info=True)

    return guarded  # type: ignore[return-value]


class LelemonCallbackHandler(BaseCallbackHandler):
    run_inline = True

    def __init__(
        self,
        client: EventSink | None = None,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        tags: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
        trace_name: str | None = None,
        trace: Trace | None = None,
        capture_content: bool | None = None,
        metadata_keys: Sequence[str] = (),
    ) -> None:
        settings = (session_id, user_id, tags, metadata, trace_name, capture_content)
        if trace is not None and any(setting is not None for setting in settings):
            raise ValueError(
                "With trace=, the session, user, tags, metadata, name and capture_content "
                "are those of the trace"
            )
        if client is None:
            client = trace.sink if trace is not None else default_client()
        if capture_content is None:
            capture_content = trace.capture_content if trace is not None else True
        self._client: EventSink = client
        self._turn = trace
        self._capture_content = capture_content
        self._metadata_keys = tuple(metadata_keys)
        self._session_id = session_id
        self._user_id = user_id
        self._tags = tuple(tags or ())
        self._metadata: dict[str, Any] = _plain(metadata) if metadata else {}
        self._trace_name = trace_name
        self._runs: dict[uuid.UUID, _Run] = {}
        self._lock = threading.Lock()

    @property
    def open_runs(self) -> int:
        with self._lock:
            return len(self._runs)

    @_never_raises
    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        parent = self._find(parent_run_id)
        if parent is not None:
            self._track(
                run_id,
                _Run(parent.trace, "chain", None, parent.span_id or parent.parent_span_id, ""),
            )
            return
        if self._turn is not None:
            self._track(run_id, _Run(self._turn.context, "chain", None, self._turn.span_id, ""))
            return
        name = self._trace_name or _run_name(serialized, kwargs) or "trace"
        run = _Run(self._new_trace(name, metadata), "agent", new_id(), None, name)
        run.fields["input"] = _conversation(inputs)
        self._track(run_id, run)

    @_never_raises
    def on_chain_end(self, outputs: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        run = self._finish(run_id)
        if run is None or run.kind != "agent":
            return
        if kwargs.get("inputs") is not None:
            run.fields["input"] = _conversation(kwargs["inputs"])
        self._emit(run, "success", output=_final_answer(outputs))

    @_never_raises
    def on_chain_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        run = self._finish(run_id)
        if run is None or run.kind != "agent":
            return
        if _is_pause(error):
            self._emit(run, "success")
        else:
            self._emit(run, "error", errorMessage=self._describe(error))

    @_never_raises
    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: list[list[BaseMessage]],
        *,
        run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        conversation = messages[0] if messages else []
        self._start_model_call(
            run_id, parent_run_id, serialized, metadata, kwargs, _plain(conversation)
        )

    @_never_raises
    def on_llm_start(
        self,
        serialized: dict[str, Any] | None,
        prompts: list[str],
        *,
        run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        prompt: Any = prompts[0] if len(prompts) == 1 else prompts
        self._start_model_call(run_id, parent_run_id, serialized, metadata, kwargs, prompt)

    @_never_raises
    def on_llm_new_token(self, token: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        run = self._find(run_id)
        if run is None or "firstTokenMs" in run.fields:
            return
        run.fields["firstTokenMs"] = run.elapsed_ms()
        run.fields["streaming"] = True

    @_never_raises
    def on_llm_end(self, response: LLMResult, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        run = self._finish(run_id)
        if run is None:
            return
        generation = response.generations[0][0] if response.generations else None
        message = getattr(generation, "message", None)
        if message is None:
            self._emit(run, "success", output=getattr(generation, "text", None))
            return
        answer = _model_answer(message)
        usage = _token_usage(message, run.fields["provider"])
        self._emit(run, "success", **answer, **usage)

    @_never_raises
    def on_llm_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        run = self._finish(run_id)
        if run is None:
            return
        self._emit(run, "error", errorMessage=self._describe(error))

    @_never_raises
    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = _run_name(serialized, kwargs) or "tool"
        run = self._child(parent_run_id, "tool", name, metadata)
        run.fields["input"] = _plain(inputs) if inputs is not None else input_str
        if kwargs.get("tool_call_id"):
            run.fields["toolCallId"] = kwargs["tool_call_id"]
        self._track(run_id, run)

    @_never_raises
    def on_tool_end(self, output: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        run = self._finish(run_id)
        if run is None:
            return
        message = _tool_message(output)
        call_id = getattr(message, "tool_call_id", None)
        if call_id:
            run.fields["toolCallId"] = call_id
        content = message.content if message is not None else output
        if getattr(message, "status", None) == "error":
            reason = _text(content) if self._capture_content else "tool returned an error"
            self._emit(run, "error", output=_plain(content), errorMessage=reason)
        else:
            self._emit(run, "success", output=_plain(content))

    @_never_raises
    def on_tool_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        run = self._finish(run_id)
        if run is None:
            return
        if _is_pause(error):
            self._emit(run, "success")
        else:
            self._emit(run, "error", errorMessage=self._describe(error))

    @_never_raises
    def on_retriever_start(
        self,
        serialized: dict[str, Any] | None,
        query: str,
        *,
        run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = _run_name(serialized, kwargs) or "retriever"
        run = self._child(parent_run_id, "retrieval", name, metadata)
        run.fields["input"] = query
        self._track(run_id, run)

    @_never_raises
    def on_retriever_end(self, documents: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        run = self._finish(run_id)
        if run is None:
            return
        self._emit(run, "success", output=_plain(documents))

    @_never_raises
    def on_retriever_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        run = self._finish(run_id)
        if run is None:
            return
        self._emit(run, "error", errorMessage=self._describe(error))

    def _start_model_call(
        self,
        run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None,
        serialized: dict[str, Any] | None,
        metadata: dict[str, Any] | None,
        kwargs: dict[str, Any],
        model_input: Any,
    ) -> None:
        details = metadata or {}
        parameters = kwargs.get("invocation_params") or {}
        model = (
            details.get("ls_model_name")
            or parameters.get("model")
            or parameters.get("model_id")
            or parameters.get("model_name")
            or _run_name(serialized, kwargs)
            or "unknown"
        )
        provider = PROVIDERS.get(str(details.get("ls_provider") or "").lower(), "unknown")
        run = self._child(parent_run_id, "llm", str(model), metadata)
        run.fields.update(model=str(model), provider=provider, input=model_input)
        self._track(run_id, run)

    def _child(
        self,
        parent_run_id: uuid.UUID | None,
        kind: str,
        name: str,
        metadata: dict[str, Any] | None,
    ) -> _Run:
        parent = self._find(parent_run_id)
        details = metadata or {}
        chosen = {key: _plain(details[key]) for key in self._metadata_keys if key in details}
        if parent is not None:
            parent_span_id = parent.span_id or parent.parent_span_id
            return _Run(parent.trace, kind, new_id(), parent_span_id, name, metadata=chosen)
        if self._turn is not None:
            turn = self._turn
            return _Run(turn.context, kind, new_id(), turn.span_id, name, metadata=chosen)
        return _Run(self._new_trace(name, metadata), kind, new_id(), None, name, metadata=chosen)

    def _new_trace(self, name: str, metadata: dict[str, Any] | None) -> TraceContext:
        details = metadata or {}
        return TraceContext(
            trace_id=new_id(),
            name=self._trace_name or name,
            session_id=self._session_id or _first(details, SESSION_METADATA_KEYS),
            user_id=self._user_id or _first(details, USER_METADATA_KEYS),
            tags=self._tags,
            metadata=self._metadata,
        )

    def _describe(self, error: BaseException) -> str | None:
        return describe_error(error, self._capture_content)

    def _track(self, run_id: uuid.UUID, run: _Run) -> None:
        with self._lock:
            self._runs[run_id] = run

    def _find(self, run_id: uuid.UUID | None) -> _Run | None:
        if run_id is None:
            return None
        with self._lock:
            return self._runs.get(run_id)

    def _finish(self, run_id: uuid.UUID) -> _Run | None:
        with self._lock:
            return self._runs.pop(run_id, None)

    def _emit(self, run: _Run, status: str, **result: Any) -> None:
        fields = {**run.fields, **result}
        if not self._capture_content:
            for name in CONTENT_FIELDS:
                fields.pop(name, None)
        self._client.capture(
            run.trace.event(
                run.kind,
                run.name,
                span_id=run.span_id or new_id(),
                parent_span_id=run.parent_span_id,
                status=status,
                duration_ms=run.elapsed_ms(),
                started_at=run.started_at,
                metadata=run.metadata,
                **fields,
            )
        )


def _first(values: dict[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        value = values.get(key)
        if value:
            return str(value)
    return None


def _run_name(serialized: dict[str, Any] | None, kwargs: dict[str, Any]) -> str | None:
    name = kwargs.get("name")
    if name:
        return str(name)
    if serialized:
        if serialized.get("name"):
            return str(serialized["name"])
        identifier = serialized.get("id")
        if isinstance(identifier, list) and identifier:
            return str(identifier[-1])
    return None


def _is_pause(error: BaseException) -> bool:
    return any(base.__name__ in PAUSE_EXCEPTIONS for base in type(error).__mro__)


def _plain(value: Any) -> Any:
    return plain(value, _convert_message)


def _convert_message(value: Any, recurse: Recurse) -> Any:
    if not isinstance(value, BaseMessage):
        return UNCHANGED
    converted: dict[str, Any] = {
        "role": ROLES.get(value.type, value.type),
        "content": recurse(value.content),
    }
    tool_calls = getattr(value, "tool_calls", None)
    if tool_calls:
        converted["tool_calls"] = [
            {"id": call.get("id"), "name": call.get("name"), "args": recurse(call.get("args"))}
            for call in tool_calls
        ]
    tool_call_id = getattr(value, "tool_call_id", None)
    if tool_call_id:
        converted["tool_call_id"] = tool_call_id
    return converted


def _tool_message(output: Any) -> BaseMessage | None:
    if isinstance(output, BaseMessage):
        return output
    update = getattr(output, "update", None)
    messages = update.get("messages") if isinstance(update, dict) else None
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, BaseMessage) and getattr(message, "tool_call_id", None):
                return message
    return None


def _conversation(inputs: Any) -> Any:
    if isinstance(inputs, dict) and "messages" in inputs:
        return _plain(inputs["messages"])
    return _plain(inputs)


def _final_answer(outputs: Any) -> Any:
    if isinstance(outputs, BaseMessage):
        return _text(outputs.content)
    if isinstance(outputs, dict):
        messages = outputs.get("messages")
        if isinstance(messages, list) and messages and isinstance(messages[-1], BaseMessage):
            return _text(messages[-1].content)
    return _plain(outputs)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block if isinstance(block, str) else str(block.get("text", ""))
            for block in content
            if isinstance(block, str) or (isinstance(block, dict) and block.get("type") == "text")
        ]
        return "".join(parts)
    return str(content)


def _thinking(content: Any) -> str | None:
    if not isinstance(content, list):
        return None
    parts = [
        str(block.get("thinking") or block.get("reasoning") or "")
        for block in content
        if isinstance(block, dict) and block.get("type") in ("thinking", "reasoning")
    ]
    joined = "".join(parts)
    return joined or None


def _model_answer(message: BaseMessage) -> dict[str, Any]:
    text = _text(message.content)
    tool_calls = getattr(message, "tool_calls", None) or []
    output: Any = text
    if tool_calls:
        output = [{"type": "text", "text": text}] if text else []
        output.extend(
            {
                "type": "tool_use",
                "id": call.get("id"),
                "name": call.get("name"),
                "input": _plain(call.get("args")),
            }
            for call in tool_calls
        )
    details = getattr(message, "response_metadata", None) or {}
    return {
        "output": output,
        "stopReason": _first(details, STOP_REASON_KEYS),
        "thinking": _thinking(message.content),
    }


def _token_usage(message: BaseMessage, provider: str) -> dict[str, Any]:
    usage = getattr(message, "usage_metadata", None)
    if not usage:
        return {}
    input_details = usage.get("input_token_details") or {}
    output_details = usage.get("output_token_details") or {}
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    cache_read = int(input_details.get("cache_read") or 0)
    cache_write = sum(int(input_details.get(key) or 0) for key in CACHE_WRITE_KEYS)
    reasoning = int(output_details.get("reasoning") or 0)

    if provider in PROVIDERS_WITH_DISJOINT_TOKENS:
        input_tokens = max(0, input_tokens - cache_read - cache_write)
        reasoning = 0
    elif provider in PROVIDERS_WITH_SEPARATE_REASONING:
        output_tokens = max(0, output_tokens - reasoning)

    return {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "cacheReadTokens": cache_read or None,
        "cacheWriteTokens": cache_write or None,
        "reasoningTokens": reasoning or None,
    }

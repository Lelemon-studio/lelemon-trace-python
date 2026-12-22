# lelemon-trace

Python SDK for [Lelemon Trace](https://lelemon.dev). It records each turn of a LangChain or LangGraph agent as one trace, with a span for every model call and every tool call.

## Install

This package is internal. It is not on PyPI; install it from the team repository:

```bash
uv add "lelemon-trace[langchain] @ git+ssh://git@github.com/Lelemon-studio/lelemon-trace-python.git"
```

Requires Python 3.11 or later.

## Use it with LangGraph

```python
from lelemon_trace import LelemonTrace
from lelemon_trace.langchain import LelemonCallbackHandler

client = LelemonTrace(api_key="le_...")
handler = LelemonCallbackHandler(client=client, tags=["copilot"])

result = agent.invoke(
    {"messages": [("user", "What is the balance?")]},
    config={
        "callbacks": [handler],
        "configurable": {"thread_id": "conversation-42"},
        "metadata": {"lelemon_user_id": "user-7"},
    },
)
```

One handler serves every turn and every conversation, including concurrent ones.

Events are sent in the background. On exit the client sends what is pending, for up to five seconds; call `client.shutdown(timeout=...)` yourself to choose another limit.

Without a `client`, the handler uses a shared one configured from `LELEMON_API_KEY`.

## What gets recorded

| Span | Fields |
| --- | --- |
| `agent`, one per turn | name of the graph, input messages, final answer, duration, error |
| `llm`, one per model call | model, provider, messages, answer and tool calls, tokens (input, output, cache read, cache write, reasoning), stop reason, time to first token, duration, error |
| `tool`, one per tool call | tool name, arguments, result, tool call id, duration, error |
| `retrieval`, one per retriever call | retriever name, query, documents, duration, error |

The cost is calculated by Lelemon Trace from the model and the tokens.

A turn that pauses for a person (`interrupt`) is recorded as a success. A model call that fails and is retried on a fallback model shows as an `llm` span with an error followed by another with the fallback model.

## Session and user

The session groups the turns of one conversation. It is taken, in order, from:

1. `session_id` passed to the handler
2. `lelemon_session_id` in the run metadata
3. `thread_id` of the LangGraph run

The user is taken from `user_id` passed to the handler, or from `lelemon_user_id` in the run metadata.

## Client options

| Option | Default | |
| --- | --- | --- |
| `api_key` | `LELEMON_API_KEY` | Project API key. Without one nothing is sent. |
| `endpoint` | `https://api.lelemon.dev` | Base URL, for a self-hosted server. |
| `batch_size` | `10` | Events per request. |
| `flush_interval` | `1.0` | Seconds before a partial batch is sent. |
| `request_timeout` | `10.0` | Seconds per request. |
| `max_pending` | `10000` | Events kept while waiting to be sent. Beyond that, new events are dropped. |
| `disabled` | `False` | Turns the client off. |

The SDK never raises into your application. A failed request is logged on the `lelemon_trace` logger and its events are dropped. An event that cannot be encoded as JSON is skipped without affecting the others.

## Send your own events

```python
client.capture(
    {
        "spanType": "tool",
        "name": "lookup",
        "traceId": trace_id,
        "status": "success",
        "durationMs": 120,
    }
)
```

## Development

```bash
uv sync --all-extras
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

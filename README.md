# lelemon-trace

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Typed](https://img.shields.io/badge/typing-strict-informational)](pyproject.toml)

Python SDK for [Lelemon Trace](https://lelemon.dev), the observability platform for LLM applications. It records each turn of a LangChain, LangGraph or deepagents agent as one trace, with a span for every model call and every tool call, and the cost of the turn.

- One callback handler for every turn and every conversation, including concurrent ones.
- Personal data is redacted before anything leaves the process.
- No dependencies besides `langchain-core`, and it never raises into your application.

For TypeScript, see [`@lelemon-ai/trace`](https://github.com/Lelemon-studio/lelemondev-sdk).

## Install

The package is not on PyPI. Install it from this repository:

```bash
uv add "lelemon-trace[langchain] @ git+https://github.com/Lelemon-studio/lelemon-trace-python.git"
```

or with pip:

```bash
pip install "lelemon-trace[langchain] @ git+https://github.com/Lelemon-studio/lelemon-trace-python.git"
```

To pin a version, add `@<commit>` after `.git`. Where git is not available, such as an image build, use the archive of a commit:

```bash
pip install "lelemon-trace[langchain] @ https://github.com/Lelemon-studio/lelemon-trace-python/archive/<commit>.tar.gz"
```

Requires Python 3.11 or later and `langchain-core` 1.x. The API key of a project is created at [lelemon.dev](https://lelemon.dev).

## Trace an agent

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

Each top-level run becomes a trace. One handler serves every turn and every conversation, including concurrent ones. It works next to other callback handlers.

Without a `client`, the handler uses a shared one configured from `LELEMON_API_KEY`.

## One trace for a turn made of several runs

When a turn calls the model more than once outside the graph (a classifier, then the agent), open the trace yourself and give it to the handler. Every run of the turn hangs from it.

```python
with client.trace(
    "copilot",
    session_id=conversation_id,
    user_id=user_id,
    tags=["operator"],
    metadata={"turn": idempotency_key},
    input=user_message,
) as turn:
    handler = LelemonCallbackHandler(trace=turn, metadata_keys=["model_role"])

    await classifier.ainvoke(messages, {"callbacks": [handler]})
    async for chunk in agent.astream(state, {"callbacks": [handler], "configurable": {...}}):
        ...

    turn.set_output(final_answer)
```

Leaving the block ends the trace, as an error if an exception escapes it. Without `with`, call `turn.end(output=...)` or `turn.end(error=exception)` yourself, in a `finally`; a trace that is never ended has no root span.

The session, user, tags, metadata, name and `capture_content` of the turn are set on the trace, and the handler rejects them when it is given a trace.

A step the callbacks cannot see, such as an action a person rejected, is recorded by hand:

```python
turn.span("tool", "post_entries", input=args, status="error", error="rejected", duration_ms=0)
```

A turn that resumes after a pause is a new run, so it gets its own trace. Use the same `session_id` to keep both in one conversation.

## What gets recorded

| Span | Fields |
| --- | --- |
| `agent`, one per turn | name, input messages, final answer, duration, error |
| `llm`, one per model call | model, provider, messages, answer and tool calls, tokens (input, output, cache read, cache write, reasoning), stop reason, time to first token, duration, error |
| `tool`, one per tool call | tool name, arguments, result, tool call id, duration, error |
| `retrieval`, one per retriever call | retriever name, query, documents, duration, error |

The cost is calculated by Lelemon Trace from the model and the tokens. For Bedrock and Anthropic the input tokens are sent without the cached ones, which is how the server prices them.

- A turn or a tool that pauses for a person (`interrupt`, human-in-the-loop) is a success.
- A tool that returns a `ToolMessage` with `status="error"`, directly or inside a `Command`, is an error.
- Each attempt of a model is its own span. A call that fails and is answered by a fallback model shows as an `llm` span with an error followed by another with the fallback model.
- Of the graph state, only the conversation is recorded as the input of the turn.
- Attached files are left out: `bytes`, `data:` URLs and long base64 text are replaced by their size, wherever they appear, including inside tool results.

`metadata_keys` copies the named keys of the LangChain run metadata into the span. Use it to tell a primary model from a fallback (set `metadata={"model_role": "fallback"}` on the model) or to mark internal calls (`lc_source` is `summarization` for the calls of the summarization middleware).

## Session and user

The session groups the turns of one conversation. With a trace opened by hand it is the `session_id` of the trace. Otherwise it is taken, in order, from:

1. `session_id` passed to the handler
2. `lelemon_session_id` in the run metadata
3. `thread_id` of the LangGraph run

The user is taken from `user_id` passed to the handler, or from `lelemon_user_id` in the run metadata.

## Personal data

Content leaves the process only after it is cleaned, in the background thread.

```python
from lelemon_trace import LelemonTrace, Redaction

client = LelemonTrace(
    redaction=Redaction(
        emails=True,
        phones=True,
        patterns=[r"\b\d{1,2}\.\d{3}\.\d{3}-[\dkK]\b|\b\d{7,8}-[\dkK]\b"],
        keys=["tax_password"],
    )
)
```

| Rule | Effect |
| --- | --- |
| `emails` | E-mail addresses become `[EMAIL]`. |
| `phones` | Runs of nine or more digits become `[PHONE]`. |
| `patterns` | Every match of each regular expression becomes `[REDACTED]`. |
| `keys` | The value of any key containing one of these names becomes `[REDACTED]`. |

The rules apply to every value and every key of inputs, outputs and metadata, and to names, models, tags, tool call ids, error messages, reasoning, and the session and user identifiers. Text that holds JSON, such as the result of a tool, is cleaned key by key as well. Objects are turned into plain values before they are cleaned.

The rules follow `@lelemon-ai/trace`. Credentials (`api_key`, `password`, `secret`, `authorization` and auth tokens) are always hidden, and any text longer than 100,000 characters is cut.

To send no content at all, only names, models, tokens, durations and status:

```python
handler = LelemonCallbackHandler(client=client, capture_content=False)
turn = client.trace("copilot", capture_content=False)
```

With `capture_content=False` an error is reported by its exception type, without its message.

## In a FastAPI service

Create one client for the process and close it on shutdown.

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.traces = LelemonTrace(api_key=settings.lelemon_api_key, redaction=REDACTION)
    try:
        yield
    finally:
        app.state.traces.shutdown(timeout=3)
```

Events are sent from a background thread, so the event loop is never blocked. The callbacks run inline in the loop and do no I/O.

## Client options

| Option | Default | |
| --- | --- | --- |
| `api_key` | `LELEMON_API_KEY` | Project API key. Without one nothing is sent. |
| `endpoint` | `https://api.lelemon.dev` | Base URL, for a self-hosted server. |
| `batch_size` | `10` | Events per request. |
| `flush_interval` | `1.0` | Seconds before a partial batch is sent. |
| `request_timeout` | `10.0` | Seconds per request. |
| `max_pending` | `10000` | Events kept while waiting to be sent. Beyond that, new events are dropped. |
| `redaction` | none | Rules for hiding personal data. |
| `disabled` | `False` | Turns the client off. |

The SDK never raises into your application. A failed request is logged on the `lelemon_trace` logger and its events are dropped. An event that cannot be encoded as JSON is skipped without affecting the others. On exit the client sends what is pending, for up to five seconds.

## Development

```bash
uv sync --all-extras
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

## License

[MIT](LICENSE)

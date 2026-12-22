from __future__ import annotations

import asyncio
import math
import time
from datetime import datetime
from typing import Annotated, Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from lelemon_trace.langchain import LelemonCallbackHandler


class ScriptedModel(BaseChatModel):
    script: list[Any]
    provider: str = "amazon_bedrock"
    model_name: str = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    position: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return {
            "ls_provider": self.provider,
            "ls_model_name": self.model_name,
            "ls_model_type": "chat",
        }

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        step = self.script[self.position]
        self.position += 1
        if isinstance(step, Exception):
            raise step
        return ChatResult(generations=[ChatGeneration(message=step)])


@tool
def consultar_saldo(cuenta: str) -> str:
    """Devuelve el saldo de una cuenta."""
    return f"saldo de {cuenta}: 1500"


@tool
def falla_siempre(motivo: str) -> str:
    """Herramienta que falla."""
    raise RuntimeError(f"no disponible: {motivo}")


def build_agent(model: ScriptedModel, tools: list[Any], handle_tool_errors: bool = True) -> Any:
    def call_model(state: MessagesState) -> dict[str, Any]:
        return {"messages": [model.invoke(state["messages"])]}

    def route(state: MessagesState) -> str:
        return "tools" if state["messages"][-1].tool_calls else END

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=handle_tool_errors))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, ["tools", END])
    graph.add_edge("tools", "model")
    return graph.compile(name="copiloto")


def tool_call_message() -> AIMessage:
    return AIMessage(
        content="Reviso el saldo.",
        tool_calls=[{"name": "consultar_saldo", "args": {"cuenta": "banco"}, "id": "call_1"}],
        usage_metadata={
            "input_tokens": 1200,
            "output_tokens": 40,
            "total_tokens": 1240,
            "input_token_details": {"cache_read": 900, "cache_creation": 100},
        },
        response_metadata={"stopReason": "tool_use"},
    )


def final_message() -> AIMessage:
    return AIMessage(
        content="El saldo es 1500.",
        usage_metadata={"input_tokens": 1300, "output_tokens": 12, "total_tokens": 1312},
        response_metadata={"stop_reason": "end_turn"},
    )


def run_turn(recording_client: Any, **handler_options: Any) -> list[dict[str, Any]]:
    model = ScriptedModel(script=[tool_call_message(), final_message()])
    agent = build_agent(model, [consultar_saldo])
    handler = LelemonCallbackHandler(client=recording_client, **handler_options)
    agent.invoke(
        {"messages": [HumanMessage("¿Cuál es el saldo del banco?")]},
        config={"callbacks": [handler]},
    )
    return recording_client.events


def of_type(events: list[dict[str, Any]], span_type: str) -> list[dict[str, Any]]:
    return [event for event in events if event["spanType"] == span_type]


def test_a_turn_becomes_one_trace_with_a_root_span(recording_client):
    events = run_turn(recording_client)

    assert len({event["traceId"] for event in events}) == 1
    roots = of_type(events, "agent")
    assert len(roots) == 1
    root = roots[0]
    assert root["name"] == "copiloto"
    assert root["status"] == "success"
    assert "parentSpanId" not in root
    assert root["input"] == [{"role": "user", "content": "¿Cuál es el saldo del banco?"}]
    assert root["output"] == "El saldo es 1500."
    assert root["durationMs"] >= 0
    assert events[-1] is root


def test_only_model_calls_and_tools_become_child_spans(recording_client):
    events = run_turn(recording_client)

    root = of_type(events, "agent")[0]
    children = [event for event in events if event is not root]
    assert [event["spanType"] for event in children] == ["llm", "tool", "llm"]
    assert all(event["parentSpanId"] == root["spanId"] for event in children)
    assert len({event["spanId"] for event in events}) == len(events)


def test_a_model_call_reports_model_provider_and_messages(recording_client):
    events = run_turn(recording_client)

    first, second = of_type(events, "llm")
    assert first["provider"] == "bedrock"
    assert first["model"] == "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    assert first["name"] == "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    assert first["input"] == [{"role": "user", "content": "¿Cuál es el saldo del banco?"}]
    assert first["output"] == [
        {"type": "text", "text": "Reviso el saldo."},
        {
            "type": "tool_use",
            "id": "call_1",
            "name": "consultar_saldo",
            "input": {"cuenta": "banco"},
        },
    ]
    assert first["stopReason"] == "tool_use"
    assert first["status"] == "success"
    assert second["output"] == "El saldo es 1500."
    assert second["stopReason"] == "end_turn"
    assert [message["role"] for message in second["input"]] == ["user", "assistant", "tool"]


def test_bedrock_tokens_are_reported_without_overlap(recording_client):
    events = run_turn(recording_client)

    first, second = of_type(events, "llm")
    assert first["inputTokens"] == 200
    assert first["cacheReadTokens"] == 900
    assert first["cacheWriteTokens"] == 100
    assert first["outputTokens"] == 40
    assert second["inputTokens"] == 1300
    assert second["outputTokens"] == 12
    assert "cacheReadTokens" not in second


def test_cache_writes_split_by_ttl_are_added_up(recording_client):
    message = AIMessage(
        content="listo",
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 5,
            "total_tokens": 1005,
            "input_token_details": {
                "cache_read": 0,
                "cache_creation": 0,
                "ephemeral_5m_input_tokens": 300,
                "ephemeral_1h_input_tokens": 200,
            },
        },
    )
    model = ScriptedModel(script=[message])
    model.invoke("hola", config={"callbacks": [LelemonCallbackHandler(client=recording_client)]})

    call = of_type(recording_client.events, "llm")[0]
    assert call["cacheWriteTokens"] == 500
    assert call["inputTokens"] == 500


def test_other_providers_keep_the_totals_the_server_splits(recording_client):
    message = AIMessage(
        content="listo",
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 300,
            "total_tokens": 1300,
            "input_token_details": {"cache_read": 400},
            "output_token_details": {"reasoning": 120},
        },
    )
    model = ScriptedModel(script=[message], provider="openai", model_name="gpt-5")
    model.invoke("hola", config={"callbacks": [LelemonCallbackHandler(client=recording_client)]})

    call = of_type(recording_client.events, "llm")[0]
    assert call["provider"] == "openai"
    assert call["inputTokens"] == 1000
    assert call["cacheReadTokens"] == 400
    assert call["outputTokens"] == 300
    assert call["reasoningTokens"] == 120


def test_a_tool_reports_name_arguments_result_and_call_id(recording_client):
    events = run_turn(recording_client)

    call = of_type(events, "tool")[0]
    assert call["name"] == "consultar_saldo"
    assert call["input"] == {"cuenta": "banco"}
    assert call["output"] == "saldo de banco: 1500"
    assert call["toolCallId"] == "call_1"
    assert call["status"] == "success"
    assert call["durationMs"] >= 0


def test_every_span_carries_its_start_time(recording_client):
    events = run_turn(recording_client)

    starts = [datetime.fromisoformat(event["timestamp"]) for event in events]
    assert all(start.tzinfo is not None for start in starts)
    root = of_type(events, "agent")[0]
    assert datetime.fromisoformat(root["timestamp"]) == min(starts)


def test_session_user_tags_and_trace_name_travel_on_every_span(recording_client):
    events = run_turn(
        recording_client,
        session_id="conversacion-7",
        user_id="contador-3",
        tags=["copiloto"],
        metadata={"empresa": "demo"},
    )

    for event in events:
        assert event["sessionId"] == "conversacion-7"
        assert event["userId"] == "contador-3"
        assert event["tags"] == ["copiloto"]
        assert event["metadata"]["empresa"] == "demo"
        assert event["metadata"]["_traceName"] == "copiloto"


def test_session_and_user_can_come_from_the_run_metadata(recording_client):
    model = ScriptedModel(script=[final_message(), final_message()])
    agent = build_agent(model, [consultar_saldo])
    handler = LelemonCallbackHandler(client=recording_client)

    agent.invoke(
        {"messages": [HumanMessage("hola")]},
        config={
            "callbacks": [handler],
            "metadata": {"lelemon_session_id": "s-1", "lelemon_user_id": "u-1"},
        },
    )
    agent.invoke(
        {"messages": [HumanMessage("hola")]},
        config={"callbacks": [handler], "configurable": {"thread_id": "hilo-9"}},
    )

    first_trace, second_trace = dict.fromkeys(e["traceId"] for e in recording_client.events)
    first = [e for e in recording_client.events if e["traceId"] == first_trace]
    second = [e for e in recording_client.events if e["traceId"] == second_trace]
    assert {e["sessionId"] for e in first} == {"s-1"}
    assert {e["userId"] for e in first} == {"u-1"}
    assert {e["sessionId"] for e in second} == {"hilo-9"}
    assert all("userId" not in e for e in second)


def test_a_failing_tool_is_reported_as_an_error(recording_client):
    failing_call = AIMessage(
        content="",
        tool_calls=[{"name": "falla_siempre", "args": {"motivo": "mantención"}, "id": "call_9"}],
    )
    model = ScriptedModel(script=[failing_call, final_message()])
    agent = build_agent(model, [falla_siempre], handle_tool_errors=False)
    handler = LelemonCallbackHandler(client=recording_client)

    with pytest.raises(RuntimeError):
        agent.invoke({"messages": [HumanMessage("hola")]}, config={"callbacks": [handler]})

    call = of_type(recording_client.events, "tool")[0]
    assert call["name"] == "falla_siempre"
    assert call["status"] == "error"
    assert call["errorMessage"] == "no disponible: mantención"
    root = of_type(recording_client.events, "agent")[0]
    assert root["status"] == "error"
    assert root["errorMessage"] == "no disponible: mantención"


def test_a_failing_model_call_is_reported_with_its_model(recording_client):
    model = ScriptedModel(script=[TimeoutError("el modelo no respondió")])
    handler = LelemonCallbackHandler(client=recording_client)

    with pytest.raises(TimeoutError):
        model.invoke("hola", config={"callbacks": [handler]})

    call = of_type(recording_client.events, "llm")[0]
    assert call["status"] == "error"
    assert call["errorMessage"] == "el modelo no respondió"
    assert call["model"] == "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    assert call["provider"] == "bedrock"


def test_a_model_called_on_its_own_is_its_own_trace(recording_client):
    model = ScriptedModel(script=[final_message()])
    model.invoke("hola", config={"callbacks": [LelemonCallbackHandler(client=recording_client)]})

    assert [event["spanType"] for event in recording_client.events] == ["llm"]
    call = recording_client.events[0]
    assert call["traceId"]
    assert "parentSpanId" not in call


def test_concurrent_turns_do_not_mix_their_traces(recording_client):
    handler = LelemonCallbackHandler(client=recording_client)

    async def one_turn(text: str) -> None:
        model = ScriptedModel(script=[tool_call_message(), final_message()])
        agent = build_agent(model, [consultar_saldo])
        await agent.ainvoke({"messages": [HumanMessage(text)]}, config={"callbacks": [handler]})

    async def both() -> None:
        await asyncio.gather(one_turn("primero"), one_turn("segundo"))

    asyncio.run(both())

    by_trace: dict[str, list[dict[str, Any]]] = {}
    for event in recording_client.events:
        by_trace.setdefault(event["traceId"], []).append(event)
    assert len(by_trace) == 2
    for events in by_trace.values():
        root = of_type(events, "agent")[0]
        assert sorted(event["spanType"] for event in events) == ["agent", "llm", "llm", "tool"]
        assert all(e["parentSpanId"] == root["spanId"] for e in events if e is not root)
    assert sorted(of_type(e, "agent")[0]["input"][0]["content"] for e in by_trace.values()) == [
        "primero",
        "segundo",
    ]


def test_a_finished_turn_leaves_no_state_behind(recording_client):
    handler = LelemonCallbackHandler(client=recording_client)
    model = ScriptedModel(script=[tool_call_message(), final_message()])
    agent = build_agent(model, [consultar_saldo])

    agent.invoke({"messages": [HumanMessage("hola")]}, config={"callbacks": [handler]})

    assert handler.open_runs == 0


def test_a_broken_client_never_breaks_the_agent():
    class BrokenClient:
        def capture(self, event: dict[str, Any]) -> None:
            raise RuntimeError("sin red")

    model = ScriptedModel(script=[tool_call_message(), final_message()])
    agent = build_agent(model, [consultar_saldo])

    result = agent.invoke(
        {"messages": [HumanMessage("hola")]},
        config={"callbacks": [LelemonCallbackHandler(client=BrokenClient())]},
    )

    assert result["messages"][-1].content == "El saldo es 1500."


def test_a_turn_that_pauses_for_a_person_is_not_an_error(recording_client):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command, interrupt

    def ask(state: MessagesState) -> dict[str, Any]:
        answer = interrupt("¿confirmas?")
        return {"messages": [AIMessage(content=f"respuesta: {answer}")]}

    graph = StateGraph(MessagesState)
    graph.add_node("ask", ask)
    graph.add_edge(START, "ask")
    graph.add_edge("ask", END)
    agent = graph.compile(name="copiloto", checkpointer=InMemorySaver())
    handler = LelemonCallbackHandler(client=recording_client)
    config = {"callbacks": [handler], "configurable": {"thread_id": "hilo-1"}}

    agent.invoke({"messages": [HumanMessage("hola")]}, config=config)
    agent.invoke(Command(resume="sí"), config=config)

    roots = of_type(recording_client.events, "agent")
    assert [root["status"] for root in roots] == ["success", "success"]
    assert roots[1]["output"] == "respuesta: sí"
    assert handler.open_runs == 0


def test_a_streamed_model_call_reports_the_time_to_first_token(recording_client):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    model = GenericFakeChatModel(messages=iter([AIMessage(content="hola a todos")]))
    handler = LelemonCallbackHandler(client=recording_client)

    chunks = list(model.stream("saluda", config={"callbacks": [handler]}))

    assert chunks
    call = of_type(recording_client.events, "llm")[0]
    assert call["streaming"] is True
    assert call["firstTokenMs"] >= 0
    assert call["output"] == "hola a todos"


def test_a_tool_that_pauses_for_a_person_is_not_an_error(recording_client):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import interrupt

    @tool
    def pedir_confirmacion(pregunta: str) -> str:
        """Pide confirmación a una persona."""
        return str(interrupt(pregunta))

    asking = AIMessage(
        content="",
        tool_calls=[{"name": "pedir_confirmacion", "args": {"pregunta": "¿sigo?"}, "id": "c1"}],
    )
    model = ScriptedModel(script=[asking, final_message()])

    def call_model(state: MessagesState) -> dict[str, Any]:
        return {"messages": [model.invoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode([pedir_confirmacion]))
    graph.add_edge(START, "model")
    graph.add_edge("model", "tools")
    graph.add_edge("tools", END)
    agent = graph.compile(name="copiloto", checkpointer=InMemorySaver())
    handler = LelemonCallbackHandler(client=recording_client)

    agent.invoke(
        {"messages": [HumanMessage("hola")]},
        config={"callbacks": [handler], "configurable": {"thread_id": "hilo-2"}},
    )

    paused = of_type(recording_client.events, "tool")[0]
    assert paused["name"] == "pedir_confirmacion"
    assert paused["status"] == "success"
    assert "errorMessage" not in paused
    assert of_type(recording_client.events, "agent")[0]["status"] == "success"
    assert handler.open_runs == 0


def test_a_state_that_refers_to_itself_still_gives_one_whole_trace(recording_client):
    from langchain_core.runnables import RunnableLambda

    circular: dict[str, Any] = {"nombre": "demo"}
    circular["yo"] = circular
    model = ScriptedModel(script=[final_message(), final_message()])

    def step(state: dict[str, Any]) -> dict[str, Any]:
        model.invoke("uno")
        model.invoke("dos")
        return state

    RunnableLambda(step, name="turno").invoke(
        circular, config={"callbacks": [LelemonCallbackHandler(client=recording_client)]}
    )

    events = recording_client.events
    assert len({event["traceId"] for event in events}) == 1
    assert [event["spanType"] for event in events] == ["llm", "llm", "agent"]
    assert events[-1]["input"]["nombre"] == "demo"
    assert events[-1]["input"]["yo"] == "[circular]"


def test_numbers_that_json_cannot_carry_are_left_out(recording_client):
    @tool
    def medir(cosa: str) -> dict[str, float]:
        """Mide algo."""
        return {"valor": math.nan, "tope": math.inf, "base": 1.5}

    medir.invoke(
        {"cosa": "x"}, config={"callbacks": [LelemonCallbackHandler(client=recording_client)]}
    )

    assert recording_client.events[0]["output"] == {"valor": None, "tope": None, "base": 1.5}


def test_the_handler_metadata_is_sent_as_plain_values(recording_client):
    class Empresa:
        def __str__(self) -> str:
            return "demo"

    model = ScriptedModel(script=[final_message()])
    handler = LelemonCallbackHandler(client=recording_client, metadata={"empresa": Empresa()})
    model.invoke("hola", config={"callbacks": [handler]})

    assert recording_client.events[0]["metadata"]["empresa"] == "demo"


def test_a_retriever_is_a_span_and_keeps_its_model_calls_in_the_trace(recording_client):
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.runnables import RunnableLambda

    model = ScriptedModel(script=[final_message()])

    class Buscador(BaseRetriever):
        def _get_relevant_documents(self, query: str, *, run_manager: Any) -> list[Document]:
            model.invoke(query, config={"callbacks": run_manager.get_child()})
            return [Document(page_content="circular 12", metadata={"fuente": "sii"})]

    chain = RunnableLambda(lambda query: Buscador().invoke(query), name="rag")
    chain.invoke("iva", config={"callbacks": [LelemonCallbackHandler(client=recording_client)]})

    events = recording_client.events
    assert len({event["traceId"] for event in events}) == 1
    assert [event["spanType"] for event in events] == ["llm", "retrieval", "agent"]
    call, search, root = events
    assert search["name"] == "Buscador"
    assert search["input"] == "iva"
    assert search["output"][0]["page_content"] == "circular 12"
    assert search["parentSpanId"] == root["spanId"]
    assert call["parentSpanId"] == search["spanId"]


def test_a_tool_that_returns_a_command_reports_its_tool_message(recording_client):

    @tool
    def registrar(dato: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
        """Registra un dato."""
        failed = ToolMessage("no se pudo registrar", tool_call_id=tool_call_id, status="error")
        return Command(update={"messages": [failed]})

    registrar.invoke(
        {"type": "tool_call", "name": "registrar", "args": {"dato": "x"}, "id": "call_5"},
        config={"callbacks": [LelemonCallbackHandler(client=recording_client)]},
    )

    call = recording_client.events[0]
    assert call["status"] == "error"
    assert call["output"] == "no se pudo registrar"
    assert call["errorMessage"] == "no se pudo registrar"
    assert call["toolCallId"] == "call_5"


def test_a_streamed_chain_reports_the_input_it_received(recording_client):
    from langchain_core.prompts import ChatPromptTemplate

    chain = ChatPromptTemplate.from_template("{pregunta}") | ScriptedModel(script=[final_message()])
    handler = LelemonCallbackHandler(client=recording_client)

    list(chain.stream({"pregunta": "¿saldo?"}, config={"callbacks": [handler]}))

    root = of_type(recording_client.events, "agent")[0]
    assert root["input"] == {"pregunta": "¿saldo?"}


def test_the_duration_is_the_time_the_step_took(recording_client):
    @tool
    def lenta(cosa: str) -> str:
        """Tarda un poco."""
        time.sleep(0.05)
        return cosa

    lenta.invoke(
        {"cosa": "x"}, config={"callbacks": [LelemonCallbackHandler(client=recording_client)]}
    )

    assert 40 <= recording_client.events[0]["durationMs"] < 2000


def test_runs_are_tracked_only_while_they_are_open(recording_client):
    handler = LelemonCallbackHandler(client=recording_client)
    seen: list[int] = []

    @tool
    def mirar(cosa: str) -> str:
        """Mira cuántos pasos hay abiertos."""
        seen.append(handler.open_runs)
        return cosa

    mirar.invoke({"cosa": "x"}, config={"callbacks": [handler]})

    assert seen == [1]
    assert handler.open_runs == 0


def test_gemini_reasoning_is_reported_apart_from_the_output(recording_client):
    message = AIMessage(
        content="listo",
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 300,
            "total_tokens": 1300,
            "input_token_details": {"cache_read": 400},
            "output_token_details": {"reasoning": 120},
        },
    )
    model = ScriptedModel(script=[message], provider="google_genai", model_name="gemini-2.5-pro")
    model.invoke("hola", config={"callbacks": [LelemonCallbackHandler(client=recording_client)]})

    call = of_type(recording_client.events, "llm")[0]
    assert call["provider"] == "gemini"
    assert call["inputTokens"] == 1000
    assert call["outputTokens"] == 180
    assert call["reasoningTokens"] == 120


def test_a_callback_never_raises_when_the_client_fails():
    import uuid

    class BrokenClient:
        def capture(self, event: dict[str, Any]) -> None:
            raise RuntimeError("sin red")

    handler = LelemonCallbackHandler(client=BrokenClient())
    run_id = uuid.uuid4()

    handler.on_tool_start({"name": "x"}, "entrada", run_id=run_id)
    handler.on_tool_end("salida", run_id=run_id)

    assert handler.open_runs == 0


def test_in_async_code_the_handler_runs_without_leaving_the_event_loop(recording_client):
    import threading

    threads: set[int] = set()

    class ThreadRecordingClient:
        def capture(self, event: dict[str, Any]) -> None:
            threads.add(threading.get_ident())
            recording_client.capture(event)

    async def one_turn() -> int:
        model = ScriptedModel(script=[tool_call_message(), final_message()])

        @tool("consultar_saldo")
        async def consultar_saldo_remoto(cuenta: str) -> str:
            """Devuelve el saldo de una cuenta."""
            return f"saldo de {cuenta}: 1500"

        async def call_model(state: MessagesState) -> dict[str, Any]:
            return {"messages": [await model.ainvoke(state["messages"])]}

        def route(state: MessagesState) -> str:
            return "tools" if state["messages"][-1].tool_calls else END

        graph = StateGraph(MessagesState)
        graph.add_node("model", call_model)
        graph.add_node("tools", ToolNode([consultar_saldo_remoto]))
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", route, ["tools", END])
        graph.add_edge("tools", "model")
        agent = graph.compile(name="copiloto")
        handler = LelemonCallbackHandler(client=ThreadRecordingClient())
        await agent.ainvoke({"messages": [HumanMessage("hola")]}, config={"callbacks": [handler]})
        return threading.get_ident()

    loop_thread = asyncio.run(one_turn())

    assert sorted(event["spanType"] for event in recording_client.events) == [
        "agent",
        "llm",
        "llm",
        "tool",
    ]
    assert threads == {loop_thread}


class TurnClient:
    def __init__(self, recording_client: Any) -> None:
        from lelemon_trace import LelemonTrace

        self.client = LelemonTrace(api_key="le_test", flush_interval=60)
        self.client.capture = recording_client.capture


def test_several_runs_of_one_turn_share_its_trace(recording_client):
    client = TurnClient(recording_client).client
    turn = client.trace("copiloto", session_id="conversacion-7", input="¿saldo?")
    handler = LelemonCallbackHandler(trace=turn)
    classifier = ScriptedModel(script=[final_message()], model_name="us.anthropic.claude-haiku-4-5")
    model = ScriptedModel(script=[tool_call_message(), final_message()])
    agent = build_agent(model, [consultar_saldo])

    classifier.invoke("¿es una pregunta?", config={"callbacks": [handler]})
    agent.invoke({"messages": [HumanMessage("¿saldo?")]}, config={"callbacks": [handler]})
    turn.end(output="El saldo es 1500.")

    events = recording_client.events
    assert {event["traceId"] for event in events} == {turn.trace_id}
    assert [event["spanType"] for event in events] == ["llm", "llm", "tool", "llm", "agent"]
    assert all(e["parentSpanId"] == turn.span_id for e in events[:-1])
    assert events[-1]["spanId"] == turn.span_id
    assert {event["sessionId"] for event in events} == {"conversacion-7"}
    assert {event["metadata"]["_traceName"] for event in events} == {"copiloto"}
    assert handler.open_runs == 0


def test_content_can_be_left_out(recording_client):
    failing = AIMessage(
        content="",
        tool_calls=[{"name": "falla_siempre", "args": {"motivo": "rut 1-9"}, "id": "c1"}],
    )
    model = ScriptedModel(script=[failing])
    agent = build_agent(model, [falla_siempre], handle_tool_errors=False)
    handler = LelemonCallbackHandler(client=recording_client, capture_content=False)

    with pytest.raises(RuntimeError):
        agent.invoke({"messages": [HumanMessage("dato privado")]}, config={"callbacks": [handler]})

    events = recording_client.events
    assert [event["spanType"] for event in events] == ["llm", "tool", "agent"]
    for event in events:
        assert "input" not in event
        assert "output" not in event
        assert "thinking" not in event
    call, failed, root = events
    assert call["model"] == "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    assert failed["name"] == "falla_siempre"
    assert failed["errorMessage"] == "RuntimeError"
    assert root["errorMessage"] == "RuntimeError"


def test_chosen_run_metadata_is_copied_to_the_span(recording_client):
    model = ScriptedModel(
        script=[final_message()],
        metadata={"id_del_modelo": "respaldo", "lc_source": "summarization", "otro": "no"},
    )
    handler = LelemonCallbackHandler(
        client=recording_client,
        metadata={"empresa": "demo"},
        metadata_keys=["id_del_modelo", "lc_source", "ausente"],
    )

    model.invoke("hola", config={"callbacks": [handler]})

    assert recording_client.events[0]["metadata"] == {
        "empresa": "demo",
        "_traceName": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "id_del_modelo": "respaldo",
        "lc_source": "summarization",
    }


def test_attached_files_are_not_sent(recording_client):
    picture = "A" * 5000
    message = HumanMessage(
        content=[
            {"type": "text", "text": "revisa esta cartola"},
            {"type": "image", "base64": picture, "mime_type": "image/png"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + picture}},
            {"type": "document", "source": {"type": "base64", "data": picture}},
            {"type": "document", "document": {"source": {"bytes": picture.encode()}}},
        ]
    )
    model = ScriptedModel(script=[final_message()])
    model.invoke([message], config={"callbacks": [LelemonCallbackHandler(client=recording_client)]})

    blocks = recording_client.events[0]["input"][0]["content"]
    assert blocks[0] == {"type": "text", "text": "revisa esta cartola"}
    assert blocks[1]["image_url"]["url"] == "[5022 characters left out]"
    assert blocks[2]["image_url"]["url"] == "[5022 characters left out]"
    assert blocks[3]["source"]["data"] == "[5000 characters left out]"
    assert blocks[4]["document"]["source"]["bytes"] == "[5000 bytes left out]"


def test_the_root_reports_the_conversation_and_not_the_rest_of_the_state(recording_client):
    from langchain_core.runnables import RunnableLambda

    def step(state: dict[str, Any]) -> dict[str, Any]:
        return {"messages": [AIMessage(content="listo")], "files": state["files"]}

    RunnableLambda(step, name="copiloto").invoke(
        {"messages": [HumanMessage("hola")], "files": {"skill.md": "x" * 100}},
        config={"callbacks": [LelemonCallbackHandler(client=recording_client)]},
    )

    root = recording_client.events[0]
    assert root["input"] == [{"role": "user", "content": "hola"}]
    assert root["output"] == "listo"


def test_chosen_metadata_reaches_model_calls_inside_a_graph_and_inside_a_turn(recording_client):
    client = TurnClient(recording_client).client
    turn = client.trace("copiloto")
    handler = LelemonCallbackHandler(trace=turn, metadata_keys=["id_del_modelo"])
    alone = ScriptedModel(script=[final_message()], metadata={"id_del_modelo": "clasificador"})
    inside = ScriptedModel(script=[final_message()], metadata={"id_del_modelo": "respaldo"})

    alone.invoke("hola", config={"callbacks": [handler]})
    build_agent(inside, [consultar_saldo]).invoke(
        {"messages": [HumanMessage("hola")]}, config={"callbacks": [handler]}
    )

    roles = [event["metadata"]["id_del_modelo"] for event in recording_client.events]
    assert roles == ["clasificador", "respaldo"]


def test_without_content_a_failed_tool_message_and_the_reasoning_stay_home(recording_client):
    @tool
    def buscar(rut: str) -> str:
        """Busca un contribuyente."""
        return "x"

    thinking = AIMessage(
        content=[
            {"type": "thinking", "thinking": "el rut 12.345.678-5 es de Ana"},
            {"type": "text", "text": "listo"},
        ]
    )
    handler = LelemonCallbackHandler(client=recording_client, capture_content=False)
    run_id = __import__("uuid").uuid4()

    ScriptedModel(script=[thinking]).invoke("hola", config={"callbacks": [handler]})
    handler.on_tool_start({"name": "buscar"}, "12.345.678-5", run_id=run_id)
    handler.on_tool_end(
        ToolMessage("no existe 12.345.678-5", tool_call_id="c1", status="error"), run_id=run_id
    )

    call, failed = recording_client.events
    assert "12.345.678-5" not in str(recording_client.events)
    assert "thinking" not in call
    assert failed["status"] == "error"
    assert failed["errorMessage"] == "tool returned an error"


def test_the_reasoning_is_reported_when_content_is_captured(recording_client):
    thinking = AIMessage(
        content=[
            {"type": "thinking", "thinking": "pienso"},
            {"type": "text", "text": "listo"},
        ]
    )
    handler = LelemonCallbackHandler(client=recording_client)

    ScriptedModel(script=[thinking]).invoke("hola", config={"callbacks": [handler]})

    assert recording_client.events[0]["thinking"] == "pienso"
    assert recording_client.events[0]["output"] == "listo"


def test_a_handler_follows_its_turn_on_whether_to_send_content(recording_client):
    client = TurnClient(recording_client).client
    turn = client.trace("copiloto", input="privado", capture_content=False)
    handler = LelemonCallbackHandler(trace=turn)

    ScriptedModel(script=[final_message()]).invoke("privado", config={"callbacks": [handler]})
    turn.end(output="privado")

    assert "privado" not in str(recording_client.events)
    assert [event["spanType"] for event in recording_client.events] == ["llm", "agent"]


def test_a_handler_bound_to_a_turn_rejects_its_own_trace_settings(recording_client):
    client = TurnClient(recording_client).client
    turn = client.trace("copiloto")

    with pytest.raises(ValueError):
        LelemonCallbackHandler(trace=turn, session_id="otra")
    with pytest.raises(ValueError):
        LelemonCallbackHandler(trace=turn, tags=["x"])


def test_whether_to_send_content_is_decided_on_the_turn(recording_client):
    client = TurnClient(recording_client).client
    turn = client.trace("copiloto")

    with pytest.raises(ValueError):
        LelemonCallbackHandler(trace=turn, capture_content=False)

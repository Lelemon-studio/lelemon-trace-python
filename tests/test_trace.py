from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest

from lelemon_trace import LelemonTrace, Redaction


def started_client(recording_client):
    client = LelemonTrace(api_key="le_test", flush_interval=60)
    client.capture = recording_client.capture
    return client


def test_a_turn_is_a_trace_whose_root_is_sent_when_it_ends(recording_client):
    client = started_client(recording_client)

    turn = client.trace(
        "copiloto",
        session_id="conversacion-7",
        user_id="contador-3",
        tags=["copiloto"],
        metadata={"perfil": "operador"},
        input="¿Cuál es el saldo?",
    )
    assert recording_client.events == []
    turn.end(output="El saldo es 1500.")

    assert len(recording_client.events) == 1
    root = recording_client.events[0]
    assert root["spanType"] == "agent"
    assert root["name"] == "copiloto"
    assert root["status"] == "success"
    assert root["input"] == "¿Cuál es el saldo?"
    assert root["output"] == "El saldo es 1500."
    assert root["sessionId"] == "conversacion-7"
    assert root["userId"] == "contador-3"
    assert root["tags"] == ["copiloto"]
    assert root["metadata"] == {"perfil": "operador", "_traceName": "copiloto"}
    assert root["traceId"] == turn.trace_id
    assert root["spanId"] == turn.span_id
    assert uuid.UUID(turn.trace_id) and uuid.UUID(turn.span_id)
    assert "parentSpanId" not in root
    assert root["durationMs"] >= 0
    assert datetime.fromisoformat(root["timestamp"]).tzinfo is not None


def test_a_step_recorded_by_hand_hangs_from_the_turn(recording_client):
    client = started_client(recording_client)
    turn = client.trace("copiloto", session_id="conversacion-7")
    began = datetime(2026, 12, 21, 15, 0, 0, tzinfo=UTC)

    turn.span(
        "tool",
        "contabilizar",
        input={"mes": "11"},
        output="rechazada por la persona",
        status="error",
        error="rechazada",
        duration_ms=120,
        started_at=began,
        metadata={"decision": "reject"},
    )

    step = recording_client.events[0]
    assert step["spanType"] == "tool"
    assert step["name"] == "contabilizar"
    assert step["traceId"] == turn.trace_id
    assert step["parentSpanId"] == turn.span_id
    assert step["spanId"] != turn.span_id
    assert step["input"] == {"mes": "11"}
    assert step["output"] == "rechazada por la persona"
    assert step["status"] == "error"
    assert step["errorMessage"] == "rechazada"
    assert step["durationMs"] == 120
    assert datetime.fromisoformat(step["timestamp"]) == began
    assert step["sessionId"] == "conversacion-7"
    assert step["metadata"] == {"decision": "reject", "_traceName": "copiloto"}


def test_a_turn_that_fails_inside_a_with_block_is_an_error(recording_client):
    client = started_client(recording_client)

    with pytest.raises(RuntimeError), client.trace("copiloto") as turn:
        turn.set_output("a medias")
        raise RuntimeError("sin conexión")

    root = recording_client.events[0]
    assert root["status"] == "error"
    assert root["errorMessage"] == "sin conexión"


def test_a_with_block_sends_the_output_that_was_set(recording_client):
    client = started_client(recording_client)

    with client.trace("copiloto") as turn:
        turn.set_output("listo")

    root = recording_client.events[0]
    assert root["status"] == "success"
    assert root["output"] == "listo"


def test_ending_a_turn_twice_sends_its_root_once(recording_client):
    client = started_client(recording_client)
    turn = client.trace("copiloto")

    turn.end(output="uno")
    turn.end(output="dos")

    assert [event["output"] for event in recording_client.events] == ["uno"]


def test_personal_data_is_hidden_before_it_leaves(ingest_server):
    client = LelemonTrace(
        api_key="le_test",
        endpoint=ingest_server.url,
        flush_interval=60,
        redaction=Redaction(
            emails=True,
            phones=True,
            patterns=[r"\b\d{1,2}\.\d{3}\.\d{3}-[\dkK]\b|\b\d{7,8}-[\dkK]\b"],
            keys=["clave_sii"],
        ),
    )

    client.capture(
        {
            "name": "turno",
            "sessionId": "12.345.678-5:conv-1",
            "userId": "ana@ejemplo.cl",
            "inputTokens": 912345678,
            "input": [{"role": "user", "content": "Soy 12.345.678-5, ana@ejemplo.cl, 912345678"}],
            "output": {"texto": "RUT 7654321-K anotado", "clave_sii": "secreta"},
            "errorMessage": "falló para ana@ejemplo.cl",
            "thinking": "el rut 12.345.678-5",
            "metadata": {"contacto": "ana@ejemplo.cl", "authorization": "Bearer abc"},
        }
    )
    client.shutdown()

    event = ingest_server.events()[0]
    assert event["sessionId"] == "[REDACTED]:conv-1"
    assert event["userId"] == "[EMAIL]"
    assert event["inputTokens"] == 912345678
    assert event["input"] == [{"role": "user", "content": "Soy [REDACTED], [EMAIL], [PHONE]"}]
    assert event["output"] == {"texto": "RUT [REDACTED] anotado", "clave_sii": "[REDACTED]"}
    assert event["errorMessage"] == "falló para [EMAIL]"
    assert event["thinking"] == "el rut [REDACTED]"
    assert event["metadata"] == {"contacto": "[EMAIL]", "authorization": "[REDACTED]"}


def test_without_redaction_only_credentials_are_hidden(ingest_server):
    client = LelemonTrace(api_key="le_test", endpoint=ingest_server.url, flush_interval=60)

    client.capture(
        {
            "name": "turno",
            "input": {"api_key": "sk-123", "access_token": "abc", "correo": "ana@ejemplo.cl"},
            "output": {"cacheReadTokens": 5, "password": "x"},
        }
    )
    client.shutdown()

    event = ingest_server.events()[0]
    assert event["input"] == {
        "api_key": "[REDACTED]",
        "access_token": "[REDACTED]",
        "correo": "ana@ejemplo.cl",
    }
    assert event["output"] == {"cacheReadTokens": 5, "password": "[REDACTED]"}


def test_very_long_text_is_cut(ingest_server):
    client = LelemonTrace(api_key="le_test", endpoint=ingest_server.url, flush_interval=60)
    text = "palabra " * 20_000

    client.capture({"name": "turno", "output": text})
    client.shutdown()

    assert ingest_server.events()[0]["output"] == text[:100_000] + "...[truncated]"


RUT = r"\b\d{1,2}\.\d{3}\.\d{3}-[\dkK]\b|\b\d{7,8}-[\dkK]\b"
SENTINELS = ("12.345.678-5", "ana@ejemplo.cl", "hunter2", "clave-sii")


def redacting_client(ingest_server):
    return LelemonTrace(
        api_key="le_test",
        endpoint=ingest_server.url,
        flush_interval=60,
        redaction=Redaction(emails=True, phones=True, patterns=[RUT], keys=["Tax_Password"]),
    )


def sent_text(ingest_server) -> str:
    import json

    return json.dumps(ingest_server.events(), ensure_ascii=False)


def test_objects_given_to_a_turn_are_cleaned_like_any_other_value(ingest_server):
    from dataclasses import dataclass
    from types import MappingProxyType

    from langchain_core.messages import AIMessage, HumanMessage
    from pydantic import BaseModel

    class Ficha(BaseModel):
        correo: str
        password: str
        tax_password: str

    @dataclass
    class Cliente:
        rut: str
        api_key: str

    client = redacting_client(ingest_server)
    turn = client.trace("turno", input=HumanMessage("mi rut 12.345.678-5 correo ana@ejemplo.cl"))
    turn.span(
        "tool",
        "a",
        input=Ficha(correo="ana@ejemplo.cl", password="hunter2", tax_password="clave-sii"),
    )
    turn.span("tool", "b", input=Cliente(rut="12.345.678-5", api_key="hunter2"))
    turn.span("tool", "c", input={"ana@ejemplo.cl", "12.345.678-5"})
    turn.span("tool", "d", input=b"12.345.678-5 ana@ejemplo.cl")
    turn.span(
        "tool", "e", input=MappingProxyType({"password": "hunter2", "correo": "ana@ejemplo.cl"})
    )
    turn.span("tool", "f", input=("12.345.678-5", 1))
    turn.end(output=AIMessage("tu rut es 12.345.678-5"))
    client.shutdown()

    sent = sent_text(ingest_server)
    assert len(ingest_server.events()) == 7
    for sentinel in SENTINELS:
        assert sentinel not in sent
    assert ingest_server.events()[5]["input"] == ["[REDACTED]", 1]


def test_every_text_field_and_every_key_is_cleaned(ingest_server):
    client = redacting_client(ingest_server)

    client.capture(
        {
            "name": "buscar 12.345.678-5",
            "model": "ana@ejemplo.cl",
            "toolCallId": "id-ana@ejemplo.cl",
            "tags": ["cliente:12.345.678-5"],
            "input": {"12.345.678-5": "saldo", "ana@ejemplo.cl": 1},
            "metadata": {"_traceName": "turno de ana@ejemplo.cl"},
        }
    )
    client.shutdown()

    event = ingest_server.events()[0]
    assert event["name"] == "buscar [REDACTED]"
    assert event["model"] == "[EMAIL]"
    assert event["toolCallId"] == "[EMAIL]"
    assert event["tags"] == ["cliente:[REDACTED]"]
    assert event["input"] == {"[REDACTED]": "saldo", "[EMAIL]": 1}
    assert event["metadata"] == {"_traceName": "turno de [EMAIL]"}


def test_keys_are_hidden_inside_text_that_is_json(ingest_server):
    client = redacting_client(ingest_server)

    client.capture(
        {
            "name": "herramienta",
            "output": '{"tax_password": "clave-sii", "refresh_token": "hunter2", "saldo": 10}',
            "input": '[{"id_token": "hunter2"}, "ana@ejemplo.cl"]',
        }
    )
    client.shutdown()

    import json

    event = ingest_server.events()[0]
    assert json.loads(event["output"]) == {
        "tax_password": "[REDACTED]",
        "refresh_token": "[REDACTED]",
        "saldo": 10,
    }
    assert json.loads(event["input"]) == [{"id_token": "[REDACTED]"}, "[EMAIL]"]


def test_the_rules_apply_in_the_documented_order_before_cutting(ingest_server):
    client = LelemonTrace(
        api_key="le_test",
        endpoint=ingest_server.url,
        flush_interval=60,
        redaction=Redaction(phones=True, patterns=[r"\d{4}", RUT]),
    )
    padding = "a " * 49_996

    client.capture({"name": "turno", "input": "fono 987654321", "output": padding + "12.345.678-5"})
    client.shutdown()

    event = ingest_server.events()[0]
    assert event["input"] == "fono [REDACTED][REDACTED]1"
    assert "12.345" not in event["output"]
    assert event["output"].endswith("...[truncated]")
    assert len(event["output"]) == 100_000 + len("...[truncated]")


def test_long_text_without_an_address_is_cleaned_quickly(ingest_server):
    import time

    client = redacting_client(ingest_server)
    text = ("abcdefghij" * 12_000) + " fin"

    client.capture({"name": "turno", "output": {"texto": text[:90_000] + " x"}})
    started = time.monotonic()
    client.shutdown()

    assert time.monotonic() - started < 1.0
    assert len(ingest_server.events()) == 1


def test_attached_content_is_left_out_whatever_its_shape(ingest_server):
    blob = "QUJD" * 15_000
    client = LelemonTrace(api_key="le_test", endpoint=ingest_server.url, flush_interval=60)
    turn = client.trace("turno")

    turn.span(
        "tool", "archivo", input={"file": {"file_data": blob}, "image_data": blob, "Data": blob}
    )
    turn.span(
        "tool",
        "texto",
        output=f"![x](data:image/png;base64,{blob}) y DATA:application/pdf;base64,{blob}",
    )
    turn.span("tool", "crudo", output=blob)
    turn.span("tool", "bytes", output=bytes(15_000))
    turn.span("tool", "enteros", output={"data": list(range(256)) * 20})
    turn.span("tool", "corto", output={"data": "QUJD" * 10, "nota": "texto normal " * 200})
    client.shutdown()

    events = ingest_server.events()
    assert all(len(str(event)) < 4_000 for event in events)
    assert events[0]["input"]["image_data"] == "[60000 characters left out]"
    assert events[1]["output"] == "![x]([60022 characters left out]) y [60028 characters left out]"
    assert events[2]["output"] == "[60000 characters left out]"
    assert events[3]["output"] == "[15000 bytes left out]"
    assert events[4]["output"] == {"data": "[5120 bytes left out]"}
    assert events[5]["output"] == {"data": "QUJD" * 10, "nota": "texto normal " * 200}


def test_a_turn_without_content_sends_no_content(ingest_server):
    client = redacting_client(ingest_server)

    with (
        pytest.raises(ValueError),
        client.trace("copiloto", input="soy 12.345.678-5", capture_content=False) as turn,
    ):
        turn.span(
            "tool", "buscar", input="x 12.345.678-5", output="y", error="no existe 12.345.678-5"
        )
        turn.set_output("secreto")
        raise ValueError("no existe 12.345.678-5")

    client.shutdown()
    step, root = ingest_server.events()
    for event in (step, root):
        assert "input" not in event
        assert "output" not in event
    assert step["errorMessage"] == "error"
    assert root["errorMessage"] == "ValueError"


def test_what_a_turn_records_is_what_it_was_given_at_that_moment(recording_client):
    client = started_client(recording_client)
    question = ["pregunta"]
    arguments = {"monto": 100}

    turn = client.trace("turno", input=question)
    turn.span("tool", "pagar", input=arguments)
    question.append("respuesta posterior")
    arguments["monto"] = 999
    turn.end()

    step, root = recording_client.events
    assert step["input"] == {"monto": 100}
    assert root["input"] == ["pregunta"]


def test_a_turn_never_raises_into_the_application(recording_client):
    class BrokenSink:
        def capture(self, event):
            raise OSError("sin red")

    class Unprintable(Exception):
        def __str__(self) -> str:
            raise RuntimeError("no se puede imprimir")

    from lelemon_trace import Trace

    turn = Trace(BrokenSink(), "turno")
    turn.span("tool", "x", started_at="ayer")
    turn.end()

    client = started_client(recording_client)
    with pytest.raises(Unprintable), client.trace("turno"):
        raise Unprintable()

    assert recording_client.events[0]["errorMessage"] == "Unprintable"


def test_a_start_time_without_a_zone_is_taken_as_utc(recording_client):
    client = started_client(recording_client)
    turn = client.trace("turno")

    turn.span("tool", "x", started_at=datetime(2026, 12, 21, 15, 0, 0))

    assert recording_client.events[0]["timestamp"] == "2026-12-21T15:00:00+00:00"


def test_the_root_reports_when_the_turn_began_and_how_long_it_took(recording_client):
    import time

    client = started_client(recording_client)
    before = datetime.now(UTC)
    turn = client.trace("turno")
    time.sleep(0.05)
    after = datetime.now(UTC)
    turn.end()

    root = recording_client.events[0]
    assert before <= datetime.fromisoformat(root["timestamp"]) <= after
    assert 40 <= root["durationMs"] < 2000


def test_rules_given_as_a_single_text_are_one_rule():
    from lelemon_trace.redaction import Sanitizer

    sanitizer = Sanitizer(Redaction(patterns="abc", keys="rut"))

    assert sanitizer.text("a b c abc") == "a b c [REDACTED]"
    assert sanitizer.value({"total": 1, "RUT": "x"}) == {"total": 1, "RUT": "[REDACTED]"}
    with pytest.raises(TypeError):
        Redaction(patterns=[b"abc"])


def test_files_inside_text_that_is_json_or_printed_bytes_are_left_out(ingest_server):
    import json

    blob = "QUJD" * 15_000
    client = LelemonTrace(api_key="le_test", endpoint=ingest_server.url, flush_interval=60)

    client.capture(
        {
            "name": "herramienta",
            "output": json.dumps({"data": blob, "nombre": "cartola.pdf"}),
            "input": str(bytes(15_000)),
        }
    )
    client.shutdown()

    event = ingest_server.events()[0]
    assert json.loads(event["output"]) == {
        "data": "[60000 characters left out]",
        "nombre": "cartola.pdf",
    }
    assert event["input"] == "[60003 characters left out]"

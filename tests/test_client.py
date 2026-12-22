from __future__ import annotations

import os
import signal
import socket
import threading
import time

from lelemon_trace import LelemonTrace, default_client


def test_flush_posts_the_pending_events_to_the_ingest_endpoint(ingest_server):
    client = LelemonTrace(api_key="le_test", endpoint=ingest_server.url, flush_interval=60)

    client.capture({"spanType": "tool", "name": "buscar", "status": "success"})
    client.flush()

    assert len(ingest_server.requests) == 1
    request = ingest_server.requests[0]
    assert request["path"] == "/api/v1/ingest"
    assert request["authorization"] == "Bearer le_test"
    assert request["content_type"] == "application/json"
    assert request["body"] == {
        "events": [{"spanType": "tool", "name": "buscar", "status": "success"}]
    }
    client.shutdown()


def test_a_full_batch_is_sent_without_waiting_for_flush(ingest_server):
    client = LelemonTrace(
        api_key="le_test", endpoint=ingest_server.url, batch_size=3, flush_interval=60
    )

    for index in range(3):
        client.capture({"name": f"evento-{index}", "status": "success"})

    assert ingest_server.wait_for_requests(1)
    assert [event["name"] for event in ingest_server.events()] == [
        "evento-0",
        "evento-1",
        "evento-2",
    ]
    client.shutdown()


def test_pending_events_are_sent_when_the_interval_elapses(ingest_server):
    client = LelemonTrace(api_key="le_test", endpoint=ingest_server.url, flush_interval=0.05)

    client.capture({"name": "solo", "status": "success"})

    assert ingest_server.wait_for_requests(1)
    assert ingest_server.events() == [{"name": "solo", "status": "success"}]
    client.shutdown()


def test_events_larger_than_a_batch_are_split_across_requests(ingest_server):
    client = LelemonTrace(
        api_key="le_test", endpoint=ingest_server.url, batch_size=2, flush_interval=60
    )

    for index in range(5):
        client.capture({"name": f"evento-{index}", "status": "success"})
    client.flush()

    assert all(len(request["body"]["events"]) <= 2 for request in ingest_server.requests)
    assert sorted(event["name"] for event in ingest_server.events()) == [
        f"evento-{index}" for index in range(5)
    ]
    client.shutdown()


def test_shutdown_sends_what_is_still_pending(ingest_server):
    client = LelemonTrace(api_key="le_test", endpoint=ingest_server.url, flush_interval=60)

    client.capture({"name": "ultimo", "status": "success"})
    client.shutdown()

    assert ingest_server.events() == [{"name": "ultimo", "status": "success"}]


def test_a_failing_server_never_raises_into_the_application(ingest_server):
    ingest_server.status = 500
    client = LelemonTrace(api_key="le_test", endpoint=ingest_server.url, flush_interval=60)

    client.capture({"name": "perdido", "status": "success"})
    client.flush()
    client.shutdown()

    assert len(ingest_server.requests) == 1


def test_an_unreachable_server_never_raises_into_the_application():
    with socket.socket() as placeholder:
        placeholder.bind(("127.0.0.1", 0))
        free_port = placeholder.getsockname()[1]
    client = LelemonTrace(
        api_key="le_test",
        endpoint=f"http://127.0.0.1:{free_port}",
        flush_interval=60,
        request_timeout=0.5,
    )

    client.capture({"name": "perdido", "status": "success"})
    client.flush()

    assert client.pending == 0
    client.shutdown()


def test_without_an_api_key_nothing_is_sent(ingest_server, monkeypatch):
    monkeypatch.delenv("LELEMON_API_KEY", raising=False)
    client = LelemonTrace(endpoint=ingest_server.url, flush_interval=60)

    client.capture({"name": "ignorado", "status": "success"})
    client.flush()
    client.shutdown()

    assert client.enabled is False
    assert ingest_server.requests == []


def test_the_api_key_is_read_from_the_environment(ingest_server, monkeypatch):
    monkeypatch.setenv("LELEMON_API_KEY", "le_del_entorno")
    client = LelemonTrace(endpoint=ingest_server.url, flush_interval=60)

    client.capture({"name": "uno", "status": "success"})
    client.flush()
    client.shutdown()

    assert ingest_server.requests[0]["authorization"] == "Bearer le_del_entorno"


def test_values_that_are_not_json_are_sent_as_text(ingest_server):
    client = LelemonTrace(api_key="le_test", endpoint=ingest_server.url, flush_interval=60)

    client.capture({"name": "raro", "input": {"valor": object.__new__(_Opaque)}})
    client.flush()
    client.shutdown()

    assert ingest_server.events() == [{"name": "raro", "input": {"valor": "opaco"}}]


class _Opaque:
    def __repr__(self) -> str:
        return "opaco"


def test_a_partial_batch_waits_for_the_interval(ingest_server):
    client = LelemonTrace(api_key="le_test", endpoint=ingest_server.url, flush_interval=60)

    client.capture({"name": "espera", "status": "success"})

    assert ingest_server.wait_for_requests(1, timeout=0.3) is False
    client.shutdown()


def test_an_event_that_cannot_be_encoded_does_not_drop_the_others(ingest_server):
    circular: dict[str, object] = {}
    circular["yo"] = circular
    client = LelemonTrace(api_key="le_test", endpoint=ingest_server.url, flush_interval=60)

    client.capture({"name": "bueno-1"})
    client.capture({"name": "circular", "input": circular})
    client.capture({"name": "clave-rara", "input": {("a", "b"): 1}})
    client.capture({"name": "no-finito", "output": float("nan")})
    client.capture({"name": "imposible", "durationMs": float("nan")})
    client.capture({"name": "bueno-2"})
    client.shutdown()

    events = ingest_server.events()
    assert [event["name"] for event in events] == [
        "bueno-1",
        "circular",
        "clave-rara",
        "no-finito",
        "bueno-2",
    ]
    assert events[1]["input"] == {"yo": "[circular]"}
    assert events[2]["input"] == {"('a', 'b')": 1}
    assert events[3]["output"] is None


def test_the_queue_keeps_only_the_configured_number_of_events(ingest_server):
    client = LelemonTrace(
        api_key="le_test",
        endpoint=ingest_server.url,
        batch_size=100,
        flush_interval=60,
        max_pending=5,
    )

    for index in range(20):
        client.capture({"name": f"evento-{index}"})
    client.shutdown()

    assert [event["name"] for event in ingest_server.events()] == [
        f"evento-{index}" for index in range(5)
    ]


def test_shutdown_gives_up_after_its_timeout(ingest_server):
    ingest_server.delay = 0.3
    client = LelemonTrace(
        api_key="le_test", endpoint=ingest_server.url, batch_size=1, flush_interval=60
    )
    for index in range(30):
        client.capture({"name": f"evento-{index}"})

    started = time.monotonic()
    client.shutdown(timeout=0.5)

    assert time.monotonic() - started < 2.0
    assert 1 <= len(ingest_server.requests) < 30


def test_a_second_shutdown_waits_for_the_one_in_progress(ingest_server):
    ingest_server.delay = 0.2
    client = LelemonTrace(
        api_key="le_test", endpoint=ingest_server.url, batch_size=1, flush_interval=60
    )
    for index in range(3):
        client.capture({"name": f"evento-{index}"})

    first = threading.Thread(target=client.shutdown)
    first.start()
    time.sleep(0.05)
    client.shutdown()

    assert len(ingest_server.events()) == 3
    first.join()


def test_a_forked_process_can_keep_capturing(ingest_server):
    ingest_server.delay = 0.5
    client = LelemonTrace(
        api_key="le_test", endpoint=ingest_server.url, batch_size=1, flush_interval=60
    )
    client.capture({"name": "antes-del-fork"})
    time.sleep(0.1)

    pid = os.fork()
    if pid == 0:
        signal.alarm(3)
        client.capture({"name": "en-el-hijo"})
        os._exit(0 if client.pending == 1 else 7)
    _, status = os.waitpid(pid, 0)

    assert os.WIFEXITED(status)
    assert os.WEXITSTATUS(status) == 0
    client.shutdown()


def test_the_default_client_is_shared():
    assert default_client() is default_client()

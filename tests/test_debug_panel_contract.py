"""The debug panel's HTTP contract, tested without opening a socket.

``handle_request(method, path)`` is a pure router returning
``(status, headers, body)``, so the whole API surface can be asserted directly.
That matters more than usual here: the panel is the one component a user points a
browser at, and three of its behaviours were wrong in ways only a request table
makes visible — a POST answered like a GET, a route that matched any prefix, and
a static-file check that accepted sibling directories.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from morainet.debug_panel import PanelStore, get_panel_store
from morainet.debug_panel import server as panel_server


@pytest.fixture(autouse=True)
def clean_store() -> Any:
    """Every test starts from an empty panel store."""
    store = get_panel_store()
    store.clear()
    yield store
    store.clear()


def _json_body(body: str | bytes) -> Any:
    return json.loads(body.decode("utf-8") if isinstance(body, bytes) else body)


def _get(path: str) -> tuple[int, dict[str, Any], str | bytes]:
    return panel_server.handle_request("GET", path)


def _post(path: str) -> tuple[int, dict[str, Any], str | bytes]:
    return panel_server.handle_request("POST", path)


# ---------------------------------------------------------------------------
# Routing table
# ---------------------------------------------------------------------------

def test_health_endpoint() -> None:
    status, headers, body = _get("/health")
    assert status == 200
    assert headers["Content-Type"] == "application/json"
    assert _json_body(body)["status"] == "ok"


@pytest.mark.parametrize("path", ["/", "/index.html", "/panel"])
def test_panel_html_is_served(path: str) -> None:
    status, headers, body = _get(path)
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    assert "Morainet Debug Panel" in body  # type: ignore[operator]


def test_summary_is_empty_before_any_run() -> None:
    status, _, body = _get("/api/summary")
    assert status == 200
    assert _json_body(body) == {
        "total_runs": 0,
        "completed_runs": 0,
        "total_tokens": 0,
        "total_tool_calls": 0,
        "total_memory_retrievals": 0,
    }


def test_runs_list_and_detail(clean_store: PanelStore) -> None:
    clean_store.start_run("run-1", "what is up")
    clean_store.finish_run("run-1", "fine", 12, 3.5)

    status, _, body = _get("/api/runs")
    assert status == 200
    runs = _json_body(body)
    assert [r["run_id"] for r in runs] == ["run-1"]

    status, _, body = _get("/api/runs/run-1")
    assert status == 200
    assert _json_body(body)["final_answer"] == "fine"


def test_unknown_run_is_404_json() -> None:
    status, headers, body = _get("/api/runs/missing")
    assert status == 404
    assert headers["Content-Type"] == "application/json"
    assert _json_body(body) == {"error": "not found"}


def test_events_can_be_filtered_by_run(clean_store: PanelStore) -> None:
    clean_store.start_run("a", "q")
    clean_store.start_run("b", "q")
    clean_store.add_event("a", "llm", {"tokens": 3})
    clean_store.add_event("b", "llm", {"tokens": 4})

    _, _, body = _get("/api/events")
    assert len(_json_body(body)) == 2

    _, _, body = _get("/api/events?run_id=a")
    events = _json_body(body)
    assert [e["run_id"] for e in events] == ["a"]

    _, _, body = _get("/api/events/a")
    assert [e["kind"] for e in _json_body(body)] == ["llm"]


def test_clear_empties_the_store(clean_store: PanelStore) -> None:
    clean_store.start_run("run-1", "q")
    status, _, body = _post("/api/clear")
    assert status == 200
    assert _json_body(body) == {"ok": True}
    assert clean_store.get_runs() == []


def test_unknown_path_is_404_json() -> None:
    status, _, body = _get("/api/nope")
    assert status == 404
    assert _json_body(body) == {"error": "not found"}


def test_json_responses_are_cors_enabled() -> None:
    _, headers, _ = _get("/api/summary")
    assert headers["Access-Control-Allow-Origin"] == "*"


# ---------------------------------------------------------------------------
# Bugs this table caught
# ---------------------------------------------------------------------------

def test_post_to_a_read_endpoint_is_405_not_200() -> None:
    """A POST used to fall through to the GET handler and return data."""
    status, headers, body = _post("/api/summary")
    assert status == 405
    assert headers["Allow"] == "GET, POST"
    assert "error" in _json_body(body)


def test_events_route_does_not_match_any_prefix() -> None:
    """/api/eventsfoo used to be served by the events handler."""
    status, _, body = _get("/api/eventsfoo")
    assert status == 404
    assert _json_body(body) == {"error": "not found"}


def test_static_files_reject_sibling_directories(tmp_path: Path) -> None:
    """`…/static` is a string prefix of `…/static_evil` — that is not containment."""
    static = tmp_path / "static"
    evil = tmp_path / "static_evil"
    static.mkdir()
    evil.mkdir()
    (static / "app.css").write_text("body{}", encoding="utf-8")
    (evil / "leak.txt").write_text("SECRET", encoding="utf-8")

    status, headers, body = panel_server._serve_static("app.css", static_dir=static)
    assert status == 200
    assert headers["Content-Type"] == "text/css"
    assert body == b"body{}"

    status, _, _ = panel_server._serve_static("../static_evil/leak.txt", static_dir=static)
    assert status == 404, "traversal into a sibling directory must be refused"


@pytest.mark.parametrize(
    "requested",
    [
        "../static_evil/leak.txt",
        "..\\static_evil\\leak.txt",      # Windows separator
        "sub/../../leak.txt",
        "sub/app.css",                     # subdirectories are not served at all
        "/etc/passwd",                     # absolute path
        "C:\\Windows\\win.ini",
        "..",
        "",
        ".",
    ],
)
def test_static_files_refuse_anything_but_a_flat_name(
    tmp_path: Path, requested: str
) -> None:
    """Only a bare file name is ever joined onto the static root."""
    static = tmp_path / "static"
    static.mkdir()
    (static / "app.css").write_text("body{}", encoding="utf-8")
    (tmp_path / "leak.txt").write_text("SECRET", encoding="utf-8")

    status, _, body = panel_server._serve_static(requested, static_dir=static)
    assert status == 404, f"{requested!r} must not be served"
    assert b"SECRET" not in (body if isinstance(body, bytes) else body.encode())


def test_static_files_reject_missing_file(tmp_path: Path) -> None:
    static = tmp_path / "static"
    static.mkdir()
    status, _, _ = panel_server._serve_static("nope.js", static_dir=static)
    assert status == 404


# ---------------------------------------------------------------------------
# End to end: the router through a real socket
# ---------------------------------------------------------------------------

def test_real_http_round_trip() -> None:
    """Exercises the handler glue: send_response, headers, and body encoding."""
    import threading
    import urllib.error
    import urllib.request

    server = panel_server._make_server(port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[0], server.server_address[1]
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=5) as response:
            assert response.status == 200
            assert response.headers["Content-Type"] == "application/json"
            assert json.loads(response.read())["status"] == "ok"

        # urlopen raises on 4xx, so the status is checked from the exception.
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(f"http://{host}:{port}/api/nope", timeout=5)
        assert excinfo.value.code == 404
        assert json.loads(excinfo.value.read()) == {"error": "not found"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

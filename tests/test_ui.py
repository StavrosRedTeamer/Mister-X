import http.client
import json
import re
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest

from misterx import ui

SAMPLE = json.loads((Path(__file__).parent / "ui" / "sample.json").read_text())
PAGE = Path(ui.__file__).parent / "web" / "index.html"


@contextmanager
def server(info=lambda: SAMPLE["model"], rows=lambda t: SAMPLE["tokens"], off=lambda t: SAMPLE["off"]):
    srv = ui.make_server(info, rows, off)
    thread = threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()


def call(srv, method, path, body=None, headers=None):
    """Raw request: every header, Host included, is exactly what the test says."""
    port = srv.server_address[1]
    sent = {"Host": f"127.0.0.1:{port}"}
    if body is not None:
        sent["Content-Type"] = "application/json"
        sent["Content-Length"] = str(len(body))
    sent.update(headers or {})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    for name, value in sent.items():
        if value is not None:
            conn.putheader(name, value.format(port=port))
    conn.endheaders(body)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp, data


def post(srv, path, payload=None, **kw):
    body = json.dumps(payload if payload is not None else {"text": "The capital"}).encode()
    resp, data = call(srv, "POST", path, body, **kw)
    return resp.status, json.loads(data)


def test_binds_only_to_loopback():
    with server() as srv:
        assert srv.server_address[0] == "127.0.0.1"


def test_endpoints_return_the_contract_shapes():
    with server() as srv:
        resp, data = call(srv, "GET", "/api/info")
        assert (resp.status, json.loads(data)) == (200, {"model": SAMPLE["model"]})
        assert post(srv, "/api/rows") == (200, {"tokens": SAMPLE["tokens"]})
        assert post(srv, "/api/off") == (200, {"off": SAMPLE["off"]})
        assert post(srv, "/api/rows", headers={"Host": "localhost:{port}", "Origin": "http://localhost:{port}"})[0] == 200
        assert post(srv, "/api/rows", headers={"Origin": "http://127.0.0.1:{port}"})[0] == 200
        assert post(srv, "/api/rows", headers={"Content-Type": "application/json; charset=utf-8"})[0] == 200


@pytest.mark.parametrize("host", ["evil.example:{port}", "127.0.0.1", "127.0.0.1:1", "localhost.evil:{port}", None])
def test_foreign_host_is_refused(host):
    with server() as srv:
        for path in ("/", "/api/info"):
            assert call(srv, "GET", path, headers={"Host": host})[0].status == 403
        assert post(srv, "/api/rows", headers={"Host": host})[0] == 403


@pytest.mark.parametrize("origin", ["http://evil.example", "null", "https://127.0.0.1:{port}", "http://127.0.0.1:1"])
def test_foreign_origin_is_refused(origin):
    with server() as srv:
        assert call(srv, "GET", "/api/info", headers={"Origin": origin})[0].status == 403
        assert post(srv, "/api/off", headers={"Origin": origin})[0] == 403


@pytest.mark.parametrize("ctype", ["text/plain", "application/x-www-form-urlencoded", None])
def test_post_must_be_json_content_type(ctype):
    with server() as srv:
        assert post(srv, "/api/rows", headers={"Content-Type": ctype})[0] == 415


@pytest.mark.parametrize("body", [b"{", b"[]", b"{}", b'{"text": 3}', b"\xff\xfe\x00", b"[" * 60000])
def test_bad_body_is_400(body):
    with server() as srv:
        resp, data = call(srv, "POST", "/api/rows", body)
        assert resp.status == 400 and json.loads(data)["error"]


@pytest.mark.parametrize("length", [None, "abc", "-1"])
def test_bad_content_length_is_400(length):
    with server() as srv:
        resp, _ = call(srv, "POST", "/api/rows", b"", headers={"Content-Length": length})
        assert resp.status == 400


def test_big_body_is_413():
    with server() as srv:
        assert post(srv, "/api/rows", {"text": "a" * 70000})[0] == 413


def test_engine_errors_reach_the_page():
    def bad(text):
        raise ValueError("the sentence is empty")

    def broken(text):
        raise RuntimeError("llama-server died")

    with server(rows=bad, off=broken) as srv:
        assert post(srv, "/api/rows") == (400, {"error": "the sentence is empty"})
        assert post(srv, "/api/off") == (500, {"error": "llama-server died"})

    with server(info=lambda: broken("x")) as srv:
        resp, data = call(srv, "GET", "/api/info")
        assert (resp.status, json.loads(data)) == (500, {"error": "llama-server died"})


def test_off_missing_is_404():
    with server(off=None) as srv:
        status, data = post(srv, "/api/off")
        assert status == 404 and "off" in data["error"]


def test_unknown_paths_are_404():
    with server() as srv:
        for path in ("/index.html", "/../ui.py", "/%2e%2e/ui.py", "/api/nothing", "/favicon.ico"):
            assert call(srv, "GET", path)[0].status == 404
        assert post(srv, "/api/nothing")[0] == 404


def test_page_is_served_with_safety_headers():
    with server() as srv:
        resp, data = call(srv, "GET", "/")
        assert resp.status == 200 and resp.headers["Content-Type"].startswith("text/html")
        assert data == PAGE.read_bytes()
        csp = resp.headers["Content-Security-Policy"]
        assert "default-src 'none'" in csp and "connect-src 'self'" in csp
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["Cache-Control"] == "no-store"


def test_page_loads_nothing_from_outside():
    source = PAGE.read_text().lower()
    for banned in ("http://", "https://", "<link", "@import", "url(", " src="):
        assert banned not in source, banned


def test_page_never_parses_strings_as_html():
    source = PAGE.read_text()
    assert not re.search(r"innerHTML|insertAdjacentHTML|document\.write|outerHTML|HTMLUnsafe|createContextualFragment|DOMParser|srcdoc|eval\(|new Function", source)


def test_script_text_stays_json_data():
    nasty = "<script>alert(1)</script>"
    tokens = [{"text": nasty, "id": 1, "reads": []}]
    with server(rows=lambda t: tokens) as srv:
        resp, data = call(srv, "POST", "/api/rows", json.dumps({"text": nasty}).encode())
        assert resp.headers["Content-Type"].startswith("application/json")
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert json.loads(data) == {"tokens": tokens}


def test_off_runs_one_at_a_time_and_rows_still_answers():
    started, release = threading.Event(), threading.Event()
    running, peak = [], []

    def slow_off(text):
        running.append(1)
        peak.append(len(running))
        started.set()
        release.wait(10)
        running.pop()
        return SAMPLE["off"]

    with server(off=slow_off) as srv:
        results = []
        threads = [threading.Thread(target=lambda: results.append(post(srv, "/api/off")[0])) for _ in range(2)]
        for t in threads:
            t.start()
        assert started.wait(5)
        assert post(srv, "/api/rows")[0] == 200
        assert not results
        release.set()
        for t in threads:
            t.join(10)
        assert results == [200, 200] and max(peak) == 1


def test_serve_prints_url_and_closes_on_ctrl_c(monkeypatch, capsys):
    opened, closed = [], []

    def stop(self, *a):
        raise KeyboardInterrupt

    close = ui.ThreadingHTTPServer.server_close
    monkeypatch.setattr(ui.ThreadingHTTPServer, "serve_forever", stop)
    monkeypatch.setattr(ui.ThreadingHTTPServer, "server_close", lambda self: (closed.append(1), close(self)))
    monkeypatch.setattr(ui.webbrowser, "open", opened.append)
    ui.serve(lambda: SAMPLE["model"], lambda t: [], None, open_browser=False)
    assert "http://127.0.0.1:" in capsys.readouterr().out
    assert closed and not opened

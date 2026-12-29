"""Local web page for Mister-X: standard library only, reachable only from this computer."""

import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources

MAX_BODY = 64 * 1024
CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


class _Handler(BaseHTTPRequestHandler):
    timeout = 30  # a client that never sends its body must not hold a thread forever

    def log_message(self, format, *args):
        pass

    def _send(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, value):
        self._send(status, json.dumps(value).encode())

    def _error(self, status, message):
        self._json(status, {"error": message})

    def _local(self):
        """Refuse DNS rebinding (Host) and requests made by other sites (Origin)."""
        port = self.server.server_address[1]
        hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in hosts and (origin is None or origin in [f"http://{h}" for h in hosts]):
            return True
        self._error(403, "only the Mister-X page on this computer may use this server")
        return False

    def _engine(self, key, call):
        try:
            body = json.dumps({key: call()}).encode()
        except ValueError as e:
            self._error(400, str(e))
        except Exception as e:
            print(f"mister-x: {type(e).__name__}: {e}", file=sys.stderr)
            self._error(500, str(e) or type(e).__name__)
        else:
            self._send(200, body)

    def do_GET(self):
        if not self._local():
            return
        if self.path == "/":
            page = resources.files("misterx").joinpath("web", "index.html").read_bytes()
            self._send(200, page, "text/html; charset=utf-8")
        elif self.path == "/api/info":
            self._engine("model", self.server.info)
        else:
            self._error(404, "not found")

    def do_POST(self):
        if not self._local():
            return
        if self.path not in ("/api/rows", "/api/off"):
            return self._error(404, "not found")
        if self.path == "/api/off" and self.server.off is None:
            return self._error(404, "turning the memory off is not available for this model")
        if self.headers.get_content_type() != "application/json" or "Content-Type" not in self.headers:
            return self._error(415, "send the request as application/json")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = -1
        if length < 0:
            return self._error(400, "missing or invalid Content-Length")
        if length > MAX_BODY:
            # drain a reasonable amount so that the client can read the answer
            self.rfile.read(min(length, 16 * MAX_BODY))
            return self._error(413, "the sentence is too long")
        try:
            text = json.loads(self.rfile.read(length))["text"]
        except (ValueError, KeyError, TypeError, RecursionError):
            text = None
        if not isinstance(text, str):
            return self._error(400, 'expected JSON like {"text": "a sentence"}')
        if self.path == "/api/rows":
            self._engine("tokens", lambda: self.server.rows(text))
        else:
            with self.server.off_lock:  # the engine runs one "off" at a time
                self._engine("off", lambda: self.server.off(text))


class _Server(ThreadingHTTPServer):
    daemon_threads = True  # Ctrl+C must not wait for a minutes-long "off"

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):  # the browser went away
            super().handle_error(request, client_address)


def check_port(port: int) -> None:
    """Find out that the port is taken before the long work, not after."""
    try:
        make_server(None, None, None, port).server_close()
    except OSError as e:
        raise OSError(f"cannot use port {port}: {e.strerror or e}") from None


def make_server(info, rows, off, port: int = 0) -> ThreadingHTTPServer:
    server = _Server(("127.0.0.1", port), _Handler)
    server.info, server.rows, server.off = info, rows, off
    server.off_lock = threading.Lock()
    return server


def serve(info, rows, off, port: int = 0, *, open_browser: bool = True) -> None:
    server = make_server(info, rows, off, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Mister-X is at {url}  (Ctrl+C to stop)", flush=True)
    try:
        if open_browser:
            # a thread, because a text-mode browser would block before we start serving
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

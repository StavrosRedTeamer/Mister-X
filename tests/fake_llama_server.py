#!/usr/bin/env python3
"""Fake llama-server for Mister-X tests: serves /health and /completion from a GGUF table."""

import json
import math
import mmap
import os
import struct
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODE = os.environ.get("MISTERX_FAKE_MODE", "normal")
PIDFILE = os.environ.get("MISTERX_FAKE_PIDFILE")


def arg(name):
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
    return None


def skip_value(data, pos, vtype):
    if vtype == 8:  # string
        n = struct.unpack_from("<Q", data, pos)[0]
        return pos + 8 + n
    if vtype == 9:  # array
        sub, n = struct.unpack_from("<IQ", data, pos)
        pos += 12
        for _ in range(n):
            pos = skip_value(data, pos, sub)
        return pos
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    return pos + sizes[vtype]


def table_geometry(path):
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if mm[:4] != b"GGUF":
        raise SystemExit("not a GGUF file")
    _version, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, 4)
    pos = 24
    alignment = 32
    for _ in range(n_kv):
        n = struct.unpack_from("<Q", mm, pos)[0]
        pos += 8
        key = mm[pos : pos + n].decode("utf-8", "replace")
        pos += n
        vtype = struct.unpack_from("<I", mm, pos)[0]
        pos += 4
        if key == "general.alignment" and vtype == 4:
            alignment = struct.unpack_from("<I", mm, pos)[0]
        pos = skip_value(mm, pos, vtype)
    n = struct.unpack_from("<Q", mm, pos)[0]
    pos += 8 + n  # tensor name
    n_dims = struct.unpack_from("<I", mm, pos)[0]
    pos += 4
    dims = struct.unpack_from(f"<{n_dims}Q", mm, pos)
    pos += 8 * n_dims
    qtype, offset = struct.unpack_from("<IQ", mm, pos)
    pos += 12
    data_offset = (pos + alignment - 1) // alignment * alignment + offset
    row_dim, n_rows = dims[0], dims[1]
    return mm, data_offset, row_dim, n_rows, qtype


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"status": "ok"})
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        asked = json.loads(self.rfile.read(length))
        expected = {"n_predict": 1, "n_probs": 100, "cache_prompt": False, "temperature": 0}
        if {k: asked.get(k) for k in expected} != expected:
            return self.send_json(400, {"error": {"message": f"unexpected request {asked}"}})
        if MODE == "error":
            return self.send_json(500, {"error": {"message": "boom from fake server"}})
        if MODE == "slow":
            time.sleep(30)
        if MODE == "ignore":
            probs = [0.1, 0.2, 0.3, 0.4]
        else:
            mm, offset, row_dim, n_rows, _qtype = self.server.geometry
            n = row_dim * n_rows
            vals = struct.unpack_from(f"<{n}f", mm, offset)
            x = math.tanh(sum(vals) / n / 1000.0)
            logits = [x * (i + 1) for i in range(4)]
            top_logit = max(logits)
            exps = [math.exp(v - top_logit) for v in logits]
            total = sum(exps)
            probs = [e / total for e in exps]
        top = [{"id": i, "token": "same", "logprob": math.log(p)} for i, p in enumerate(probs)]
        self.send_json(200, {"completion_probabilities": [{"top_logprobs": top}]})


class Server(ThreadingHTTPServer):
    daemon_threads = True


def main():
    if PIDFILE:
        with open(PIDFILE, "w") as f:
            f.write(str(os.getpid()))
        with open(os.path.splitext(PIDFILE)[0] + ".args", "w") as f:
            f.write(" ".join(sys.argv[1:]))
    if MODE == "exit":
        print("error: unknown argument: --ple", file=sys.stderr, flush=True)
        sys.exit(2)
    host = arg("--host") or "127.0.0.1"
    port = int(arg("--port") or "8080")
    server = Server((host, port), Handler)
    server.geometry = None if MODE == "ignore" else table_geometry(arg("--ple"))
    server.serve_forever()


if __name__ == "__main__":
    main()

"""Work on a copy of the n-gram table and compare the next-token answer."""
from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.client import HTTPException

import gguf
import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
from gguf.quants import dequantize

from .lookup import encode
from .table import TABLE_TENSOR, TURN_OFF_TYPES, _read_header

SWAP_TEXT = "Once upon a time there was a small village near the sea."
MAX_TOKENS = 32
TOP = 10
BLOCK = 16 * 1024 * 1024
MARGIN = 1 << 30  # disk space to leave free
_SAMPLE = 1000  # rows compared with the model before each use


class AblateError(ValueError):
    pass


def _source_file(source):
    if source._memmap is None:
        raise AblateError("turning the memory off needs the whole model on this computer")
    if not source.can_turn_off:
        raise AblateError(f"the table type {source.qtype} cannot be turned off: use {', '.join(TURN_OFF_TYPES)}")
    return source._memmap.filename, int(source._memmap.offset)


def _copy_header(copy):
    hdr = _read_header(copy)
    if len(hdr.tensors) != 1 or hdr.tensors[0].name != TABLE_TENSOR:
        raise AblateError(f"{copy} is not a table-only working copy: it must hold only {TABLE_TENSOR}")
    return hdr, hdr.tensors[0]


def _check_target(source, copy):
    src, _ = _source_file(source)
    try:
        same = os.path.samefile(src, copy)
    except OSError:
        raise AblateError(f"the working copy {copy} does not exist; create it first") from None
    if same:
        raise AblateError("the working copy is the original model file: Mister-X never writes to the model")
    hdr, t = _copy_header(copy)
    if t.qtype != int(source._qtype_enum) or t.shape != (source.row_dim, source.n_rows) or t.abs_offset + source.size_bytes != hdr.size:
        raise AblateError(f"{copy} does not match the model table (same type, shape and size are required)")
    return hdr, t


def _copy_raw(copy, tensor, ids, bpr):
    mm = np.memmap(copy, dtype=np.uint8, mode="r", offset=tensor.abs_offset, shape=(tensor.shape[1], bpr))
    return np.array(mm[ids], dtype=np.uint8, copy=True)


def _check_copy(source, copy):
    hdr, t = _check_target(source, copy)
    ids = np.random.default_rng(0).choice(source.n_rows, size=min(_SAMPLE, source.n_rows), replace=False)
    if not np.array_equal(_copy_raw(copy, t, ids, source._bytes_per_row), source.raw(ids)):
        raise AblateError(f"{copy} does not match the original table: create the working copy again from the model")
    return hdr, t


def _fsync_dir(path):
    with contextlib.suppress(OSError):
        fd = os.open(os.path.dirname(os.path.abspath(path)) or ".", os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)


def _stream_copy(src, offset, dst, nbytes):
    with open(src, "rb") as s:
        s.seek(offset)
        left = nbytes
        while left:
            chunk = s.read(min(BLOCK, left))
            if not chunk:
                raise AblateError("the model file ended before the table ended")
            dst.write(chunk)
            left -= len(chunk)


def make_copy(source, out) -> None:
    src, src_off = _source_file(source)
    if os.path.lexists(out):
        raise AblateError(f"the working copy {out} already exists: choose a new path or remove it")
    folder = os.path.dirname(os.path.abspath(out)) or "."
    if not os.path.isdir(folder):
        raise AblateError(f"the folder for the working copy does not exist: {folder}")
    free, need = shutil.disk_usage(folder).free, source.size_bytes + MARGIN
    if free < need:
        raise AblateError(f"not enough free space in {folder}: need {need / 1e9:.2f} GB, {free / 1e9:.2f} GB free")
    part = out + ".part"
    try:
        with contextlib.closing(gguf.GGUFWriter(part, source.family)) as w:
            w.add_tensor_info(TABLE_TENSOR, (source.n_rows, source._bytes_per_row), np.dtype("uint8"), source.size_bytes, raw_dtype=source._qtype_enum)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_ti_data_to_file()
            f = w.fout[0]
            w.write_padding(f, f.tell())
            f.flush()
            _stream_copy(src, src_off, f, source.size_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, out)
        _fsync_dir(out)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(part)
        raise


def read_copy(copy) -> np.ndarray:
    _, t = _copy_header(copy)
    row_dim, n_rows = t.shape
    qtype = GGMLQuantizationType(t.qtype)
    block, size = GGML_QUANT_SIZES[qtype]
    mm = np.memmap(copy, dtype=np.uint8, mode="r", offset=t.abs_offset, shape=(n_rows, size * (row_dim // block)))
    return np.asarray(dequantize(np.array(mm), qtype))


@contextlib.contextmanager
def _locked(copy):
    try:
        import fcntl
    except ImportError:
        raise AblateError("turning the memory off is not supported on Windows: use Linux or macOS") from None
    try:
        f = open(copy, "rb")
    except OSError as e:
        raise AblateError(f"cannot open the working copy {copy}: {e.strerror}") from None
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        raise AblateError(f"the working copy {copy} is already in use by another misterx") from None
    try:
        yield
    finally:
        f.close()


def _journal(copy):
    return os.path.realpath(copy) + ".off.json"  # the same file whatever name the copy is opened with


def _save_journal(copy, ids):
    path = _journal(copy)
    with open(path, "wb", buffering=0) as f:
        f.write(json.dumps([int(i) for i in ids]).encode())
        os.fsync(f.fileno())
    _fsync_dir(path)


def _drop_journal(copy):
    path = _journal(copy)
    os.remove(path)
    _fsync_dir(path)


def _write_rows(copy, offset, ids, data):
    if not ids: return
    with open(copy, "r+b", buffering=0) as f:
        for row, raw in zip(ids, data):
            f.seek(offset + row * len(raw))
            f.write(raw)
        os.fsync(f.fileno())


def _restore_rows(source, copy, t, ids):
    ids = list(dict.fromkeys(int(i) for i in ids))
    _write_rows(copy, t.abs_offset, ids, source.raw(ids))
    return len(ids)


def _restore_all(source, copy, t):
    src, src_off = _source_file(source)
    bpr, n_rows = source._bytes_per_row, source.n_rows
    step = max(1, BLOCK // bpr)
    changed = 0
    with open(src, "rb") as sf, open(copy, "r+b", buffering=0) as cf:
        for start in range(0, n_rows, step):
            n = min(step, n_rows - start)
            sf.seek(src_off + start * bpr)
            want = sf.read(n * bpr)
            cf.seek(t.abs_offset + start * bpr)
            have = cf.read(n * bpr)
            if want == have:
                continue
            a = np.frombuffer(want, np.uint8).reshape(n, bpr)
            diff = np.nonzero((a != np.frombuffer(have, np.uint8).reshape(n, bpr)).any(axis=1))[0]
            for i in diff:
                cf.seek(t.abs_offset + (start + int(i)) * bpr)
                cf.write(a[i])
            changed += len(diff)
        os.fsync(cf.fileno())
    return changed


def _recover_locked(source, copy):
    path = _journal(copy)
    if not os.path.exists(path):
        return 0
    _, t = _check_target(source, copy)
    try:
        with open(path, "rb") as f:
            ids = json.loads(f.read())
        if type(ids) is not list or any(type(i) is not int or not 0 <= i < source.n_rows for i in ids):
            raise ValueError
    except (OSError, ValueError):
        print(f"misterx: the journal {path} is damaged or incomplete; restoring the whole copy from the model", file=sys.stderr, flush=True)
        changed = _restore_all(source, copy, t)
    else:
        changed = _restore_rows(source, copy, t, ids)
    _drop_journal(copy)
    return changed


def recover(source, copy) -> int:
    with _locked(copy):
        _source_file(source)
        _check_target(source, copy)
        return _recover_locked(source, copy)


@contextlib.contextmanager
def _replaced(source, copy, tensor, ids, with_ids):
    _save_journal(copy, ids)
    try:
        raw = np.zeros((len(ids), source._bytes_per_row), np.uint8) if with_ids is None else source.raw(with_ids)
        _write_rows(copy, tensor.abs_offset, ids, raw)
        yield
    finally:
        _restore_rows(source, copy, tensor, ids)
        _drop_journal(copy)


@contextlib.contextmanager
def replaced(source, copy, ids, with_ids=None):
    ids = source._validate_ids(ids).tolist()
    if with_ids is not None:
        with_ids = source._validate_ids(with_ids).tolist()
        if len(with_ids) != len(ids):
            raise AblateError("with_ids must have the same length as ids")
    targets = {}
    for i, row in enumerate(ids):
        targets.setdefault(row, None if with_ids is None else with_ids[i])
    unique = list(targets)
    swaps = None if with_ids is None else [targets[r] for r in unique]
    with _locked(copy):
        _recover_locked(source, copy)
        _, t = _check_copy(source, copy)
        with _replaced(source, copy, t, unique, swaps):
            yield


class Runner:
    def __init__(self, server: str, model: str, copy: str, extra_args=()):
        self.server, self.model, self.copy = server, model, copy
        self.extra_args = list(extra_args)
        self._proc = self._log = self._log_path = None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def __enter__(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        fd, self._log_path = tempfile.mkstemp(prefix="misterx-llama-", suffix=".log")
        os.close(fd)
        self._log = open(self._log_path, "wb")
        cmd = [self.server, "-m", self.model, "--ple", self.copy, "--host", "127.0.0.1", "--port", str(self.port), "-c", "4096", "-np", "1", *self.extra_args]
        try:
            self._proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        except OSError as exc:
            self.stop()
            raise AblateError(f"cannot start llama-server {self.server}: {exc.strerror or exc}") from None
        try:
            self._wait_ready()
        except BaseException:
            self.stop()
            raise
        return self

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def __exit__(self, *exc):
        self.stop()

    def stop(self):
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=10)
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if self._log is not None:
            self._log.close()
            self._log = None
        if self._log_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(self._log_path)
            self._log_path = None

    def _wait_ready(self):
        proc, log_path = self._proc, self._log_path  # `stop` may run in another thread
        start, last = time.monotonic(), 0.0
        url = f"http://127.0.0.1:{self.port}/health"
        print(f"misterx: waiting for llama-server on 127.0.0.1:{self.port}...", file=sys.stderr, flush=True)
        while True:
            code = proc.poll()
            if code is not None:
                try:
                    with open(log_path, "rb") as f:
                        text = f.read().decode("utf-8", "replace")
                except OSError:
                    text = ""
                tail = "\n".join(text.strip().splitlines()[-20:])
                msg = f"llama-server stopped before it was ready (exit code {code})" + (f":\n{tail}" if tail else "")
                if "--ple" in text and any(w in text.lower() for w in ("unknown", "invalid", "unrecognized", "unrecognised")):
                    msg += "\nllama.cpp b12233 or newer is needed for --ple"
                raise AblateError(msg)
            try:
                with self._opener.open(url, timeout=5) as r:
                    if r.status == 200:
                        return
            except (OSError, HTTPException):
                pass
            elapsed = time.monotonic() - start
            if elapsed - last >= 10:
                last = elapsed
                print(f"misterx: still waiting for llama-server ({int(elapsed)} s)", file=sys.stderr, flush=True)
            time.sleep(0.1)

    def next_token(self, tokens):
        body = json.dumps({"prompt": [int(t) for t in tokens], "n_predict": 1, "n_probs": 100, "cache_prompt": False, "temperature": 0}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/completion", data=body, headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(req, timeout=300) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            try:
                err = json.loads(raw).get("error", raw)
                msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            except (ValueError, AttributeError):
                msg = raw.strip()
            raise AblateError(f"llama-server answered HTTP {exc.code}: {msg}") from None
        except (OSError, HTTPException, ValueError) as exc:
            raise AblateError(f"cannot get an answer from llama-server: {exc}") from None
        try:
            probs = data["completion_probabilities"][0]["top_logprobs"]
            out = [(int(x["id"]), x["token"], math.exp(float(x["logprob"]))) for x in probs]
        except (KeyError, IndexError, TypeError, ValueError):
            raise AblateError("unexpected answer from llama-server: no completion_probabilities") from None
        return sorted(out, key=lambda x: -x[2])


def _top(raw):
    return [[token, round(p, 5)] for _, token, p in raw[:TOP]]


def _sentence(tok, text) -> list[int]:
    ids = encode(tok, text)
    if len(ids) > MAX_TOKENS:
        raise AblateError(f"the sentence has {len(ids)} tokens: at most {MAX_TOKENS} are allowed")
    return ids


def turn_off(source, tok, runner, text) -> dict:
    ids = _sentence(tok, text)
    rows = source.rows(ids)
    swap_ids = encode(tok, SWAP_TEXT)
    swap_rows = source.rows(swap_ids)
    swap_map = {}
    for i in range(len(ids)):
        for k in range(rows.shape[1]):
            swap_map.setdefault(int(rows[i, k]), int(swap_rows[i % len(swap_ids), k]))
    all_ids = list(swap_map)
    copy = runner.copy
    with _locked(copy):
        _recover_locked(source, copy)
        _, t = _check_copy(source, copy)
        raw_before = runner.next_token(ids)
        with _replaced(source, copy, t, all_ids, None):
            raw_after = runner.next_token(ids)
        if raw_before == raw_after:
            raise AblateError(
                "the answer is exactly the same with the rows off: llama-server does not see the changes to the copy, "
                "probably because it loaded the table into memory; try again with `-- --lazy-mode on` at the end"
            )
        with _replaced(source, copy, t, all_ids, [swap_map[r] for r in all_ids]):
            swapped = _top(runner.next_token(ids))
        top_id = raw_before[0][0]
        per_token = []
        for i in range(len(ids)):
            token_rows = list(dict.fromkeys(int(r) for r in rows[i]))
            with _replaced(source, copy, t, token_rows, None):
                raw = runner.next_token(ids)
            p = next((p for j, _, p in raw if j == top_id), None)
            per_token.append({"p": round(raw[-1][2] if p is None else p, 5), "is_upper_bound": p is None})
    return {
        "before": _top(raw_before),
        "after": _top(raw_after),
        "swapped": swapped,
        "per_token": per_token,
        "swap_text": SWAP_TEXT,
    }


class TurnOff:
    """`turn_off` with a server that starts at the first use and stays on until `close`."""

    def __init__(self, source, tok, runner: Runner):
        self.source, self.tok, self.runner = source, tok, runner
        self._lock = threading.Lock()
        self._closed = False

    def __call__(self, text) -> dict:
        _sentence(self.tok, text)  # before the model loads, which can take minutes
        with self._lock:
            if self._closed:
                raise AblateError("Mister-X is closing")
            if not self.runner.running:
                self.runner.stop()
                self.runner.__enter__()
            return turn_off(self.source, self.tok, self.runner, text)

    def close(self) -> None:
        self._closed = True
        self.runner.stop()  # makes a run in progress fail, so that it puts its rows back
        with self._lock:
            self.runner.stop()

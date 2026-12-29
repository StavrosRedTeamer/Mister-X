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
from .table import TABLE_TENSOR, TURN_OFF_TYPES, _parse_header, _read_header

SWAP_TEXT = "Once upon a time there was a small village near the sea."
MAX_TOKENS = 32
TOP = 10
BLOCK = 16 * 1024 * 1024
MARGIN = 1 << 30  # disk space to leave free
_SAMPLE = 1000  # rows compared with the model before each use


class AblateError(ValueError):
    pass


def _source_file(source) -> tuple[str, int]:
    if source._memmap is None:
        raise AblateError("turning the memory off needs the whole model on this computer")
    if not source.can_turn_off:
        raise AblateError(f"the table type {source.qtype} cannot be turned off: use {', '.join(TURN_OFF_TYPES)}")
    return source._memmap.filename, int(source._memmap.offset)


def _fsync_dir(path):
    with contextlib.suppress(OSError):
        fd = os.open(os.path.dirname(os.path.abspath(path)), os.O_RDONLY)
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


def _fcntl():
    try:
        import fcntl
    except ImportError:
        raise AblateError("turning the memory off is not supported on Windows: use Linux or macOS") from None
    return fcntl


def make_copy(source, out) -> None:
    src, src_off = _source_file(source)
    _fcntl()  # a copy that cannot be locked would be useless
    if os.path.lexists(out):
        raise AblateError(f"the working copy {out} already exists: choose a new path or remove it")
    folder = os.path.dirname(os.path.abspath(out))
    if not os.path.isdir(folder):
        raise AblateError(f"the folder for the working copy does not exist: {folder}")
    free, need = shutil.disk_usage(folder).free, source.size_bytes + MARGIN
    if free < need:
        raise AblateError(f"not enough free space in {folder}: need {need / 1e9:.2f} GB, {free / 1e9:.2f} GB free")
    part = out + ".part"
    try:
        open(part, "xb").close()  # "x": whatever already has this name, even a link to the model, is never touched
    except FileExistsError:
        raise AblateError(
            f"{part} already exists: another misterx is creating this copy, or an earlier one was interrupted. "
            "If it is not one of your files and no misterx is running, remove it and try again"
        ) from None
    try:
        with contextlib.closing(gguf.GGUFWriter(part, source.family)) as w:
            shape = (source.n_rows, source._bytes_per_row)
            w.add_tensor_info(TABLE_TENSOR, shape, np.dtype("uint8"), source.size_bytes, raw_dtype=source._qtype_enum)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_ti_data_to_file()
            f = w.fout[0]
            w.write_padding(f, f.tell())
            f.flush()
            _stream_copy(src, src_off, f, source.size_bytes)
            f.flush()
            os.fsync(f.fileno())
        with contextlib.suppress(FileNotFoundError):
            os.unlink(_edits_path(out))  # left by a removed copy: the new one has no edits on
        os.replace(part, out)
        _fsync_dir(out)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(part)
        raise


def _edits_path(copy) -> str:
    return os.path.realpath(copy) + ".edits.json"


def read_edits(copy) -> list[dict]:
    """The edits switched on in this copy, as `misterx edit` recorded them."""
    path = _edits_path(copy)
    try:
        with open(path, "rb") as f:
            records = json.loads(f.read())
        if type(records) is not list:
            raise ValueError
        for r in records:
            if type(r["name"]) is not str or not r["name"].isprintable() or type(r["key"]) is not str:
                raise ValueError
            if type(r["ids"]) is not list or any(type(i) is not int or i < 0 for i in r["ids"]):
                raise ValueError
    except FileNotFoundError:
        return []
    except (ValueError, TypeError, KeyError, RecursionError):
        raise AblateError(f"the list of edits {path} is damaged: remove it and the working copy, then switch the edits on again") from None
    return records


def _edit_rows(records) -> list[int]:
    return [i for r in records for i in r["ids"]]


def read_copy(copy) -> np.ndarray:
    t = _read_header(copy).tensors[0]
    row_dim, n_rows = t.shape
    qtype = GGMLQuantizationType(t.qtype)
    block, size = GGML_QUANT_SIZES[qtype]
    mm = np.memmap(copy, dtype=np.uint8, mode="r", offset=t.abs_offset, shape=(n_rows, size * (row_dim // block)))
    return np.asarray(dequantize(np.array(mm), qtype))


class _Copy:
    """A working copy, open and locked. One descriptor does it all: a path that changes meanwhile cannot mislead it."""

    def __init__(self, source, path, f):
        self.source, self.path, self.fd = source, path, f.fileno()
        self.journal = os.path.realpath(path) + ".off.json"  # the same whatever name the copy is opened with
        self.size = source._bytes_per_row
        self.allow_edits = False  # only `misterx edit` works on a copy with edits on
        with open(os.dup(self.fd), "rb") as g:
            header = _parse_header(g)
        if [t.name for t in header.tensors] != [TABLE_TENSOR]:
            raise AblateError(f"{path} is not a table-only working copy: it must hold only {TABLE_TENSOR}")
        t = header.tensors[0]
        self.offset = t.abs_offset
        same = t.qtype == int(source._qtype_enum) and t.shape == (source.row_dim, source.n_rows)
        if not same or t.abs_offset + source.size_bytes != header.size:
            raise AblateError(f"{path} does not match the model table (same type, shape and size are required)")

    def _differ(self, ids, want=None) -> int:
        """How many of these rows differ from `want`, by default the model."""
        want = self.source.raw(ids) if want is None else want
        return sum(os.pread(self.fd, self.size, self.offset + int(i) * self.size) != w.tobytes() for i, w in zip(ids, want))

    def check(self, ids, skip=()) -> None:
        """Refuse a copy of another table, or one that still has some of these rows off."""
        sample = np.setdiff1d(_sample(self.source), [*skip, *_edit_rows(self.edits())])
        if self._differ(np.union1d(sample, np.asarray(ids, dtype=np.int64))):
            raise AblateError(f"{self.path} does not match the original table: remove it and let misterx create it again")

    def write(self, ids, data) -> None:
        for i, row in zip(ids, data):
            os.pwrite(self.fd, row.tobytes(), self.offset + int(i) * self.size)
        os.fsync(self.fd)

    def edits(self) -> list[dict]:
        records = read_edits(self.path)
        if any(i >= self.source.n_rows for i in _edit_rows(records)):
            raise AblateError(f"the list of edits {_edits_path(self.path)} is for another table: use the model they were made for")
        return records

    def set_edits(self, records: list[dict]) -> None:
        path = _edits_path(self.path)
        if records:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path + ".tmp")
            with open(path + ".tmp", "xb") as f:
                f.write(json.dumps(records).encode())
                f.flush()
                os.fsync(f.fileno())
            os.replace(path + ".tmp", path)
        else:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)
        _fsync_dir(path)

    def write_journal(self, ids) -> None:
        """Say which rows are about to change: after an interruption, `recover` puts the model's rows back."""
        with open(self.journal, "wb", buffering=0) as f:
            f.write(json.dumps([int(i) for i in ids]).encode())
            os.fsync(f.fileno())
        _fsync_dir(self.journal)

    @contextlib.contextmanager
    def replaced(self, ids: list[int], with_ids: list[int] | None = None, new: np.ndarray | None = None):
        if new is None:
            new = np.zeros((len(ids), self.size), np.uint8) if with_ids is None else self.source.raw(with_ids)
        self.write_journal(ids)
        try:
            self.write(ids, new)
            yield
        finally:
            self.write(ids, self.source.raw(ids))
            self._drop_journal()

    def _drop_journal(self) -> None:
        os.remove(self.journal)
        _fsync_dir(self.journal)

    def recover(self) -> int:
        """Put back the rows an interrupted run left off. An edit among those rows ends up off."""
        restored = self._recover()
        if not self.allow_edits and self.edits():
            names = ", ".join(repr(r["name"]) for r in self.edits())
            raise AblateError(f"{self.path} has edits on ({names}): switch them off with `misterx edit undo`, or use another copy")
        return restored

    def _recover(self) -> int:
        try:
            with open(self.journal, "rb") as f:
                ids = json.loads(f.read())
            if type(ids) is not list or any(type(i) is not int or not 0 <= i < self.source.n_rows for i in ids):
                raise ValueError
        except FileNotFoundError:
            return 0
        except ValueError:
            ids = None
        records = self.edits()
        sample = np.setdiff1d(_sample(self.source), (ids or []) + _edit_rows(records))
        # without a readable journal some sampled rows may be off, but most must still match
        if self._differ(sample) > (len(sample) // 2 if ids is None else 0):
            raise AblateError(
                f"{self.path} was left with rows off by a run with another model: open it once with that model, or remove "
                f"both {self.path} and {self.journal}"
            )
        if ids is None:
            print(f"misterx: {self.journal} is damaged: restoring the whole copy", file=sys.stderr, flush=True)
            # the journal is complete before any row changes, so the edits on are whole: keep them
            restored = self._restore_all(_edit_rows(records))
        else:
            self.write(ids, self.source.raw(ids))
            restored = len(ids)
            hit = [r for r in records if set(r["ids"]) & set(ids)]
            if hit:
                self.set_edits([r for r in records if r not in hit])
                for r in hit:
                    print(f"misterx: the edit {r['name']!r} was interrupted: it is off now", file=sys.stderr, flush=True)
        self._drop_journal()
        return restored

    def _restore_all(self, keep=()) -> int:
        restored = 0
        step = max(1, BLOCK // self.size)
        for start in range(0, self.source.n_rows, step):
            ids = np.arange(start, min(start + step, self.source.n_rows))
            want = self.source.raw(ids)
            have = os.pread(self.fd, want.nbytes, self.offset + start * self.size)
            off = (want != np.frombuffer(have, np.uint8).reshape(want.shape)).any(axis=1) & ~np.isin(ids, keep)
            if off.any():
                self.write(ids[off], want[off])
                restored += int(off.sum())
        return restored


def _sample(source) -> np.ndarray:
    return np.random.default_rng(0).choice(source.n_rows, size=min(_SAMPLE, source.n_rows), replace=False)


@contextlib.contextmanager
def _open_copy(source, path):
    fcntl = _fcntl()
    model, _ = _source_file(source)
    try:
        f = open(path, "r+b", buffering=0)
    except OSError as e:
        raise AblateError(f"cannot open the working copy {path}: {e.strerror}") from None
    with f:
        if os.path.samestat(os.fstat(f.fileno()), os.stat(model)):
            raise AblateError("the working copy is the original model file: Mister-X never writes to the model")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise AblateError(f"the working copy {path} is already in use by another misterx") from None
        yield _Copy(source, path, f)


def recover(source, copy) -> int:
    with _open_copy(source, copy) as c:
        return c.recover()


@contextlib.contextmanager
def replaced(source, copy, ids, with_ids=None):
    ids = source._validate_ids(ids).tolist()
    if with_ids is not None and len(with_ids) != len(ids):
        raise AblateError("with_ids must have the same length as ids")
    new = {}  # for a repeated row the first replacement wins
    for i, w in zip(ids, ids if with_ids is None else source._validate_ids(with_ids).tolist()):
        new.setdefault(i, w)
    with _open_copy(source, copy) as c:
        c.recover()
        c.check(list(new))
        with c.replaced(list(new), None if with_ids is None else list(new.values())):
            yield


class Runner:
    def __init__(self, server: str, model: str, copy: str, extra_args=()):
        if "," in copy:
            raise AblateError("llama-server cannot open a working copy with a comma in its path: choose another path")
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
        cmd = [self.server, "-m", self.model, "--ple", self.copy, "--host", "127.0.0.1", "--port", str(self.port)]
        cmd += ["-c", "4096", "-np", "1", *self.extra_args]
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


def check_sentence(tok, text) -> list[int]:
    ids = encode(tok, text)
    if len(ids) > MAX_TOKENS:
        raise AblateError(f"the sentence has {len(ids)} tokens: at most {MAX_TOKENS} are allowed")
    return ids


def turn_off(source, tok, runner, text) -> dict:
    ids = check_sentence(tok, text)
    rows = source.rows(ids)
    swap_ids = encode(tok, SWAP_TEXT)
    swap_rows = source.rows(swap_ids)
    swap_map = {}
    for i in range(len(ids)):
        for k in range(rows.shape[1]):
            swap_map.setdefault(int(rows[i, k]), int(swap_rows[i % len(swap_ids), k]))
    all_ids = list(swap_map)
    with _open_copy(source, runner.copy) as copy:
        copy.recover()
        copy.check(all_ids)
        raw_before = runner.next_token(ids)
        with copy.replaced(all_ids):
            raw_after = runner.next_token(ids)
        if raw_before == raw_after:
            raise AblateError(
                "the answer is exactly the same with the rows off: llama-server does not see the changes to the copy, "
                "probably because it loaded the table into memory; try again with `-- --lazy-mode on` at the end"
            )
        with copy.replaced(all_ids, list(swap_map.values())):
            swapped = _top(runner.next_token(ids))
        top_id = raw_before[0][0]
        per_token = []
        for row in rows:
            with copy.replaced(np.unique(row).tolist()):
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
        check_sentence(self.tok, text)  # before the model loads, which can take minutes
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

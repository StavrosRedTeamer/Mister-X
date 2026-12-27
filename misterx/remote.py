"""Read single table rows from Hugging Face, without downloading the model."""
from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from http.client import HTTPException
from urllib.parse import quote

import numpy as np
from tokenizers import Tokenizer

from .addressing import XorLayout, compressed_map, deepseek_layouts, longcat_rows, xor_rows
from .table import Slot, Source

BASE_URL = "https://huggingface.co"
TIMEOUT = 30
MAX_CONCURRENT = 8
MERGE_GAP = 64 * 1024  # closer ranges of one file are read in one request
HEADER_GUESS = 16 * 1024  # most headers fit, which saves a second request
MAX_JSON = 100 * 1024 * 1024

ITEM_BYTES = {"BF16": 2, "I64": 8, "F8_E4M3": 1, "F8_E8M0": 1}


class RemoteError(ValueError):
    pass


def _http_message(e: urllib.error.HTTPError, url: str) -> str:
    if e.code in (401, 403):
        return f"HTTP {e.code}: this repository is gated or private: {url}"
    if e.code == 404:
        return f"not found: {url}; check the repository name and revision"
    if e.code == 429:
        wait = e.headers.get("Retry-After")
        return "HTTP 429: too many requests; try again " + (f"in {wait} seconds" if wait else "later")
    return f"HTTP {e.code} from {url}"


def _get(url: str, span: tuple[int, int] | None = None, via: str | None = None) -> tuple[bytes, int, str]:
    """Return (body, size of the whole file, final address). `span` = first and last byte.

    The body stops early only where the file itself ends. `via` is a direct address to use instead of `url`.
    """
    request = urllib.request.Request(via or url, headers={"User-Agent": "misterx"})
    if span:
        request.add_header("Range", f"bytes={span[0]}-{span[1]}")
    for last_try in (False, True):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as r:
                if not span:
                    body = r.read(MAX_JSON + 1)
                    if len(body) > MAX_JSON:
                        raise RemoteError(f"unexpectedly large file: {url}")
                    if len(body) < int(r.headers.get("Content-Length") or 0):
                        raise RemoteError(f"the answer is shorter than announced: {url}; try again")
                    return body, len(body), r.url
                if r.status != 206:  # do not read it: it may be the whole 100 GB file
                    raise RemoteError(f"the server answered {r.status} instead of 206: it cannot send parts of {url}")
                m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                first, last, size = map(int, m.groups()) if m else (-1, -1, 0)
                if first != span[0] or last != min(span[1], size - 1):
                    raise RemoteError(f"wrong Content-Range {r.headers.get('Content-Range')!r} from {url}")
                body = r.read(last - first + 1)
                if len(body) != last - first + 1:
                    raise RemoteError(f"the answer is shorter than announced: {url}; try again")
                return body, size, r.url
        except urllib.error.HTTPError as e:
            e.close()
            if e.code < 500 or last_try:
                raise RemoteError(_http_message(e, url)) from None
        except (OSError, HTTPException) as e:
            reason = getattr(e, "reason", e)
            if last_try or not isinstance(reason, (ConnectionError, HTTPException)):
                raise RemoteError(f"cannot read {url}: {reason}; check your network connection") from None
    raise AssertionError("unreachable")


def _json(body: bytes, what: str) -> dict:
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        value = None
    if not isinstance(value, dict):
        raise RemoteError(f"invalid JSON in {what}")
    return value


def _file_url(repo: str, sha: str, file: str) -> str:
    if ".." in file.split("/"):
        raise RemoteError(f"invalid file name in the repository: {file!r}")
    return f"{BASE_URL}/{repo}/resolve/{sha}/{quote(file)}"


@lru_cache(maxsize=8)
def _pinned_json(url: str) -> dict:  # safe to keep: the address names a commit
    return _json(_get(url)[0], url)


def _check_name(value: str, pattern: str, what: str) -> None:
    if not re.fullmatch(pattern, value) or ".." in value or any(p in ("", ".") for p in value.split("/")):
        raise RemoteError(f"invalid {what} {value!r}")


def _pin(repo: str, revision: str | None) -> str:
    _check_name(repo, r"[\w.-]+/[\w.-]+", "repository name (expected owner/name)")
    url = f"{BASE_URL}/api/models/{repo}"
    if revision is not None:
        _check_name(revision, r"[\w.-]+", "revision")
        url += f"/revision/{revision}"
    sha = _json(_get(url)[0], url).get("sha")
    if not isinstance(sha, str) or not re.fullmatch(r"\w+", sha):
        raise RemoteError(f"no commit id in the answer of {url}")
    return sha


class _Files:
    """The safetensors files of one pinned repository: headers read once, rows read in parallel."""

    def __init__(self, repo: str, sha: str):
        self.repo, self.sha = repo, sha
        index = _pinned_json(_file_url(repo, sha, "model.safetensors.index.json"))
        self.file_of = index.get("weight_map")
        if not isinstance(self.file_of, dict):
            raise RemoteError("model.safetensors.index.json has no weight_map")
        self.headers: dict[str, tuple[dict, int, int]] = {}  # file -> (header, start of the data, file size)
        self.direct: dict[str, str] = {}  # file -> address after the redirect, which saves half of the round trips

    def _read(self, file: str, first: int, last: int) -> tuple[bytes, int]:
        url = _file_url(self.repo, self.sha, file)
        if file in self.direct:
            try:
                return _get(url, (first, last), via=self.direct[file])[:2]
            except RemoteError:
                self.direct.pop(file, None)  # direct addresses expire: ask again through the front door
        body, size, self.direct[file] = _get(url, (first, last))
        return body, size

    def _load_header(self, file: str) -> None:
        body, size = self._read(file, 0, HEADER_GUESS - 1)
        n = int.from_bytes(body[:8], "little")
        if not 0 < n <= min(MAX_JSON, size - 8):
            raise RemoteError(f"{file} is not a valid safetensors file")
        if len(body) < 8 + n:
            body += self._read(file, len(body), 7 + n)[0]
        self.headers[file] = _json(body[8 : 8 + n], f"the header of {file}"), 8 + n, size

    def _parallel(self, fn, items: list) -> list:
        with ThreadPoolExecutor(MAX_CONCURRENT) as pool:
            try:
                return list(pool.map(fn, items))
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise

    def locate(self, names: list[str]) -> dict[str, tuple[str, int, str, list[int]]]:
        """name -> (file, position of its first byte, dtype, shape)"""
        missing = [n for n in names if not isinstance(self.file_of.get(n), str)]
        if missing:
            raise RemoteError(f"tensor {missing[0]} is not in this repository; this model is not supported")
        self._parallel(self._load_header, sorted({self.file_of[n] for n in names} - self.headers.keys()))
        out = {}
        for name in names:
            file = self.file_of[name]
            header, data, size = self.headers[file]
            try:
                dtype, shape, (first, end) = (header[name][k] for k in ("dtype", "shape", "data_offsets"))
                ok = all(type(n) is int and n >= 0 for n in (*shape, first, end))
                ok = ok and data + end <= size and end - first == math.prod(shape) * ITEM_BYTES[dtype]
            except (KeyError, TypeError, ValueError):
                ok = False
            if not ok:
                raise RemoteError(f"unexpected description of tensor {name} in {file}")
            out[name] = file, data + first, dtype, shape
        return out

    def read(self, spans: list[tuple[str, int, int]]) -> list[bytes]:
        """Read (file, first byte, length) pieces, in the order asked."""
        jobs: list[list] = []  # [file, first byte, end]
        for file, first, n in sorted(set(spans)):
            if jobs and jobs[-1][0] == file and first - jobs[-1][2] < MERGE_GAP:
                jobs[-1][2] = max(jobs[-1][2], first + n)
            else:
                jobs.append([file, first, first + n])

        def run(job):
            body = self._read(job[0], job[1], job[2] - 1)[0]
            if len(body) != job[2] - job[1]:
                raise RemoteError(f"{job[0]} is shorter than its header says")
            return body

        bodies = self._parallel(run, jobs)
        starts = [(job[0], job[1]) for job in jobs]
        out = []
        for file, first, n in spans:
            i = bisect_right(starts, (file, first)) - 1
            at = first - jobs[i][1]
            out.append(bodies[i][at : at + n])
        return out



def _e4m3_values() -> np.ndarray:
    b = np.arange(256)
    exp, frac = b >> 3 & 15, (b & 7) / 8
    v = np.where(exp == 0, frac * 2.0**-6, (1 + frac) * 2.0 ** (exp - 7.0))
    v[(b & 127) == 127] = np.nan
    return np.where(b > 127, -v, v).astype(np.float32)


_E4M3 = _e4m3_values()


def _decode_e4m3(data: np.ndarray) -> np.ndarray:
    return _E4M3[data]


def _decode_e8m0(data: np.ndarray) -> np.ndarray:
    return np.where(data == 255, np.nan, 2.0 ** (data.astype(np.float64) - 127)).astype(np.float32)


@dataclass(frozen=True)
class _Part:
    """A tensor holding `rows` consecutive rows of the table."""

    tensor: str
    rows: int
    scale: str | None = None  # DeepSeek: one scale for each group of 32 values


class RemoteSource(Source):
    def __init__(self, files: _Files, parts: list[_Part], rows_fn, **about):
        n_rows = sum(p.rows for p in parts)
        item = ITEM_BYTES[about["qtype"]] + (1 / 32 if parts[0].scale else 0)
        super().__init__(
            name=files.repo, revision=files.sha, remote=True, vocab=None, can_turn_off=False,
            n_rows=n_rows, size_bytes=int(n_rows * about["row_dim"] * item), **about,
        )  # fmt: skip
        self._files, self._parts, self._rows_fn = files, parts, rows_fn
        self._ends = np.cumsum([p.rows for p in parts])

    def rows(self, tokens: list[int]) -> np.ndarray:
        return self._rows_fn(tokens)

    def _spans(self, wanted: list[tuple[str, int, int]], dtype: str, width: int) -> list[tuple[str, int, int]]:
        """(tensor, its rows, row) -> where that row is, after checking the tensor is what we expect."""
        places = self._files.locate(sorted({w[0] for w in wanted}))
        n = width * ITEM_BYTES[dtype]
        out = []
        for tensor, rows, row in wanted:
            file, first, got, shape = places[tensor]
            if got != dtype or shape != [rows, width]:
                raise RemoteError(f"{tensor} is {got} {shape}, expected {dtype} {[rows, width]}: not supported")
            out.append((file, first + row * n, n))
        return out

    def values(self, ids) -> np.ndarray:
        ids = self._validate_ids(ids)
        if not ids.size:
            return np.empty((0, self.row_dim), dtype=np.float32)
        which = np.searchsorted(self._ends, ids, side="right")
        found = [(self._parts[k], int(i - self._ends[k] + self._parts[k].rows)) for k, i in zip(which, ids)]
        spans = self._spans([(p.tensor, p.rows, i) for p, i in found], self.qtype, self.row_dim)
        if self.qtype == "BF16":
            raw = np.frombuffer(b"".join(self._files.read(spans)), dtype="<u2")
            return (raw.astype(np.uint32) << 16).view(np.float32).reshape(len(ids), -1)
        spans += self._spans([(p.scale, p.rows, i) for p, i in found], "F8_E8M0", self.row_dim // 32)
        bodies = self._files.read(spans)
        data, scale = (np.frombuffer(b"".join(b), dtype=np.uint8) for b in (bodies[: len(ids)], bodies[len(ids) :]))
        values = _decode_e4m3(data).reshape(-1, 32) * _decode_e8m0(scale)[:, None]
        return values.reshape(len(ids), -1)


def _check_numbers(c: dict, **limits: int) -> None:
    for key, limit in limits.items():
        if type(c[key]) is not int or not 0 <= c[key] <= limit:
            raise RemoteError(f"unexpected {key} in the configuration: {str(c[key])[:40]}; this model is not supported")


def _open_qwen(files: _Files, c: dict) -> RemoteSource:
    _check_numbers(c, ngram_size=8, heads_per_ngram=64, split_ngram_parts=4096, eos_token_id=2**31, vocab_size=2**31)
    layer = c["ple_layer_ids"][0] - 1  # the configuration counts layers from 1
    prefix = f"model.language_model.layers.{layer}.ple.ple_embedding."
    heads, eos = c["heads_per_ngram"], c["eos_token_id"]
    names = [prefix + n for n in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")]
    shards = [f"{prefix}ngram_embedding.shard_{i}.weight" for i in range(c["split_ngram_parts"])]
    places = files.locate([*names, shards[0]])
    if any(places[n][2] != "I64" for n in names) or len(places[shards[0]][3]) != 2:
        raise RemoteError("unexpected n-gram tensors: this model is not supported")
    raw = files.read([(places[n][0], places[n][1], math.prod(places[n][3]) * 8) for n in names])
    multipliers, offsets, sizes = (np.frombuffer(r, dtype="<i8").tolist() for r in raw)
    rows, row_dim = places[shards[0]][3]
    if (
        len(c["ple_layer_ids"]) != 1
        or len(multipliers) != c["ngram_size"]
        or len(sizes) != (c["ngram_size"] - 1) * heads
        or min(multipliers) < 0
        or min(sizes) <= 0
        or row_dim <= 0
        or offsets != np.cumsum([0, *sizes[:-1]]).tolist()
        or sum(sizes) > rows * len(shards)
        or any(s not in files.file_of for s in shards)
    ):
        raise RemoteError("unexpected n-gram layout: this model is not supported")
    layout = XorLayout(multipliers, sizes, heads, eos, eos)
    return RemoteSource(
        files, [_Part(s, rows) for s in shards], lambda tokens: xor_rows(tokens, layout),
        family="qwen4exp", qtype="BF16", row_dim=row_dim, eos=eos, vocab_size=c["vocab_size"],
        slots=[Slot(layer, 2 + i // heads, i % heads) for i in range(len(sizes))],
    )  # fmt: skip


def _open_deepseek(files: _Files, c: dict) -> RemoteSource:
    _check_numbers(
        c, engram_max_ngram_size=8, engram_n_heads=64, engram_vocab_size=2**31, engram_compressed_vocab_size=2**31,
        engram_pad_token_id=2**31, engram_head_dim=2**16, vocab_size=2**31,
    )  # fmt: skip
    layers, counts = c["engram_layer_ids"], c["engram_num_embeddings"]
    if not 0 < len(layers) <= 16:
        raise RemoteError("unexpected engram_layer_ids: this model is not supported")
    small = compressed_map(Tokenizer.from_file(remote_tokenizer(files.repo, files.sha)))
    # the vocabulary size sets every multiplier: a mismatch would silently point to other rows
    if max(small) + 1 != c["engram_compressed_vocab_size"]:
        raise RemoteError("the reduced vocabulary differs from the configuration: this model is not supported")
    layouts = deepseek_layouts(c, pad=small[c["engram_pad_token_id"]])
    if [sum(layouts[i].head_sizes) for i in layers] != counts:
        raise RemoteError("the table size differs from the configuration: this model is not supported")
    starts = np.cumsum([0, *counts[:-1]])

    def rows(tokens):
        ids = [small[t] for t in tokens]
        return np.concatenate([xor_rows(ids, layouts[i]) + s for i, s in zip(layers, starts)], axis=1)

    names = [f"layers.{i}.engram.embed." for i in layers]
    return RemoteSource(
        files, [_Part(n + "weight", r, n + "scale") for n, r in zip(names, counts)], rows,
        family="deepseek_v41", qtype="F8_E4M3", row_dim=c["engram_head_dim"], eos=None, vocab_size=c["vocab_size"],
        slots=[
            Slot(i, n, h)
            for i in layers
            for n in range(2, c["engram_max_ngram_size"] + 1)
            for h in range(c["engram_n_heads"])
        ],
    )  # fmt: skip


def _open_longcat(files: _Files, c: dict) -> RemoteSource:
    _check_numbers(c, vocab_size=2**24, ngram_vocab_size_ratio=2**16, eos_token_id=2**31)
    vocab, ratio, eos = c["vocab_size"], c["ngram_vocab_size_ratio"], c["eos_token_id"]
    if (c["emb_neighbor_num"], c["emb_split_num"]) != (4, 4):
        raise RemoteError("unexpected n-gram layout: this model is not supported")
    names = [f"model.ngram_embeddings.embedders.{i}.weight" for i in range(12)]
    sizes = [ratio * vocab + 2 * i + 1 for i in range(12)]
    starts = np.cumsum([0, *sizes[:-1]])
    return RemoteSource(
        files, [_Part(n, s) for n, s in zip(names, sizes)],
        lambda tokens: longcat_rows(tokens, vocab, ratio, eos) + starts,
        family="longcat_ngram", qtype="BF16", row_dim=files.locate(names[:1])[names[0]][3][-1], eos=eos,
        vocab_size=vocab, slots=[Slot(None, 2 + i // 4, i % 4) for i in range(12)],
    )  # fmt: skip


def _config(repo: str, sha: str) -> tuple[dict, dict]:
    config = _pinned_json(_file_url(repo, sha, "config.json"))
    text = config.get("text_config")
    return config, text if isinstance(text, dict) else config


def open_remote(repo: str, revision: str | None = None) -> Source:
    sha = _pin(repo, revision)
    config, text = _config(repo, sha)
    if text.get("model_type") in ("qwen4_moe_text", "qwen4_exp_text"):
        opener = _open_qwen
    elif config.get("model_type") == "deepseek_v41":
        opener = _open_deepseek
    elif config.get("architectures") == ["LongcatFlashNgramForCausalLM"]:
        opener = _open_longcat
    else:
        found = config.get("model_type") or config.get("architectures") or "unknown"
        raise RemoteError(f"{repo}: model type {found} is not supported (Qwen 4, DeepSeek V4.1 and LongCat are)")
    try:
        return opener(_Files(repo, sha), text)
    except RemoteError:
        raise
    except (KeyError, TypeError, IndexError, ValueError, OverflowError, MemoryError) as e:
        raise RemoteError(f"{repo}: unexpected configuration ({e!r}); this model is not supported") from None


def remote_tokenizer(repo: str, revision: str) -> str:
    """Download tokenizer.json once and return its local path."""
    _check_name(repo, r"[\w.-]+/[\w.-]+", "repository name (expected owner/name)")
    _check_name(revision, r"[\w.-]+", "revision")
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    path = os.path.join(cache, "misterx", repo.replace("/", "--"), revision, "tokenizer.json")
    if not os.path.exists(path):
        qwen4 = _config(repo, revision)[1].get("model_type") == "qwen4_moe_text"
        body = _get(_file_url(repo, revision, "tokenizer-compat/tokenizer.json" if qwen4 else "tokenizer.json"))[0]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        part = f"{path}.{os.getpid()}"
        with open(part, "wb") as f:
            f.write(body)
        try:
            Tokenizer.from_file(part)  # a bad file must not stay in the cache
        except Exception as e:  # the library raises plain Exception
            os.remove(part)
            raise RemoteError(f"the tokenizer of {repo} cannot be read: {e}") from None
        os.replace(part, path)
    return path

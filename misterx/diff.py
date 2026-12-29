"""Compare a model with a modified one: which table rows changed, and which words read them."""
from __future__ import annotations

import contextlib
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType

from . import edit
from .addressing import XorLayout, xor_rows
from .table import TABLE_TENSOR, Header, Source, TableError, TensorInfo, _read_header, open_table

BLOCK = 16 * 1024 * 1024
CHUNK = 32768
THREADS = 4  # with 8 the search was slower: they wait for each other and for memory
# 61.7 billion pairs of tokens are tried: with 3% of the rows changed, 0.04 of them match by chance; with 10%, 600
MAX_SHARE = 0.03


class TooManyChanges(ValueError):
    pass


@dataclass(frozen=True)
class Diff:
    source: Source
    modified: str
    offset: int  # of the table in the modified file
    ids: np.ndarray
    compared: int
    changed: list[str]
    not_compared: list[str]

    def save(self, path) -> None:
        """Write the changed rows as `misterx edit save` reads them."""
        size = self.source._bytes_per_row
        if len(self.ids) * (8 + 2 * size) + 1024 > edit.MAX_BYTES:
            raise ValueError(f"too many changed rows to save: `misterx edit` reads at most {edit.MAX_BYTES} bytes")
        table = np.memmap(self.modified, np.uint8, "r", self.offset, (self.source.n_rows, size))
        with open(path, "xb") as f:  # "x": an existing file is never overwritten
            try:
                np.savez(f, ids=self.ids, data=np.array(table[self.ids]), original=self.source.raw(self.ids))
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(path)
                raise


def _nbytes(t: TensorInfo, header: Header) -> int:
    try:
        block, size = GGML_QUANT_SIZES[GGMLQuantizationType(t.qtype)]
    except (ValueError, KeyError):
        raise TableError(f"unsupported type {t.qtype} for the tensor {t.name!r}") from None
    count = 1
    for n in t.shape:
        count *= n
    if t.abs_offset + count // block * size > header.size:
        raise TableError(f"truncated GGUF file: it ends before the tensor {t.name!r} does")
    return count // block * size


def _whole(path) -> Header:
    header = _read_header(path)
    parts = header.metadata.get("split.count", 0)
    if not isinstance(parts, int):
        raise TableError(f"damaged GGUF header in {path}: split.count is not a number")
    if parts > 1:
        raise TableError(f"{path} is one part of a model: join the parts with `llama-gguf-split --merge first-file.gguf joined.gguf`")
    return header


def compare(original: str, modified: str) -> Diff:
    """Every tensor of the two files, byte by byte. The modified file may hold only the table."""
    ours, theirs = _whole(original), _whole(modified)
    source = open_table(original)
    a = {t.name: t for t in ours.tensors}
    b = {t.name: t for t in theirs.tensors}
    if TABLE_TENSOR not in b:
        raise TableError(f"no n-gram table in {modified}")
    if b[TABLE_TENSOR].shape != a[TABLE_TENSOR].shape:
        raise TableError("the two tables have a different size: they are not two versions of the same model")
    if b[TABLE_TENSOR].qtype != a[TABLE_TENSOR].qtype:
        raise TableError("the two tables have a different quantization, so every row differs: compare files with the same one")

    x, y = np.memmap(original, np.uint8, "r"), np.memmap(modified, np.uint8, "r")
    row = source._bytes_per_row
    rows = np.zeros(source.n_rows, bool)
    changed = {t.name for t in theirs.tensors if t.name not in a}
    jobs = []
    for name, t in a.items():
        size = _nbytes(t, ours)
        if name not in b:
            continue
        other = b[name]
        if (other.shape, other.qtype) != (t.shape, t.qtype):
            changed.add(name)
            continue
        _nbytes(other, theirs)
        step = BLOCK // row * row if name == TABLE_TENSOR else BLOCK
        jobs += [(name, t.abs_offset, other.abs_offset, i, min(step, size - i)) for i in range(0, size, step)]

    def job(args) -> None:
        name, start, other, i, n = args
        p, q = x[start + i : start + i + n], y[other + i : other + i + n]
        if np.array_equal(p, q):
            return
        if name == TABLE_TENSOR:
            rows[i // row : (i + n) // row] = (p != q).reshape(-1, row).any(axis=1)
        else:
            changed.add(name)

    with ThreadPoolExecutor(THREADS) as pool:
        for _ in pool.map(job, jobs):
            pass
    both = [n for n in a if n in b]
    missing = [n for n in a if n not in b]
    return Diff(source, modified, b[TABLE_TENSOR].abs_offset, np.flatnonzero(rows), len(both), sorted(changed), missing)


def find_words(ids: np.ndarray, layout: XorLayout, vocab_size: int) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """The pairs and triples of tokens, oldest first, whose rows all changed; and the rows they explain.

    An address does not lead back to its tokens, so every pair is tried. Triples are looked for only before and after
    the pairs found: trying all of them would take years. An edit that leaves one row of each pair alone is therefore not found.
    """
    ids = np.asarray(ids, dtype=np.int64)
    width, sizes = layout.heads_per_ngram, layout.head_sizes
    start = np.concatenate([[0], np.cumsum(sizes)])
    maps = []
    for h, size in enumerate(sizes):
        m = np.zeros(size, bool)
        m[ids[(ids >= start[h]) & (ids < start[h + 1])] - start[h]] = True
        if m.mean() > MAX_SHARE:
            raise TooManyChanges(f"more than {MAX_SHARE:.0%} of the rows changed")
        maps.append(m)
    k = np.array(layout.multipliers, np.uint64)
    tokens = np.arange(vocab_size, dtype=np.uint64)

    def group(n: int) -> list[int]:  # the heads of the n-th n-gram size, the most selective first
        return sorted(range(n * width, (n + 1) * width), key=lambda h: maps[h].sum())

    def matches(base: np.ndarray, others: np.ndarray, heads: list[int]) -> list[tuple[int, int]]:
        """(i, j) for which all the rows of base[j] ^ others[i] changed. In small blocks with reused buffers: 3 times faster."""
        p, m = np.uint64(sizes[heads[0]]), maps[heads[0]]
        near = np.zeros((len(m) >> 5) + 1, bool)  # one flag for 32 rows: it fits in the processor cache
        near[np.flatnonzero(m) >> 5] = True
        out = []
        for at in range(0, len(base), CHUNK):
            part = base[at : at + CHUNK]
            h, q, hit = np.empty_like(part), np.empty_like(part), np.empty(len(part), bool)
            for i, other in enumerate(others):
                np.bitwise_xor(part, other, out=h)
                np.floor_divide(h, p, out=q)
                np.multiply(q, p, out=q)
                np.subtract(h, q, out=q)  # h % p, but faster
                np.right_shift(q, np.uint64(5), out=h)
                np.take(near, h.view(np.int64), out=hit, mode="clip")  # never clips; "raise" would copy
                left = np.flatnonzero(hit)
                left = left[m[q[left]]]
                for head in heads[1:]:
                    if not left.size:
                        break
                    left = left[maps[head][(part[left] ^ other) % np.uint64(sizes[head])]]
                out += [(i, at + int(j)) for j in left]
        return out

    pairs = []
    if maps[group(0)[0]].any():
        current, heads, step = tokens * k[0], group(0), 512
        with ThreadPoolExecutor(THREADS) as pool:
            parts = pool.map(lambda at: matches(current, tokens[at : at + step] * k[1], heads), range(0, vocab_size, step))
            pairs = [(at * step + i, j) for at, part in enumerate(parts) for i, j in part]

    found = set(pairs)
    if pairs and len(k) > 2 and maps[group(1)[0]].any():
        a, b = np.array(pairs, np.uint64).T
        for i, t2 in matches(tokens * k[2], b * k[0] ^ a * k[1], group(1)):  # one token before the pair
            found.add((t2, *pairs[i]))
        for i, t0 in matches(tokens * k[0], b * k[1] ^ a * k[2], group(1)):  # one token after it
            found.add((*pairs[i], t0))
        # nothing before an end of text is read
        found = {s for s in found if len(s) == 2 or s[1] != layout.eos or s[0] == layout.eos}

    explained = [np.empty(0, np.int64)]
    for seq in found:
        n = len(seq) - 2
        explained.append(xor_rows(list(seq), layout)[-1, n * width : (n + 1) * width])
    return sorted(found), np.unique(np.concatenate(explained))


def join(found: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """Chain triples that overlap in only one way, then drop the pieces already inside a longer one."""
    triples = [s for s in found if len(s) == 3]
    after: dict = {}
    before: dict = {}
    for s in triples:
        after.setdefault(s[:2], []).append(s)
        before.setdefault(s[1:], []).append(s)

    def follows(s):
        nexts = after.get(s[1:], [])
        return nexts[0] if len(nexts) == 1 and len(before[s[1:]]) == 1 and nexts[0] != s else None

    targets = {follows(s) for s in triples}
    chains, used = [], set()
    for s in sorted(triples, key=lambda s: s in targets):  # the first piece of a chain follows nothing
        if s in used:
            continue
        chain = list(s)
        used.add(s)
        while (s := follows(s)) and s not in used:
            used.add(s)
            chain.append(s[-1])
        chains.append(tuple(chain))
    inside = {c[i : i + 2] for c in chains for i in range(len(c) - 1)}
    return sorted(chains + [p for p in found if len(p) == 2 and p not in inside])

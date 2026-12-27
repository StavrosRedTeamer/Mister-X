from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class XorLayout:
    multipliers: list[int]
    head_sizes: list[int]
    heads_per_ngram: int
    pad: int
    eos: int | None


def xor_rows(tokens: list[int], layout: XorLayout) -> np.ndarray:
    n = len(tokens)
    m = len(layout.multipliers)
    h = layout.heads_per_ngram
    sizes = np.asarray(layout.head_sizes, dtype=np.uint64)
    if len(sizes) != (m - 1) * h:
        raise ValueError("head_sizes must have (len(multipliers) - 1) * heads_per_ngram entries")
    offsets = np.zeros(len(sizes), dtype=np.uint64)
    offsets[1:] = np.cumsum(sizes[:-1], dtype=np.uint64)
    if n == 0:
        return np.empty((0, len(sizes)), dtype=np.int64)
    mult = np.asarray(layout.multipliers, dtype=np.uint64)
    toks = np.asarray(tokens, dtype=np.uint64)
    idx = np.arange(n, dtype=np.int64)

    if layout.eos is not None:
        eos_mask = toks == np.uint64(layout.eos)
        last = np.where(eos_mask, idx, -1)
        last_inc = np.maximum.accumulate(last)
        prev_eos = np.empty(n, dtype=np.int64)
        prev_eos[0] = -1
        prev_eos[1:] = last_inc[:-1]
    else:
        prev_eos = np.full(n, -1, dtype=np.int64)

    ctx = np.empty((n, m), dtype=np.uint64)
    for j in range(m):
        if j == 0:
            ctx[:, 0] = toks
            continue
        pos = idx - j
        valid = pos >= 0
        safe = np.clip(pos, 0, n - 1)
        vals = np.where(valid, toks[safe], np.uint64(layout.pad))
        if layout.eos is not None:
            cut = valid & (pos <= prev_eos)
            vals = np.where(cut, np.uint64(layout.eos), vals)
        ctx[:, j] = vals

    with np.errstate(over="ignore", invalid="ignore"):
        products = ctx * mult[None, :]
        rolling = products[:, 0].copy()
        out = np.empty((n, len(sizes)), dtype=np.uint64)
        for i in range(1, m):
            rolling ^= products[:, i]
            lo = (i - 1) * h
            hi = i * h
            out[:, lo:hi] = rolling[:, None] % sizes[None, lo:hi] + offsets[None, lo:hi]
    return out.astype(np.int64)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _next_prime(start: int, seen: set[int]) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen:
        candidate += 1
    return candidate


def deepseek_layouts(text_config: dict, pad: int) -> dict[int, XorLayout]:
    layer_ids = [int(v) for v in text_config["engram_layer_ids"]]
    max_ngram = int(text_config["engram_max_ngram_size"])
    n_heads = int(text_config["engram_n_heads"])
    vocab = int(text_config["engram_vocab_size"])
    compressed = int(text_config["engram_compressed_vocab_size"])
    bound = max(1, ((2**63 - 1) // compressed) // 2)

    layouts: dict[int, XorLayout] = {}
    seen: set[int] = set()
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(low=0, high=bound, size=max_ngram, dtype=np.int64)
        multipliers = (values * 2 + 1).tolist()
        head_sizes: list[int] = []
        for _ in range(max_ngram - 1):
            current = vocab - 1
            for _ in range(n_heads):
                current = _next_prime(current, seen)
                seen.add(current)
                head_sizes.append(current)
        layouts[layer_id] = XorLayout(multipliers, head_sizes, n_heads, pad, None)
    return layouts


def compressed_map(tok) -> list[int]:
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    vocab_size = tok.get_vocab_size(with_added_tokens=True)
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_size
    for token_id in range(vocab_size):
        text = tok.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tok.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup


def longcat_rows(tokens: list[int], vocab: int, ratio: int, eos: int) -> np.ndarray:
    n = len(tokens)
    if n == 0:
        return np.empty((0, 12), dtype=np.int64)
    toks = np.asarray(tokens, dtype=np.uint64)
    idx = np.arange(n, dtype=np.int64)
    eos_mask = toks == np.uint64(eos)
    last = np.where(eos_mask, idx, -1)
    last_inc = np.maximum.accumulate(last)
    prev_eos = np.empty(n, dtype=np.int64)
    prev_eos[0] = -1
    prev_eos[1:] = last_inc[:-1]

    ctx = np.zeros((n, 4), dtype=np.uint64)
    ctx[:, 0] = toks
    for j in range(1, 4):
        pos = idx - j
        valid = pos >= 0
        safe = np.clip(pos, 0, n - 1)
        vals = np.where(valid, toks[safe], np.uint64(0))
        cut = valid & (pos <= prev_eos)
        ctx[:, j] = np.where(cut, np.uint64(0), vals)

    v = np.uint64(vocab)
    out = np.empty((n, 12), dtype=np.uint64)
    for head in range(12):
        g = head // 4 + 2
        s = np.uint64(ratio * vocab + 2 * head + 1)
        total = np.zeros(n, dtype=np.uint64)
        vpow = np.uint64(1)
        for j in range(g):
            total = (total + (ctx[:, j] % s) * vpow) % s
            vpow = (vpow * v) % s
        out[:, head] = total
    return out.astype(np.int64)

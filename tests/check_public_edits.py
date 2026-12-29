"""Repeat the word search on tables edited by other people. Not run by pytest: it downloads about 50 MB and uses the CPU for some minutes.

    python tests/check_public_edits.py

Pass marks, written down before the first run: Qwen 4, at least 28 names of 31 and at most 2 unrelated results per file;
Flash-Next, at least 60% of the subjects and at most 5% unrelated results. A name is found when every pair of its tokens is.
"""
import json
import struct
import urllib.request

import numpy as np

from misterx.addressing import XorLayout, _next_prime
from misterx.diff import find_words
from misterx.lookup import encode
from misterx.remote import remote_tokenizer
from tokenizers import Tokenizer

DM = "https://raw.githubusercontent.com/davidmartin2077/qwen4-ple-knowledge-injection/0348e82a5e47ef70da59d83221bc0d89563368a0/results/"
EG = "https://raw.githubusercontent.com/fulvian/engraft-ngram/6c6963e49ccc1f649e028f1977b90ec1d5c51919/data/quail/"
MUBIT = "https://huggingface.co/MubitLabs/Mubit-Qwen4-35B-A3B-NGram-Memory-512/resolve/41d365fbe96f8022cfc4e1108d70eea1d0c2847a/mubit_ngram_512_sparse_patch.safetensors"
QWEN4 = ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8")
FLASH = ("Qwen/Qwen3.8-Flash-Next", "812d96e10a0dd82b69d749e68693698cf6c36daa")
END = 248044


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read(100_000_000)


def layout(first):
    sizes, seen = [], set()
    for _ in range(16):
        first = _next_prime(first, seen)
        seen.add(first)
        sizes.append(first)
    return XorLayout([23703573157769, 20109073645365, 8052911324071], sizes, 8, END, END)


def report(title, ids, first, model, names, related):
    tok = Tokenizer.from_file(remote_tokenizer(*model))
    found, explained = find_words(ids, layout(first), 248320)
    pairs = {p for p in found if len(p) == 2}
    hit = total = 0
    for name in names:
        if len(encode(tok, name)) == 1:  # no pair of its own: not counted
            continue
        total += 1
        ways = [w for w in (encode(tok, name), encode(tok, " " + name)) if len(w) > 1]
        hit += any(all(p in pairs for p in zip(w, w[1:])) for w in ways)
    grams = related(tok)
    extra = sum(f not in grams for f in found)
    print(f"{title}: {len(ids)} rows, names {hit}/{total}, results {len(found)}, unrelated {extra}, rows explained {len(explained)}", flush=True)


def pieces(sequences):
    return {tuple(s[i : i + n]) for s in sequences for n in (2, 3) for i in range(len(s) - n + 1)}


def qwen(path):
    d = json.loads(get(DM + path))
    old, new = (np.frombuffer(bytes.fromhex(d[k]), np.uint8).reshape(len(d["rows"]), -1) for k in ("old_hex", "new_hex"))
    names = list(d.get("entities") or d["codenames"])
    ids = np.array(d["rows"])[(old != new).any(axis=1)]
    report(path, ids, 10_000_000, QWEN4, names, lambda tok: pieces(encode(tok, p + n) for n in names for p in ("", " ")))


def flash():
    b = get(EG + "overlays/s0b/merged.pleo")
    ids = np.frombuffer(b, "<i4", struct.unpack("<I", b[4:8])[0], 12).astype(np.int64)
    texts, tests = (json.loads(get(EG + f"corpus/s0b/{f}.json"))["fragments"] for f in ("usage_corpus_resolved", "test_corpus_resolved"))
    names = sorted({t["subject"] for t in texts})
    report("engraft s0b", ids, 20_000_000, FLASH, names, lambda tok: pieces(t["tokens"] for t in texts + tests))


def mubit():
    b = get(MUBIT)
    n = int.from_bytes(b[:8], "little")
    first, last = json.loads(b[8 : 8 + n])["ple_sparse.global_row_indices"]["data_offsets"]
    report("Mubit 512", np.unique(np.frombuffer(b[8 + n + first : 8 + n + last], "<i8")), 10_000_000, QWEN4, [], lambda tok: set())


if __name__ == "__main__":
    qwen("08_ple_addressing/ple_router_patch.json")
    qwen("07_rag_vs_ple_knoweval/ple_patch.json")
    qwen("07_rag_vs_ple_knoweval/ple_patch_distilled.json")
    flash()
    mubit()

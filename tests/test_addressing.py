import json
import os
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer

from misterx.addressing import XorLayout, compressed_map, deepseek_layouts, longcat_rows, xor_rows

DS_CONFIG = {
    "engram_layer_ids": [1, 14],
    "engram_num_embeddings": [384006168, 384016682],
    "engram_max_ngram_size": 4,
    "engram_vocab_size": 16000000,
    "engram_n_heads": 8,
    "engram_head_dim": 256,
    "engram_pad_token_id": 2,
    "engram_compressed_vocab_size": 99092,
}


def load(n):
    with open(Path(__file__).parent / f"vectors/{n}.json") as f:
        return json.load(f)


@pytest.mark.parametrize("name", ["flash_next", "qwen4_35b"])
def test_qwen(name):
    v = load("qwen")
    lay = XorLayout(v["multipliers"], v[name]["head_sizes"], 8, v["eos"], v["eos"])
    for c in v[name]["cases"]:  # ctx goes from the newest token to the oldest
        assert xor_rows(c["ctx"][::-1], lay)[-1].tolist() == c["rows"]


def test_longcat():
    for c in load("longcat")["cases"]:
        assert longcat_rows(c["tokens"], 131072, 78, 2).tolist() == c["rows"]


def test_deepseek_sizes():
    lay = deepseek_layouts(DS_CONFIG, pad=0)
    assert [sum(lay[i].head_sizes) for i in (1, 14)] == [384006168, 384016682]


@pytest.mark.skipif("MISTERX_DS_TOKENIZER" not in os.environ, reason="needs the DeepSeek tokenizer")
def test_deepseek():
    m = compressed_map(Tokenizer.from_file(os.environ["MISTERX_DS_TOKENIZER"]))
    assert max(m) + 1 == 99092
    lay = deepseek_layouts(DS_CONFIG, pad=m[2])
    for c in load("deepseek")["cases"]:
        got = [xor_rows([m[t] for t in c["tokens"]], lay[i]).tolist() for i in (1, 14)]
        assert [list(x) for x in zip(*got)] == c["rows"]


def test_deepseek_from_reduced_ids():
    reduced = load("deepseek_reduced")
    lay = deepseek_layouts(DS_CONFIG, pad=reduced["pad"])
    for ids, c in zip(reduced["cases"], load("deepseek")["cases"], strict=True):
        got = [xor_rows(ids, lay[i]).tolist() for i in (1, 14)]
        assert [list(x) for x in zip(*got)] == c["rows"]


def test_compressed_map_joins_case_accents_and_spaces():
    from tokenizers import models

    words = ["the", "The", " THE", "th\u00e9", "\u2003the\t", "tea", " ", "  ", ""]
    m = compressed_map(Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="the")))
    assert m == [0, 0, 0, 0, 0, 1, 2, 2, 3]


def by_hand(tokens, multipliers, sizes, heads, filler):
    """The rules of docs/formats.md, one token at a time. `filler` is both padding and end of text."""
    out = []
    for p in range(len(tokens)):
        context = [tokens[p]]
        for back in range(1, len(multipliers)):
            ended = filler in context[1:]
            context.append(filler if ended or p - back < 0 else tokens[p - back])
        row = []
        for h, size in enumerate(sizes):
            value = 0
            for t, k in list(zip(context, multipliers))[: h // heads + 2]:
                value ^= t * k % 2**64
            row.append(value % size + sum(sizes[:h]))
        out.append(row)
    return out


def test_local_table_with_short_contexts_and_end_of_text(tiny_source):
    from conftest import EOS, PRIMES

    tokens = [5, 9, EOS, 7, 8, 3, EOS, EOS, 4]
    assert tiny_source.rows(tokens).tolist() == by_hand(tokens, [3, 5, 7], PRIMES, 8, EOS)

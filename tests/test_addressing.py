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

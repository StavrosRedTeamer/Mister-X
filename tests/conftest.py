from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
from gguf.constants import GGUFValueType as VT

PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
N_ROWS = 384
EOS = 1024


def _add_ple(w, sizes=PRIMES, offsets=None, eos=EOS, multipliers=(3, 5, 7)):
    if offsets is None:
        offsets = []
        cur = 0
        for s in sizes:
            offsets.append(cur)
            cur += s
    w.add_key_value("qwen4exp.ple.layers", [1], VT.ARRAY, VT.INT32)
    w.add_uint32("qwen4exp.ple.ngram_size", 3)
    w.add_uint32("qwen4exp.ple.heads_per_ngram", 8)
    w.add_uint32("qwen4exp.ple.eos_token_id", eos)
    w.add_key_value("qwen4exp.ple.layer_multipliers", list(multipliers), VT.ARRAY, VT.INT64)
    w.add_key_value("qwen4exp.ple.head_offsets", offsets, VT.ARRAY, VT.UINT64)
    w.add_key_value("qwen4exp.ple.head_vocab_sizes", list(sizes), VT.ARRAY, VT.UINT64)


def _finish(w, path):
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


@pytest.fixture
def tiny_gguf(tmp_path):
    path = tmp_path / "tiny.gguf"
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    w.add_name("tiny-qwen")
    w.add_embedding_length_per_layer_input(8)
    _add_ple(w)
    w.add_key_value("tokenizer.ggml.tokens", ["<unk>", "a", "b", "c"], VT.ARRAY, VT.STRING)
    data = np.arange(N_ROWS * 8, dtype=np.float32).reshape(N_ROWS, 8)
    w.add_tensor("per_layer_token_embd.weight", data)
    _finish(w, path)
    return SimpleNamespace(path=str(path), data=data)


@pytest.fixture
def gguf_padded_shape(tmp_path):
    """Like llama-gguf-split --merge, which writes every shape with 4 dimensions."""
    path = tmp_path / "padded.gguf"
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    _add_ple(w)
    data = np.arange(N_ROWS * 8, dtype=np.float32).reshape(N_ROWS, 8)
    w.add_tensor("per_layer_token_embd.weight", data[None, None])
    _finish(w, path)
    return SimpleNamespace(path=str(path), data=data)


@pytest.fixture
def gguf_without_table(tmp_path):
    path = tmp_path / "no_table.gguf"
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_name("llama-like")
    w.add_tensor("token_embd.weight", np.zeros((4, 8), dtype=np.float32))
    return _finish(w, path)


@pytest.fixture
def gguf_metadata_only(tmp_path):
    path = tmp_path / "meta_only.gguf"
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    w.add_name("meta-only")
    _add_ple(w)
    w.add_tensor("other.weight", np.zeros((4, 8), dtype=np.float32))
    return _finish(w, path)


@pytest.fixture
def gguf_table_wrong_arch(tmp_path):
    path = tmp_path / "wrong_arch.gguf"
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_name("wrong-arch")
    _add_ple(w)
    w.add_tensor("per_layer_token_embd.weight", np.zeros((N_ROWS, 8), dtype=np.float32))
    return _finish(w, path)


@pytest.fixture
def gguf_offsets_beyond_rows(tmp_path):
    path = tmp_path / "beyond.gguf"
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    w.add_name("beyond")
    _add_ple(w, offsets=[0, 2, 5, 10, 17, 28, 41, 58, 77, 100, 129, 160, 197, 238, 281, 328])
    w.add_tensor("per_layer_token_embd.weight", np.zeros((10, 8), dtype=np.float32))
    return _finish(w, path)


@pytest.fixture
def tiny_source(tiny_gguf):
    from misterx.table import open_table

    return open_table(tiny_gguf.path)


def _write_wordlevel(path, vocab):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path))
    return str(path)


@pytest.fixture
def tiny_tok_file(tmp_path):
    return _write_wordlevel(tmp_path / "tiny_tokenizer.json", {"<unk>": 0, "a": 1, "b": 2, "c": 3})


@pytest.fixture
def tiny_tok(tiny_tok_file, tiny_source):
    from misterx.lookup import load_tokenizer

    return load_tokenizer(tiny_tok_file, tiny_source)


@pytest.fixture
def other_tok_file(tmp_path):
    return _write_wordlevel(tmp_path / "other_tokenizer.json", {"<unk>": 0, "a": 1, "b": 2, "z": 3})


@pytest.fixture
def tiny_gguf_other(tmp_path):
    path = tmp_path / "other.gguf"
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    w.add_name("other-qwen")
    w.add_embedding_length_per_layer_input(8)
    _add_ple(w)
    w.add_key_value("tokenizer.ggml.tokens", ["<unk>", "a", "b", "c"], VT.ARRAY, VT.STRING)
    data = np.arange(N_ROWS * 8, dtype=np.float32).reshape(N_ROWS, 8) + 10000.0
    w.add_tensor("per_layer_token_embd.weight", data)
    _finish(w, path)
    return SimpleNamespace(path=str(path), data=data)


@pytest.fixture
def gguf_full_model(tmp_path):
    path = tmp_path / "full.gguf"
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    w.add_name("full-model")
    w.add_embedding_length_per_layer_input(8)
    _add_ple(w)
    w.add_key_value("tokenizer.ggml.tokens", ["<unk>", "a", "b", "c"], VT.ARRAY, VT.STRING)
    data = np.arange(N_ROWS * 8, dtype=np.float32).reshape(N_ROWS, 8)
    w.add_tensor("per_layer_token_embd.weight", data)
    w.add_tensor("blk.0.attn_q.weight", np.zeros((4, 8), dtype=np.float32))
    return _finish(w, path)


@pytest.fixture
def fake_server():
    path = Path(__file__).parent / "fake_llama_server.py"
    path.chmod(path.stat().st_mode | 0o111)
    return str(path)


@pytest.fixture
def tiny_copy(tiny_source, tmp_path):
    from misterx.ablate import make_copy

    path = str(tmp_path / "copy.gguf")
    make_copy(tiny_source, path)
    return path


@pytest.fixture
def detective(tmp_path):
    """Build GGUF files with tables big enough for the word search: 300 tokens, 16 heads of about 1,000 rows."""
    from misterx.addressing import _next_prime

    sizes, seen, current = [], set(), 1009
    for _ in range(16):
        current = _next_prime(current, seen)
        seen.add(current)
        sizes.append(current)
    base = np.random.default_rng(7).standard_normal((sum(sizes) + 4, 8)).astype(np.float16)
    vocab = [f"\u0120w{i}" for i in range(299)] + ["<|end|>"]

    def make(name, rows=(), *, only_table=False, attn=0.0, dtype=np.float16, extra=()):
        data = base.copy()
        data[list(rows)] += 1
        path = tmp_path / name
        w = gguf.GGUFWriter(str(path), "qwen4exp")
        if not only_table:
            w.add_name("detective")
            _add_ple(w, sizes, eos=299, multipliers=(23703573157769, 20109073645365, 8052911324071))  # Qwen 4's: small ones make pairs collide
            w.add_key_value("tokenizer.ggml.tokens", vocab, VT.ARRAY, VT.STRING)
            for key, value in extra:
                w.add_uint16(key, value)
        w.add_tensor("per_layer_token_embd.weight", data.astype(dtype))
        if not only_table:
            w.add_tensor("blk.0.attn_q.weight", np.full((4, 8), attn, dtype=np.float32))
        return _finish(w, path)

    return make

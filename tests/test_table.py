import os
import random
from pathlib import Path

import gguf
import numpy as np
import pytest

from misterx.table import TableError, _read_header, open_table


def test_reads_rows(tiny_gguf):
    t = open_table(tiny_gguf.path)
    assert t.family == "qwen4exp" and t.row_dim == 8 and len(t.slots) == 16
    assert np.array_equal(t.values([0, 5]), tiny_gguf.data[[0, 5]])


def test_raw_and_values_checks(tiny_gguf):
    t = open_table(tiny_gguf.path)
    raw = t.raw([0, 5])
    assert raw.shape == (2, 32) and raw.dtype == np.uint8
    assert t.can_turn_off is True
    assert t.name == "tiny-qwen"
    assert t.vocab == ["<unk>", "a", "b", "c"]
    with pytest.raises(ValueError):
        t.values([t.n_rows])


def test_no_table(gguf_without_table):
    with pytest.raises(TableError, match="no n-gram table"):
        open_table(gguf_without_table)


def test_table_in_other_file(gguf_metadata_only):
    with pytest.raises(TableError, match="another file"):
        open_table(gguf_metadata_only)


def test_truncated(tiny_gguf, tmp_path):
    p = tmp_path / "t.gguf"
    p.write_bytes(Path(tiny_gguf.path).read_bytes()[:200])
    with pytest.raises(TableError, match="truncated"):
        open_table(str(p))


def test_not_gguf(tmp_path):
    p = tmp_path / "not.gguf"
    p.write_bytes(b"this is not a GGUF file")
    with pytest.raises(TableError, match="not a GGUF"):
        open_table(str(p))


def test_unsupported_version(tiny_gguf, tmp_path):
    raw = bytearray(Path(tiny_gguf.path).read_bytes())
    raw[4:8] = (2).to_bytes(4, "little")
    p = tmp_path / "v2.gguf"
    p.write_bytes(raw)
    with pytest.raises(TableError, match="unsupported version"):
        open_table(str(p))


def test_unsupported_architecture(gguf_table_wrong_arch):
    with pytest.raises(TableError, match="llama.*not supported"):
        open_table(gguf_table_wrong_arch)


def test_offsets_beyond_rows(gguf_offsets_beyond_rows):
    with pytest.raises(TableError, match="beyond"):
        open_table(gguf_offsets_beyond_rows)


def test_header_matches_gguf_reader(tiny_gguf):
    ref = gguf.GGUFReader(tiny_gguf.path)
    hdr = _read_header(tiny_gguf.path)
    for key, field in ref.fields.items():
        if key.startswith("GGUF."):
            continue
        assert hdr.metadata[key] == field.contents()
    assert [(t.name, list(t.shape), int(t.qtype), t.abs_offset) for t in hdr.tensors] == [
        (t.name, t.shape.tolist(), int(t.tensor_type), t.data_offset) for t in ref.tensors
    ]


@pytest.mark.parametrize("raw_type", ["Q4_K", "I32"])
def test_unsupported_tensor_type(tiny_gguf, raw_type):
    # the type is checked before the size, so relabelling the tiny table is enough
    raw = bytearray(Path(tiny_gguf.path).read_bytes())
    at = raw.index(b"per_layer_token_embd.weight") + len(b"per_layer_token_embd.weight") + 4 + 16
    raw[at : at + 4] = int(gguf.GGMLQuantizationType[raw_type]).to_bytes(4, "little")
    Path(tiny_gguf.path).write_bytes(raw)
    with pytest.raises(TableError, match="unsupported tensor type"):
        open_table(tiny_gguf.path)


def test_wrong_ngram_size(tiny_gguf):
    raw = bytearray(Path(tiny_gguf.path).read_bytes())
    at = raw.index(b"qwen4exp.ple.ngram_size") + len(b"qwen4exp.ple.ngram_size") + 4
    raw[at : at + 4] = (2).to_bytes(4, "little")
    Path(tiny_gguf.path).write_bytes(raw)
    with pytest.raises(TableError, match="ngram_size"):
        open_table(tiny_gguf.path)


def _edit(path, key: bytes, new: bytes, skip=4):
    raw = bytearray(Path(path).read_bytes())
    at = raw.index(key) + len(key) + skip
    raw[at : at + len(new)] = new
    Path(path).write_bytes(raw)


def test_table_cut_short(tiny_gguf):
    os.truncate(tiny_gguf.path, os.path.getsize(tiny_gguf.path) - 32)
    with pytest.raises(TableError, match="truncated"):
        open_table(tiny_gguf.path)


def test_offsets_not_cumulative(tiny_gguf):
    _edit(tiny_gguf.path, b"qwen4exp.ple.head_offsets", (1).to_bytes(8, "little"), skip=4 + 12 + 8)
    with pytest.raises(TableError, match="not cumulative"):
        open_table(tiny_gguf.path)


@pytest.mark.parametrize("width", [2**31, 2**40, 2**60])
def test_huge_row_width_allocates_nothing(tiny_gguf, monkeypatch, width):
    monkeypatch.setattr("misterx.table.dequantize", lambda *a: pytest.fail("decoded before checking the size"))
    _edit(tiny_gguf.path, b"per_layer_token_embd.weight", width.to_bytes(8, "little"))
    with pytest.raises(TableError, match="truncated"):
        open_table(tiny_gguf.path)


def test_split_model(tmp_path):
    from conftest import _add_ple, _finish

    first = gguf.GGUFWriter(str(tmp_path / "1.gguf"), "qwen4exp")
    _add_ple(first)
    first.add_uint16("split.count", 3)
    first.add_tensor("other.weight", np.zeros((4, 8), dtype=np.float32))
    second = gguf.GGUFWriter(str(tmp_path / "3.gguf"), "")
    second.kv_data[0].clear()
    second.add_uint16("split.count", 3)
    second.add_tensor("per_layer_token_embd.weight", np.zeros((4, 8), dtype=np.float32))
    for name, w in (("1.gguf", first), ("3.gguf", second)):
        with pytest.raises(TableError, match="llama-gguf-split --merge"):
            open_table(_finish(w, tmp_path / name))


def test_random_damage_gives_a_clear_error(tiny_gguf):
    good = Path(tiny_gguf.path).read_bytes()
    end = len(good) - tiny_gguf.data.nbytes
    rng = random.Random(0)
    for _ in range(1500):
        raw = bytearray(good)
        for _ in range(rng.randint(1, 4)):
            raw[rng.randrange(4, end)] = rng.choice([0, 1, 8, 9, 127, 255, rng.randrange(256)])
        Path(tiny_gguf.path).write_bytes(raw)
        try:
            open_table(tiny_gguf.path).rows([1, 2, 1024, 3])
        except TableError:
            pass


def test_table_shape_padded_with_ones(gguf_padded_shape):
    t = open_table(gguf_padded_shape.path)
    assert (t.row_dim, t.n_rows) == (8, len(gguf_padded_shape.data))
    assert np.array_equal(t.values([0, 5]), gguf_padded_shape.data[[0, 5]])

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

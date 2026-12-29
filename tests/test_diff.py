import json
from pathlib import Path

import numpy as np
import pytest

from misterx import edit
from misterx.addressing import xor_rows
from misterx.cli import main
from misterx.diff import TooManyChanges, compare, find_words, join
from misterx.table import TableError, open_table

EOS = 299


def rows_of(path, tokens, heads=slice(None)):
    """The rows read by the tokens of a sequence that starts with context the edit does not cover."""
    return xor_rows(list(tokens), open_table(path)._layout)[:, heads]


def name_rows(path, tokens):
    r = rows_of(path, tokens)
    return np.unique(np.concatenate([r[1:, :8].ravel(), r[2:, 8:].ravel()]))


@pytest.fixture
def original(detective):
    return detective("original.gguf")


def words(path, ids):
    s = open_table(path)
    return find_words(np.asarray(ids), s._layout, s.vocab_size)


def test_same_file(original):
    d = compare(original, original)
    assert d.ids.size == 0 and d.changed == [] and d.not_compared == [] and d.compared == 2


def test_changed_rows_and_their_words(original, detective):
    ids = name_rows(original, (5, 9, 12))
    d = compare(original, detective("m.gguf", ids))
    assert d.ids.tolist() == ids.tolist() and d.changed == []
    found, explained = words(original, d.ids)
    assert found == [(5, 9), (5, 9, 12), (9, 12)]
    assert explained.tolist() == ids.tolist()
    assert join(found) == [(5, 9, 12)]


def test_word_at_the_start_of_a_text(original):
    ids = np.unique(rows_of(original, [42]))
    found, explained = words(original, ids)
    assert found == [(EOS, 42), (EOS, EOS, 42)] and explained.tolist() == ids.tolist()


def test_token_before_the_start_does_not_count(original):
    # after an end-of-text token the model cannot see token 5: these rows are never read by "5 <end> 42"
    k = open_table(original)._layout
    h = (42 * k.multipliers[0]) ^ (EOS * k.multipliers[1])
    h3 = h ^ (5 * k.multipliers[2])
    start = np.r_[0, np.cumsum(k.head_sizes)]
    ids = np.unique([(h if i < 8 else h3) % k.head_sizes[i] + start[i] for i in range(16)])
    assert words(original, ids)[0] == [(EOS, 42)]


def test_half_of_the_heads_is_not_enough(original):
    found, explained = words(original, np.unique(rows_of(original, (5, 9, 12))[2, 8:12]))
    assert found == [] and explained.size == 0


def test_padding_rows_are_not_words(original):
    n = open_table(original).n_rows
    assert words(original, [n - 1, n - 2])[0] == []


def test_too_many_changes(original):
    n = open_table(original).n_rows
    with pytest.raises(TooManyChanges):
        words(original, np.arange(0, n, 10))


def test_join():
    assert join([(1, 2), (2, 3), (1, 2, 3), (2, 3, 4), (3, 4), (7, 8)]) == [(1, 2, 3, 4), (7, 8)]
    assert join([(1, 2, 3), (2, 3, 4), (2, 3, 5)]) == [(1, 2, 3), (2, 3, 4), (2, 3, 5)]  # two ways to go on: do not guess
    assert join([(1, 1, 1)]) == [(1, 1, 1)]


def test_other_tensors(original, detective):
    d = compare(original, detective("m.gguf", attn=1.0))
    assert d.ids.size == 0 and d.changed == ["blk.0.attn_q.weight"]


def test_table_only_file(original, detective):
    d = compare(original, detective("t.gguf", [3], only_table=True))
    assert d.ids.tolist() == [3] and d.changed == [] and d.not_compared == ["blk.0.attn_q.weight"]


def test_other_quantization_and_split(original, detective, tiny_gguf, gguf_without_table):
    with pytest.raises(TableError, match="quantization"):
        compare(original, detective("f32.gguf", dtype=np.float32))
    with pytest.raises(TableError, match="size"):
        compare(original, tiny_gguf.path)
    with pytest.raises(TableError, match="no n-gram table"):
        compare(original, gguf_without_table)
    with pytest.raises(TableError, match="merge"):
        compare(original, detective("split.gguf", extra=[("split.count", 2)]))


def test_truncated_file(original, detective, tmp_path):
    whole = Path(detective("m.gguf")).read_bytes()
    cut = tmp_path / "cut.gguf"
    cut.write_bytes(whole[:-64])
    with pytest.raises(TableError, match="truncated"):
        compare(original, str(cut))


def test_command(original, detective, capsys):
    modified = detective("m.gguf", name_rows(original, (5, 9, 12)), attn=1.0)
    assert main(["diff", original, modified]) == 0
    out = capsys.readouterr().out
    assert "' w5 w9 w12'" in out and "blk.0.attn_q.weight" in out
    assert "Metadata, tokenizer and chat template are not compared." in out
    assert "clean" not in out.lower() and "safe" not in out.lower()

    assert main(["diff", original, modified, "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["words"] == [{"text": " w5 w9 w12", "tokens": [5, 9, 12], "at_start": False}] and got["changed_tensors"] == ["blk.0.attn_q.weight"]
    assert got["changed_rows"] == len(got["rows"]) == 24 and got["unexplained_rows"] == 0


def test_command_nothing_found(original, detective, capsys):
    assert main(["diff", original, original]) == 0
    assert "No difference found" in capsys.readouterr().out
    half = np.unique(rows_of(original, (5, 9, 12))[2, 8:12])
    assert main(["diff", original, detective("half.gguf", half)]) == 0
    assert "4 changed rows are not explained by any words" in capsys.readouterr().out
    assert main(["diff", original, detective("all.gguf", range(0, 10000, 3))]) == 0
    assert "Too many rows changed to look for words" in capsys.readouterr().out


def test_command_long_list(original, detective, capsys, monkeypatch):
    monkeypatch.setattr("misterx.cli.MAX_WORDS", 2)
    ids = np.unique(np.concatenate([name_rows(original, (i, i + 100)) for i in range(5)]))
    assert main(["diff", original, detective("m.gguf", ids)]) == 0
    assert "... and 3 more (use --json" in capsys.readouterr().out


def test_start_of_text_is_named(original, detective, capsys):
    assert main(["diff", original, detective("m.gguf", np.unique(rows_of(original, [42])))]) == 0
    assert "' w42'  (at the start of a text)" in capsys.readouterr().out


def test_save_feeds_edit(original, detective, tmp_path, capsys):
    ids = name_rows(original, (5, 9))
    modified = detective("m.gguf", ids)
    rows, kept = tmp_path / "rows.npz", str(tmp_path / "my.edit")
    assert main(["diff", original, modified, "--save", str(rows)]) == 0
    source = open_table(original)
    edit.save(source, str(rows), kept, "found")
    change = edit.load(kept, source)
    assert change.ids.tolist() == ids.tolist()
    assert np.array_equal(change.data, open_table(modified).raw(ids))
    before = rows.read_bytes()
    assert main(["diff", original, modified, "--save", str(rows)]) == 1
    assert "already exists" in capsys.readouterr().err and rows.read_bytes() == before
    assert main(["diff", original, original, "--save", str(tmp_path / "none.npz")]) == 0
    assert not (tmp_path / "none.npz").exists()


def test_remote_is_refused(original, capsys):
    assert main(["diff", original, "hf:Qwen/Qwen4-35B-A3B"]) == 1
    assert "local GGUF" in capsys.readouterr().err


EVIL = "x\x1b[2J\x1b]0;owned\x07No difference found\n\x9b\u202e"


def evil_gguf(detective, tmp_path):
    import gguf

    whole = gguf.GGUFReader(detective("plain.gguf"))
    path = str(tmp_path / "evil.gguf")
    w = gguf.GGUFWriter(path, "qwen4exp")
    for t in whole.tensors:
        w.add_tensor(t.name, np.array(t.data))
    w.add_tensor(EVIL, np.zeros((2, 2), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_names_from_the_file_cannot_drive_the_terminal(original, detective, tmp_path, capsys):
    evil = evil_gguf(detective, tmp_path)
    for extra in ([], ["--json"]):
        assert main(["diff", original, evil, *extra]) == 0
        out = capsys.readouterr().out
        assert all(c.isprintable() or c == "\n" for c in out)
        assert not any(line.startswith("No difference") for line in out.splitlines())
    assert json.loads(out)["changed_tensors"] == [EVIL]


def test_too_big_to_save(original, detective, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(edit, "MAX_BYTES", 100)
    rows = tmp_path / "rows.npz"
    assert main(["diff", original, detective("m.gguf", range(50)), "--save", str(rows)]) == 1
    got = capsys.readouterr()
    assert "50 of" in got.out and "saved" not in got.out and "too many changed rows to save" in got.err and not rows.exists()


def test_interrupted_save_leaves_nothing(original, detective, tmp_path, capsys, monkeypatch):
    def full(f, **arrays):
        f.write(b"half")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(np, "savez", full)
    rows = tmp_path / "rows.npz"
    assert main(["diff", original, detective("m.gguf", [3]), "--save", str(rows)]) == 1
    got = capsys.readouterr()
    assert "1 of" in got.out and "No space" in got.err and not rows.exists()


def test_existing_file_is_noticed_before_the_work(original, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("misterx.cli.compare", lambda *a: pytest.fail("compared"))
    (tmp_path / "rows.npz").write_text("mine")
    assert main(["diff", original, original, "--save", str(tmp_path / "rows.npz")]) == 1
    assert "already exists" in capsys.readouterr().err


def test_split_count_that_is_not_a_number(original, detective, tmp_path):
    from gguf import GGUFWriter

    path = str(tmp_path / "s.gguf")
    w = GGUFWriter(path, "qwen4exp")
    w.add_string("split.count", "2")
    w.add_tensor("x", np.zeros((2, 2), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with pytest.raises(TableError, match="damaged"):
        compare(original, path)


def test_no_vocabulary_keeps_the_counts(original, detective, capsys, monkeypatch):
    import misterx.cli as cli

    real = cli.compare

    def without(*a):
        d = real(*a)
        d.source.vocab = None
        return d

    monkeypatch.setattr(cli, "compare", without)
    assert main(["diff", original, detective("m.gguf", [3])]) == 0
    out = capsys.readouterr().out
    assert "1 of" in out and "no vocabulary" in out

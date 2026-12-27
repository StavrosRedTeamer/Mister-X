import json
import os
import signal
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from misterx import cli, edit
from misterx.ablate import AblateError, make_copy, read_copy, read_edits, recover, replaced
from misterx.table import open_table


def _rows(source, tmp_path, ids, name, value=1000.0):
    ids = np.array(ids, np.int64)
    data = np.full((len(ids), source.row_dim), value, np.float32).view(np.uint8)
    path = str(tmp_path / f"{name}.npz")
    np.savez(path, ids=ids, data=data, original=source.raw(ids))
    return path


def _make(source, tmp_path, ids, name, value=1000.0):
    path = str(tmp_path / f"{name}.edit")
    edit.save(source, _rows(source, tmp_path, ids, name, value), path, name)
    return path


@pytest.fixture
def made(tiny_source, tmp_path):
    def make(ids, name, value=1000.0):
        return edit.load(_make(tiny_source, tmp_path, ids, name, value), tiny_source)

    return make


def test_save_is_plain_and_anonymous(tiny_source, tmp_path):
    path = _make(tiny_source, tmp_path, [3, 7], "one")
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == {"version", "name", "arch", "qtype", "n_rows", "bytes_per_row", "ids", "data", "original"}
        assert str(z["name"]) == "one"
    with zipfile.ZipFile(path) as z:
        assert {i.date_time for i in z.infolist()} == {(1980, 1, 1, 0, 0, 0)}
    assert str(tmp_path).encode() not in Path(path).read_bytes()


def test_on_and_undo_in_any_order(tiny_gguf, tiny_source, tiny_copy, made):
    model, clean = Path(tiny_gguf.path).read_bytes(), Path(tiny_copy).read_bytes()
    a, b = made([3, 7], "a"), made([9], "b", 5.0)
    for order in ([a, b], [b, a]):
        assert edit.switch_on(tiny_source, a, tiny_copy) and edit.switch_on(tiny_source, b, tiny_copy)
        assert not edit.switch_on(tiny_source, a, tiny_copy)
        assert [r["name"] for r in read_edits(tiny_copy)] == ["a", "b"]
        assert (read_copy(tiny_copy)[[3, 7]] == 1000).all() and (read_copy(tiny_copy)[9] == 5).all()
        assert edit.switch_off(tiny_source, order[0], tiny_copy)
        assert not edit.switch_off(tiny_source, order[0], tiny_copy)
        assert (read_copy(tiny_copy)[order[1].ids] == _values(order[1])).all()
        assert edit.switch_off(tiny_source, order[1], tiny_copy)
        assert Path(tiny_copy).read_bytes() == clean
        assert not os.path.exists(tiny_copy + ".edits.json") and not os.path.exists(tiny_copy + ".off.json")
    assert Path(tiny_gguf.path).read_bytes() == model


def _values(change):
    return change.data.view(np.float32)


def test_conflict_names_the_other_edit(tiny_source, tiny_copy, made):
    a, b = made([3, 7], "first"), made([7, 9], "second", 5.0)
    edit.switch_on(tiny_source, a, tiny_copy)
    on = Path(tiny_copy).read_bytes()
    with pytest.raises(AblateError, match="already changed by 'first'"):
        edit.switch_on(tiny_source, b, tiny_copy)
    assert not edit.switch_off(tiny_source, b, tiny_copy)
    assert Path(tiny_copy).read_bytes() == on


def test_off_refuses_a_copy_with_edits(tiny_source, tiny_copy, made):
    edit.switch_on(tiny_source, made([3], "a"), tiny_copy)
    on = Path(tiny_copy).read_bytes()
    with pytest.raises(AblateError, match="edits on"):
        recover(tiny_source, tiny_copy)
    with pytest.raises(AblateError, match="edits on"):
        with replaced(tiny_source, tiny_copy, [50]):
            pass
    assert Path(tiny_copy).read_bytes() == on


def test_a_new_copy_forgets_the_list_of_a_removed_one(tiny_source, tiny_copy, made):
    edit.switch_on(tiny_source, made([3], "a"), tiny_copy)
    os.remove(tiny_copy)
    make_copy(tiny_source, tiny_copy)
    assert read_edits(tiny_copy) == []


def test_undo_on_a_renamed_copy(tiny_source, tiny_copy, made, tmp_path):
    clean = Path(tiny_copy).read_bytes()
    a = made([3], "a")
    edit.switch_on(tiny_source, a, tiny_copy)
    renamed = str(tmp_path / "renamed.gguf")
    os.rename(tiny_copy, renamed)
    with pytest.raises(AblateError, match="other changes"):
        edit.switch_off(tiny_source, made([3], "b", 2.0), renamed)
    assert edit.switch_off(tiny_source, a, renamed)
    assert Path(renamed).read_bytes() == clean


# kill -9 at each step of `on` and `undo`
_KILL = """
import os, signal, sys
from misterx import ablate, edit
from misterx.table import open_table
model, copy, path, action, step = sys.argv[1:]
die = lambda: os.kill(os.getpid(), signal.SIGKILL)
write = ablate._Copy.write
def half(self, ids, data):
    write(self, ids[:1], data[:1]); die()
if step == "journal":
    def cut(self, ids):
        open(self.journal, "wb").write(b"[3"); die()
    ablate._Copy.write_journal = cut
elif step == "rows":
    ablate._Copy.write = half
elif step == "list":
    ablate._Copy.set_edits = lambda self, r: die()
elif step == "end":
    ablate._Copy._drop_journal = lambda self: die()
source = open_table(model)
getattr(edit, action)(source, edit.load(path, source), copy)
"""


@pytest.mark.parametrize("step", ["journal", "rows", "list", "end"])
@pytest.mark.parametrize("action", ["switch_on", "switch_off"])
def test_killed_in_the_middle(tiny_gguf, tiny_source, tiny_copy, made, tmp_path, action, step):
    model, clean = Path(tiny_gguf.path).read_bytes(), Path(tiny_copy).read_bytes()
    other, a = made([100], "other", 7.0), made([3, 7], "a")
    edit.switch_on(tiny_source, other, tiny_copy)
    with_other = Path(tiny_copy).read_bytes()
    if action == "switch_off":
        edit.switch_on(tiny_source, a, tiny_copy)
    both = Path(tiny_copy).read_bytes()
    done = subprocess.run([sys.executable, "-c", _KILL, tiny_gguf.path, tiny_copy, str(tmp_path / "a.edit"), action, step])
    assert done.returncode == -signal.SIGKILL
    with pytest.raises(AblateError, match="edits on"):  # the next command repairs, even one that then refuses
        recover(tiny_source, tiny_copy)
    assert not os.path.exists(tiny_copy + ".off.json")
    # a damaged journal means no row had changed yet; otherwise the interrupted edit ends up off
    assert Path(tiny_copy).read_bytes() == (both if step == "journal" else with_other)
    assert [r["name"] for r in read_edits(tiny_copy)] == (["other", "a"] if step == "journal" and action == "switch_off" else ["other"])
    edit.switch_off(tiny_source, a, tiny_copy)
    assert edit.switch_on(tiny_source, a, tiny_copy)
    edit.switch_off(tiny_source, a, tiny_copy)
    edit.switch_off(tiny_source, other, tiny_copy)
    assert Path(tiny_copy).read_bytes() == clean
    assert Path(tiny_gguf.path).read_bytes() == model


def test_wrong_model_and_wrong_copy(tiny_source, tiny_copy, tiny_gguf_other, made, tmp_path):
    a = made([3], "a")
    other = open_table(tiny_gguf_other.path)
    with pytest.raises(AblateError, match="wrong model"):
        edit.load(str(tmp_path / "a.edit"), other)
    other_copy = str(tmp_path / "other-copy.gguf")
    make_copy(other, other_copy)
    before = Path(other_copy).read_bytes()
    with pytest.raises(AblateError, match="does not match"):
        edit.switch_on(tiny_source, a, other_copy)
    assert Path(other_copy).read_bytes() == before
    with pytest.raises(AblateError, match="wrong model"):
        edit.save(other, str(tmp_path / "a.npz"), str(tmp_path / "x.edit"), "x")
    assert not (tmp_path / "x.edit").exists()


def test_the_model_is_never_written(tiny_gguf, tiny_source, made, tmp_path):
    before = Path(tiny_gguf.path).read_bytes()
    a = made([3], "a")
    for action in (edit.switch_on, edit.switch_off):
        with pytest.raises(AblateError, match="original model"):
            action(tiny_source, a, tiny_gguf.path)
    with pytest.raises(AblateError, match="already exists"):
        edit.save(tiny_source, str(tmp_path / "a.npz"), tiny_gguf.path, "a")
    assert Path(tiny_gguf.path).read_bytes() == before


def _resave(path, **changes):
    with np.load(path) as z:
        arrays = dict(z)
    with open(path, "wb") as f:
        np.savez(f, **{**arrays, **changes})


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"name": "bad\x1b[2J"}, "printable"),
        ({"version": 2}, "version 2"),
        ({"ids": np.array([384])}, "out of range"),
        ({"ids": np.array([-1])}, "out of range"),
        ({"ids": np.array([3], np.int32)}, "int64"),
        ({"data": np.zeros((1, 31), np.uint8)}, "shape"),
        ({"data": np.array([{}], object)}, "damaged"),
        ({"n_rows": 10**12}, "another table"),
        ({"name": 5}, "damaged"),
    ],
)
def test_bad_edit_files(tiny_source, tmp_path, changes, match):
    path = _make(tiny_source, tmp_path, [3], "a")
    _resave(path, **changes)
    with pytest.raises(AblateError, match=match) as caught:
        edit.load(path, tiny_source)
    assert "\n" not in str(caught.value) and "\x1b" not in str(caught.value)


@pytest.mark.parametrize("damage", ["truncated", "flipped", "text", "huge", "missing"])
def test_damaged_edit_file(tiny_gguf, tiny_source, tmp_path, damage, capsys):
    path = Path(_make(tiny_source, tmp_path, [3], "a"))
    good = path.read_bytes()
    if damage == "truncated":
        path.write_bytes(good[: len(good) // 2])
    elif damage == "flipped":
        at = good.index(np.full(8, 1000, np.float32).tobytes())
        path.write_bytes(good[:at] + b"\xff" + good[at + 1 :])
    elif damage == "text":
        path.write_text("hello")
    elif damage == "huge":  # a header that asks for far more memory than the file holds
        with zipfile.ZipFile(path) as z:
            members = {n: z.read(n) for n in z.namelist()}
        members["data.npy"] = members["data.npy"].replace(b"(1, 32), }          ", b"(1000000000000,), }")
        with zipfile.ZipFile(path, "w") as z:
            for n, body in members.items():
                z.writestr(n, body)
    else:
        path.unlink()
    copy = str(tmp_path / "c.gguf")
    assert cli.main(["edit", "on", str(path), tiny_gguf.path, "--copy", copy]) == 1
    err = capsys.readouterr().err
    assert err.startswith("misterx: ") and err.count("\n") == 1 and "unexpected" not in err
    assert not os.path.exists(copy)


def test_damaged_list_of_edits_writes_nothing(tiny_source, tiny_copy, made):
    a = made([3], "a")
    before = Path(tiny_copy).read_bytes()
    Path(tiny_copy + ".edits.json").write_text("{nonsense")
    with pytest.raises(AblateError, match="damaged"):
        edit.switch_on(tiny_source, a, tiny_copy)
    assert Path(tiny_copy).read_bytes() == before


def _questions(tmp_path, new, keep):
    path = tmp_path / "q.json"
    q = lambda items: [{"text": t, "answer": a} for t, a in items]  # noqa: E731
    path.write_text(json.dumps({"new": q(new), "keep": q(keep)}))
    return str(path)


def test_cli_end_to_end(tiny_gguf, tiny_tok_file, tiny_source, tiny_copy, fake_server, tmp_path, capsys):
    model, clean = Path(tiny_gguf.path).read_bytes(), Path(tiny_copy).read_bytes()
    path = str(tmp_path / "e.edit")
    # the fake server answers from the mean of the table: a very negative row flips the first answer from 3 to 0
    rows = _rows(tiny_source, tmp_path, [3], "e", -1e7)
    questions = _questions(tmp_path, [("a", "zzz")], [("b", "c"), ("c", "a")])  # "zzz" is unknown: token 0
    where = ["--copy", tiny_copy]
    assert cli.main(["edit", "save", rows, path, tiny_gguf.path, "--name", "e"]) == 0
    check = ["edit", "check", path, tiny_gguf.path, "--tokenizer", tiny_tok_file, *where,
             "--server", fake_server, "--questions", questions]  # fmt: skip
    capsys.readouterr()
    assert cli.main([*check, "--", "--lazy-mode", "on"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Edit 'e': 1 rows",
        "new: answer first before 0 of 1, after 1 of 1",
        "keep: answer first before 1 of 2; of those, lost after 1",
        "  lost: 'b' -> 'c'",
    ]
    assert Path(tiny_copy).read_bytes() == clean and not os.path.exists(tiny_copy + ".off.json")
    assert cli.main(["edit", "on", path, tiny_gguf.path, *where]) == 0
    capsys.readouterr()
    assert cli.main(["edit", "list", *where]) == 0
    assert capsys.readouterr().out == "e  (1 rows)\n"
    on = Path(tiny_copy).read_bytes()
    assert cli.main(check) == 1 and "undo them" in capsys.readouterr().err
    assert Path(tiny_copy).read_bytes() == on
    assert cli.main(["edit", "undo", path, tiny_gguf.path, *where]) == 0
    assert Path(tiny_copy).read_bytes() == clean and Path(tiny_gguf.path).read_bytes() == model


def test_questions_need_single_token_answers(tiny_tok, tmp_path):
    with pytest.raises(AblateError, match="single token"):
        edit.load_questions(_questions(tmp_path, [("a", "b c")], []), tiny_tok)
    for bad in ('{"new": []}', '{"new": [1], "keep": []}', '{"new": [], "keep": []}'):
        (tmp_path / "bad.json").write_text(bad)
        with pytest.raises(AblateError):
            edit.load_questions(str(tmp_path / "bad.json"), tiny_tok)


def test_check_reports_a_server_that_does_not_see_the_edit(
    tiny_gguf, tiny_source, tiny_tok, tiny_copy, fake_server, made, tmp_path, monkeypatch
):
    from misterx.ablate import Runner

    monkeypatch.setenv("MISTERX_FAKE_MODE", "ignore")
    a = made([int(tiny_source.rows([1])[0, 0])], "a")
    questions = edit.load_questions(_questions(tmp_path, [("a", "b")], []), tiny_tok)
    before = Path(tiny_copy).read_bytes()
    with pytest.raises(AblateError, match="lazy-mode on"):
        edit.check(tiny_source, a, questions, Runner(fake_server, tiny_gguf.path, tiny_copy))
    assert Path(tiny_copy).read_bytes() == before and not os.path.exists(tiny_copy + ".off.json")

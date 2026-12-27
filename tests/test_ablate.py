import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
from gguf.quants import dequantize

from misterx import ablate
from misterx.ablate import (
    SWAP_TEXT,
    AblateError,
    Runner,
    make_copy,
    read_copy,
    recover,
    replaced,
    turn_off,
)
from misterx.lookup import encode
from misterx.table import TABLE_TENSOR, TURN_OFF_TYPES, _read_header, open_table


@pytest.fixture
def fake_env(monkeypatch, tmp_path):
    pid = tmp_path / "fake.pid"
    monkeypatch.setenv("MISTERX_FAKE_PIDFILE", str(pid))
    monkeypatch.setenv("MISTERX_FAKE_MODE", "normal")
    return pid


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _top10(probs):
    return [[token, round(p, 5)] for _, token, p in probs[:10]]


def test_off_and_back(tiny_source, tmp_path):
    c = str(tmp_path / "t.gguf")
    make_copy(tiny_source, c)
    before = Path(c).read_bytes()
    with replaced(tiny_source, c, [3, 7]):
        assert not read_copy(c)[[3, 7]].any()
        assert np.array_equal(read_copy(c)[4], tiny_source.values([4])[0])
    assert Path(c).read_bytes() == before
    assert not os.path.exists(c + ".off.json")


def test_recover_after_crash(tiny_gguf, tiny_source, tmp_path):
    c = str(tmp_path / "t.gguf")
    make_copy(tiny_source, c)
    before = Path(c).read_bytes()
    code = (
        "import os,sys; from misterx.table import open_table; from misterx.ablate import replaced\n"
        "cm = replaced(open_table(sys.argv[1]), sys.argv[2], [3]); cm.__enter__(); os._exit(1)"
    )
    subprocess.run([sys.executable, "-c", code, tiny_gguf.path, c])
    assert Path(c).read_bytes() != before
    assert recover(tiny_source, c) == 1
    assert Path(c).read_bytes() == before
    assert not os.path.exists(c + ".off.json")


def test_with_ids_and_repeated_target(tiny_source, tiny_copy):
    before = Path(tiny_copy).read_bytes()
    with replaced(tiny_source, tiny_copy, [3, 7], with_ids=[5, 8]):
        vals = read_copy(tiny_copy)
        assert np.array_equal(vals[3], tiny_source.values([5])[0])
        assert np.array_equal(vals[7], tiny_source.values([8])[0])
    assert Path(tiny_copy).read_bytes() == before
    with replaced(tiny_source, tiny_copy, [3, 3], with_ids=[5, 8]):
        assert np.array_equal(read_copy(tiny_copy)[3], tiny_source.values([5])[0])
    assert Path(tiny_copy).read_bytes() == before
    with pytest.raises(AblateError, match="same length"):
        with replaced(tiny_source, tiny_copy, [3], with_ids=[5, 8]):
            pass


def test_restore_after_exception(tiny_source, tiny_copy):
    before = Path(tiny_copy).read_bytes()
    with pytest.raises(RuntimeError):
        with replaced(tiny_source, tiny_copy, [1, 2, 3]):
            assert not read_copy(tiny_copy)[[1, 2, 3]].any()
            raise RuntimeError("boom")
    assert Path(tiny_copy).read_bytes() == before
    assert not os.path.exists(tiny_copy + ".off.json")


def _assert_refused(source, copy_path, match):
    before = Path(copy_path).read_bytes()
    with pytest.raises(AblateError, match=match):
        with replaced(source, copy_path, [0]):
            pass
    assert Path(copy_path).read_bytes() == before
    assert not os.path.exists(copy_path + ".off.json")


def test_copy_is_model_refused(tiny_gguf, tiny_source):
    _assert_refused(tiny_source, tiny_gguf.path, "original model")


def test_symlink_to_model_refused(tiny_gguf, tiny_source, tmp_path):
    link = tmp_path / "link.gguf"
    os.symlink(tiny_gguf.path, link)
    _assert_refused(tiny_source, str(link), "original model")


def test_hard_link_to_model_refused(tiny_gguf, tiny_source, tmp_path):
    link = tmp_path / "hard.gguf"
    os.link(tiny_gguf.path, link)
    _assert_refused(tiny_source, str(link), "original model")


def test_full_model_copy_refused(gguf_full_model, tiny_source):
    before = Path(gguf_full_model).read_bytes()
    _assert_refused(tiny_source, gguf_full_model, "table-only")
    with pytest.raises(AblateError, match="table-only"):
        recover(tiny_source, gguf_full_model)
    assert Path(gguf_full_model).read_bytes() == before


def test_recover_refuses_original_model(tiny_gguf, tiny_source):
    before = Path(tiny_gguf.path).read_bytes()
    with pytest.raises(AblateError, match="original model"):
        recover(tiny_source, tiny_gguf.path)
    assert Path(tiny_gguf.path).read_bytes() == before


def test_different_table_refused(tiny_copy, tiny_gguf_other):
    other = open_table(tiny_gguf_other.path)
    _assert_refused(other, tiny_copy, "does not match the original table")


def test_make_copy_has_only_the_table(tiny_source, tiny_copy, tiny_gguf):
    hdr = _read_header(tiny_copy)
    assert set(hdr.metadata) == {"general.architecture"}
    assert hdr.metadata["general.architecture"] == "qwen4exp"
    assert [t.name for t in hdr.tensors] == [TABLE_TENSOR]
    src_hdr = _read_header(tiny_gguf.path)
    assert hdr.tensors[0].shape == src_hdr.tensors[0].shape
    assert hdr.tensors[0].qtype == src_hdr.tensors[0].qtype
    assert np.array_equal(read_copy(tiny_copy), tiny_gguf.data)


def test_make_copy_refuses_existing(tiny_source, tmp_path):
    out = tmp_path / "copy.gguf"
    out.write_bytes(b"keep me")
    with pytest.raises(AblateError, match="already exists"):
        make_copy(tiny_source, str(out))
    assert out.read_bytes() == b"keep me"


@pytest.mark.parametrize("kind", ["file", "link", "model"])
def test_existing_part_file_is_never_touched(tiny_gguf, tmp_path, kind):
    model = Path(tiny_gguf.path)
    out = str(tmp_path / "copy.gguf")
    part = Path(out + ".part")
    if kind == "file":
        part.write_bytes(b"someone's file")
    elif kind == "link":
        part.symlink_to(model)
    else:
        model = model.rename(part)
    before, model_before = part.read_bytes(), model.read_bytes()
    with pytest.raises(AblateError, match="part already exists"):
        make_copy(open_table(str(model)), out)
    assert part.read_bytes() == before and model.read_bytes() == model_before
    assert not os.path.exists(out)


def _crash(model, copy, ids):
    code = (
        "import json,os,sys; from misterx.table import open_table; from misterx.ablate import replaced\n"
        "cm = replaced(open_table(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])); cm.__enter__(); os._exit(1)"
    )
    subprocess.run([sys.executable, "-c", code, model, copy, json.dumps(ids)])


def test_crash_then_another_model(tiny_gguf, tiny_source, tiny_gguf_other, tiny_copy):
    before = Path(tiny_copy).read_bytes()
    _crash(tiny_gguf.path, tiny_copy, [3, 7])
    crashed = Path(tiny_copy).read_bytes()
    with pytest.raises(AblateError, match="another model"):
        recover(open_table(tiny_gguf_other.path), tiny_copy)
    assert Path(tiny_copy).read_bytes() == crashed != before
    assert recover(tiny_source, tiny_copy) == 2  # the journal is still there for the right model
    assert Path(tiny_copy).read_bytes() == before


def test_crash_then_renamed_copy(tiny_gguf, tiny_source, tiny_copy, tmp_path, monkeypatch):
    monkeypatch.setattr(ablate, "_sample", lambda source: np.array([100]))  # a big table: the sample misses the row
    _crash(tiny_gguf.path, tiny_copy, [3])
    renamed = str(tmp_path / "renamed.gguf")
    os.rename(tiny_copy, renamed)
    with pytest.raises(AblateError, match="does not match"):
        with replaced(tiny_source, renamed, [3]):
            pass


def test_path_swapped_during_a_run_never_reaches_the_model(tiny_gguf, tiny_source, tiny_copy):
    before = Path(tiny_gguf.path).read_bytes()
    with replaced(tiny_source, tiny_copy, [3, 7]):
        os.rename(tiny_copy, tiny_copy + ".moved")
        os.symlink(tiny_gguf.path, tiny_copy)
    assert Path(tiny_gguf.path).read_bytes() == before
    assert np.array_equal(read_copy(tiny_copy + ".moved"), tiny_gguf.data)


def test_journal_exists_whenever_rows_may_be_off(tiny_source, tiny_copy, monkeypatch):
    seen = []
    write = ablate._Copy.write
    monkeypatch.setattr(ablate._Copy, "write", lambda self, ids, data: (seen.append(json.loads(Path(self.journal).read_text())), write(self, ids, data)))
    with replaced(tiny_source, tiny_copy, [3, 7]):
        pass
    assert seen == [[3, 7], [3, 7]]  # turning off, then putting back


def test_read_only_copy(tiny_source, tiny_copy):
    os.chmod(tiny_copy, 0o444)
    if os.access(tiny_copy, os.W_OK):
        pytest.skip("root ignores permissions")
    with pytest.raises(AblateError, match="cannot open the working copy"):
        recover(tiny_source, tiny_copy)


def test_comma_in_the_copy_path():
    with pytest.raises(AblateError, match="comma"):
        Runner("llama-server", "model.gguf", "a,b.gguf")


def test_interrupted_make_copy_leaves_no_copy(tiny_source, tmp_path, monkeypatch):
    out = tmp_path / "copy.gguf"

    def broken(src, offset, dst, nbytes):
        dst.write(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(ablate, "_stream_copy", broken)
    with pytest.raises(KeyboardInterrupt):
        make_copy(tiny_source, str(out))
    assert not out.exists()
    assert not Path(str(out) + ".part").exists()


@pytest.mark.parametrize("short", [0, 1])
def test_make_copy_not_enough_space(tiny_source, tmp_path, monkeypatch, short):
    free = 0 if short == 0 else tiny_source.size_bytes + ablate.MARGIN - 1
    monkeypatch.setattr(ablate.shutil, "disk_usage", lambda path: SimpleNamespace(free=free))
    out = tmp_path / "copy.gguf"
    with pytest.raises(AblateError, match="not enough free space"):
        make_copy(tiny_source, str(out))
    assert not out.exists()
    assert not Path(str(out) + ".part").exists()


@pytest.mark.parametrize("journal", [b"", b"{not json", b"{}", b"[0, 999999]", b'["x"]', b"[true]"])
def test_corrupt_journal_restores_whole_copy(tiny_source, tiny_copy, journal, capsys):
    before = Path(tiny_copy).read_bytes()
    hdr = _read_header(tiny_copy)
    offset = hdr.tensors[0].abs_offset
    bpr = tiny_source._bytes_per_row
    with open(tiny_copy, "r+b") as f:
        for row in (5, 200):
            f.seek(offset + row * bpr)
            f.write(bytes(bpr))
    Path(tiny_copy + ".off.json").write_bytes(journal)
    assert recover(tiny_source, tiny_copy) == 2
    assert Path(tiny_copy).read_bytes() == before
    assert not os.path.exists(tiny_copy + ".off.json")
    err = capsys.readouterr().err
    assert "journal" in err and ("damaged" in err or "incomplete" in err)


def test_second_lock_refused(tiny_source, tiny_copy):
    before = Path(tiny_copy).read_bytes()
    with ablate._open_copy(tiny_source, tiny_copy):
        with pytest.raises(AblateError, match="already in use"):
            with replaced(tiny_source, tiny_copy, [1]):
                pass
        with pytest.raises(AblateError, match="already in use"):
            recover(tiny_source, tiny_copy)
    with pytest.raises(AblateError, match="already in use"):
        with replaced(tiny_source, tiny_copy, [1]):
            with replaced(tiny_source, tiny_copy, [2]):
                pass
    assert Path(tiny_copy).read_bytes() == before
    assert not os.path.exists(tiny_copy + ".off.json")


@pytest.mark.parametrize("name", TURN_OFF_TYPES)
def test_zero_bytes_are_zero_values(name):
    qtype = GGMLQuantizationType[name]
    block, size = GGML_QUANT_SIZES[qtype]
    out = dequantize(np.zeros((1, size), dtype=np.uint8), qtype)
    assert out.shape[1] == block
    assert not out.any()


def test_turn_off_with_fake_server(tiny_source, tiny_tok, tiny_gguf, tiny_copy, fake_server, fake_env):
    ids = encode(tiny_tok, "a b c")
    before_bytes = Path(tiny_copy).read_bytes()
    with Runner(fake_server, tiny_gguf.path, tiny_copy, []) as runner:
        off = turn_off(tiny_source, tiny_tok, runner, "a b c")
        assert set(off) == {"before", "after", "swapped", "per_token", "swap_text"}
        assert off["swap_text"] == SWAP_TEXT
        assert Path(tiny_copy).read_bytes() == before_bytes
        current = runner.next_token(ids)
        assert _top10(current) == off["before"]
        assert off["after"] != off["before"]
        assert off["swapped"] != off["before"] and off["swapped"] != off["after"]
        assert all(len(pair) == 2 for pair in off["before"] + off["after"] + off["swapped"])
        top_id = current[0][0]
        assert top_id == 3
        assert len({token for _, token, _ in current}) == 1  # ids, not texts, tell tokens apart
        rows = tiny_source.rows(ids)
        all_ids = list(dict.fromkeys(int(r) for r in rows.ravel()))
        with replaced(tiny_source, tiny_copy, all_ids):
            assert _top10(runner.next_token(ids)) == off["after"]
        swap_ids = encode(tiny_tok, SWAP_TEXT)
        swap_rows = tiny_source.rows(swap_ids)
        swap_map = {}
        for i in range(len(ids)):
            for k in range(rows.shape[1]):
                swap_map.setdefault(int(rows[i, k]), int(swap_rows[i % len(swap_ids), k]))
        with replaced(tiny_source, tiny_copy, list(swap_map), [swap_map[r] for r in swap_map]):
            assert _top10(runner.next_token(ids)) == off["swapped"]
        for i in range(len(ids)):
            token_rows = list(dict.fromkeys(int(r) for r in rows[i]))
            with replaced(tiny_source, tiny_copy, token_rows):
                raw = runner.next_token(ids)
            p = next(p for j, _, p in raw if j == top_id)
            assert off["per_token"][i] == {"p": round(p, 5), "is_upper_bound": False}
            p0 = next(p for j, _, p in raw if j == 0)
            assert round(p0, 5) != round(p, 5)
        assert Path(tiny_copy).read_bytes() == before_bytes
        assert not os.path.exists(tiny_copy + ".off.json")
        assert _alive(int(fake_env.read_text()))
    assert not _alive(int(fake_env.read_text()))


def test_turn_off_server_does_not_see_changes(
    tiny_source, tiny_tok, tiny_gguf, tiny_copy, fake_server, fake_env, monkeypatch
):
    monkeypatch.setenv("MISTERX_FAKE_MODE", "ignore")
    before = Path(tiny_copy).read_bytes()
    with Runner(fake_server, tiny_gguf.path, tiny_copy, []) as runner:
        with pytest.raises(AblateError, match="lazy-mode on"):
            turn_off(tiny_source, tiny_tok, runner, "a b c")
        assert _alive(int(fake_env.read_text()))
    assert not _alive(int(fake_env.read_text()))
    assert Path(tiny_copy).read_bytes() == before
    assert not os.path.exists(tiny_copy + ".off.json")


def test_runner_exits_at_once_reports_log_and_hint(tiny_copy, fake_server, fake_env, monkeypatch):
    monkeypatch.setenv("MISTERX_FAKE_MODE", "exit")
    with pytest.raises(AblateError) as caught:
        with Runner(fake_server, "model.gguf", tiny_copy, []):
            pass
    msg = str(caught.value)
    assert "unknown argument: --ple" in msg
    assert "llama.cpp b12233 or newer is needed" in msg
    assert not _alive(int(fake_env.read_text()))


def test_next_token_reports_server_error(tiny_copy, fake_server, fake_env, monkeypatch):
    monkeypatch.setenv("MISTERX_FAKE_MODE", "error")
    with pytest.raises(AblateError, match="boom from fake server"):
        with Runner(fake_server, "model.gguf", tiny_copy, []) as runner:
            runner.next_token([1, 2])
    assert not _alive(int(fake_env.read_text()))


def test_turn_off_token_limit_and_empty(tiny_source, tiny_tok, tmp_path):
    runner = SimpleNamespace(copy=str(tmp_path / "unused.gguf"))
    with pytest.raises(ValueError, match="32"):
        turn_off(tiny_source, tiny_tok, runner, " ".join(["a"] * 33))
    with pytest.raises(ValueError, match="empty"):
        turn_off(tiny_source, tiny_tok, runner, "")


def _cli(fake_env, *args):
    return subprocess.run(
        [sys.executable, "-m", "misterx.cli", *args],
        capture_output=True,
        text=True,
    )


def test_cli_off_json_creates_copy(tiny_gguf, tiny_tok_file, tmp_path, fake_server, fake_env):
    copy = str(tmp_path / "new.gguf")
    r = _cli(
        fake_env, "off", tiny_gguf.path, "--tokenizer", tiny_tok_file, "--copy", copy,
        "--server", fake_server, "--json", "a b c", "--", "--lazy-mode", "on",
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert fake_env.with_suffix(".args").read_text().endswith("--lazy-mode on")
    data = json.loads(r.stdout)
    assert list(data) == ["model", "tokens", "off"]
    assert [t["text"] for t in data["tokens"]] == ["a", "b", "c"]
    assert data["off"]["swap_text"] == SWAP_TEXT
    assert len(data["off"]["per_token"]) == 3
    assert "creating the working copy" in r.stderr and copy in r.stderr and "GB" in r.stderr
    assert np.array_equal(read_copy(copy), tiny_gguf.data)
    assert not os.path.exists(copy + ".off.json")


def test_cli_off_plain_output(tiny_gguf, tiny_tok_file, tiny_copy, fake_server, fake_env):
    r = _cli(
        fake_env, "off", tiny_gguf.path, "--tokenizer", tiny_tok_file, "--copy", tiny_copy,
        "--server", fake_server, "a b c",
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "before" in out and "after" in out and "swapped" in out
    for token in ("'a':", "'b':", "'c':"):
        assert token in out


def test_cli_off_remote_refused(tmp_path, fake_server):
    copy = tmp_path / "copy.gguf"
    r = _cli(None, "off", "hf:owner/name", "--copy", str(copy), "--server", fake_server, "a b")
    assert r.returncode == 1
    assert "needs the whole model on this computer" in r.stderr
    assert not copy.exists()


def test_cli_off_sigterm_stops_server(
    tiny_gguf, tiny_tok_file, tiny_copy, fake_server, fake_env, monkeypatch
):
    monkeypatch.setenv("MISTERX_FAKE_MODE", "slow")
    before = Path(tiny_copy).read_bytes()
    proc = subprocess.Popen(
        [sys.executable, "-m", "misterx.cli", "off", tiny_gguf.path,
         "--tokenizer", tiny_tok_file, "--copy", tiny_copy, "--server", fake_server, "a b c"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        deadline = time.monotonic() + 10
        while not fake_env.exists() and time.monotonic() < deadline:
            assert proc.poll() is None
            time.sleep(0.05)
        assert fake_env.exists()
        server_pid = int(fake_env.read_text())
        time.sleep(0.3)
        proc.terminate()
        assert proc.wait(timeout=10) == 143
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        proc.stderr.close()
    deadline = time.monotonic() + 5
    while _alive(server_pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _alive(server_pid)
    assert Path(tiny_copy).read_bytes() == before
    assert not os.path.exists(tiny_copy + ".off.json")


def test_recover_after_a_crash_through_another_name(tiny_source, tiny_copy, tmp_path):
    link = str(tmp_path / "link-to-copy.gguf")
    os.symlink(tiny_copy, link)
    before = Path(tiny_copy).read_bytes()
    Path(os.path.realpath(link) + ".off.json").write_text("[3]")
    with open(tiny_copy, "r+b") as f:
        f.seek(_read_header(tiny_copy).tensors[0].abs_offset + 3 * tiny_source._bytes_per_row)
        f.write(bytes(tiny_source._bytes_per_row))
    assert recover(tiny_source, tiny_copy) == 1
    assert Path(tiny_copy).read_bytes() == before
    with ablate._open_copy(tiny_source, link), pytest.raises(AblateError, match="already in use"):
        recover(tiny_source, tiny_copy)


def test_tiny_effect_is_reported_not_refused(tiny_source, tiny_tok, tiny_copy):
    answers = iter([[(3, "x", 0.5)], [(3, "x", 0.5000001)], *[[(3, "x", 0.5)]] * 4])
    runner = SimpleNamespace(copy=tiny_copy, next_token=lambda ids: next(answers))
    off = turn_off(tiny_source, tiny_tok, runner, "a b c")
    assert off["before"] == off["after"] == [["x", 0.5]]


@pytest.fixture
def ctrl_c_works():
    # tests started in the background by a script ignore Ctrl+C, and so would the programs they start
    old = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, old)


def test_cli_ui_with_real_engine(tiny_gguf, tiny_tok_file, tiny_copy, fake_server, fake_env, ctrl_c_works):
    before = Path(tiny_copy).read_bytes()
    proc = subprocess.Popen(
        [sys.executable, "-m", "misterx.cli", "ui", tiny_gguf.path, "--tokenizer", tiny_tok_file,
         "--copy", tiny_copy, "--server", fake_server, "--no-browser"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        url = re.search(r"http://\S+/", proc.stdout.readline())[0]

        def call(path, text=None):
            body = None if text is None else json.dumps({"text": text}).encode()
            request = urllib.request.Request(url + path, body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=20) as r:
                return json.load(r)

        assert call("api/info")["model"]["can_turn_off"] is True
        assert len(call("api/rows", "a b c")["tokens"]) == 3
        assert not fake_env.exists()  # the model is loaded only when it is needed
        with pytest.raises(urllib.error.HTTPError) as e:
            call("api/off", " ".join("a" * 33))
        assert e.value.code == 400 and b"at most 32" in e.value.read()
        assert not fake_env.exists()
        first = call("api/off", "a b c")["off"]
        pid = int(fake_env.read_text())
        assert len(first["per_token"]) == 3 and call("api/off", "a b c")["off"] == first
        assert int(fake_env.read_text()) == pid  # the same server answers again
        os.kill(pid, signal.SIGKILL)
        time.sleep(0.2)
        assert call("api/off", "a b c")["off"] == first  # a dead server is started again
        pid = int(fake_env.read_text())
        proc.send_signal(signal.SIGINT)
        assert proc.wait(timeout=10) == 0
    finally:
        proc.kill()
        proc.communicate()
    assert not _alive(pid)
    assert Path(tiny_copy).read_bytes() == before


def test_cli_ui_without_server_cannot_turn_off(tiny_gguf, tiny_tok_file, monkeypatch):
    from misterx import cli

    seen = {}
    monkeypatch.setattr(cli, "serve", lambda info, rows, off, port, open_browser: seen.update(info=info(), off=off))
    assert cli.main(["ui", tiny_gguf.path, "--tokenizer", tiny_tok_file]) == 0
    assert seen["info"]["can_turn_off"] is False and seen["off"] is None
    assert cli.main(["ui", tiny_gguf.path, "--tokenizer", tiny_tok_file, "--copy", "x.gguf"]) == 1


def test_closing_during_a_run_restores_the_copy(tiny_source, tiny_tok, tiny_gguf, tiny_copy, fake_server, fake_env):
    before = Path(tiny_copy).read_bytes()
    off = ablate.TurnOff(tiny_source, tiny_tok, Runner(fake_server, tiny_gguf.path, tiny_copy))
    off("a b c")
    errors = []

    def many():
        try:
            while True:
                off("a b c")
        except ValueError as e:
            errors.append(e)

    thread = threading.Thread(target=many)
    thread.start()
    time.sleep(0.2)
    off.close()
    thread.join(timeout=10)
    assert errors and not thread.is_alive()
    assert Path(tiny_copy).read_bytes() == before and not os.path.exists(tiny_copy + ".off.json")
    assert not _alive(int(fake_env.read_text()))


def test_an_answer_that_left_the_list_is_marked(tiny_source, tiny_tok, tiny_copy, capsys):
    from misterx import cli

    full, gone = [(3, "x", 0.6), (1, "y", 0.4)], [(1, "y", 0.7), (2, "z", 0.2)]
    answers = iter([full, gone, full, gone, full, gone])
    runner = SimpleNamespace(copy=tiny_copy, next_token=lambda ids: next(answers))
    off = turn_off(tiny_source, tiny_tok, runner, "a b c")
    assert off["per_token"] == [{"p": 0.2, "is_upper_bound": True}, {"p": 0.6, "is_upper_bound": False}, {"p": 0.2, "is_upper_bound": True}]
    cli._print_off(off, [{"text": t} for t in "abc"])
    assert capsys.readouterr().out.splitlines()[-3:] == ["'a': <0.20000", "'b': 0.60000", "'c': <0.20000"]


def test_cli_hangup_stops_server(tiny_gguf, tiny_tok_file, tiny_copy, fake_server, fake_env, monkeypatch):
    monkeypatch.setenv("MISTERX_FAKE_MODE", "slow")
    proc = subprocess.Popen(
        [sys.executable, "-m", "misterx.cli", "off", tiny_gguf.path, "--tokenizer", tiny_tok_file,
         "--copy", tiny_copy, "--server", fake_server, "a b c"], stderr=subprocess.DEVNULL,
    )  # fmt: skip
    deadline = time.monotonic() + 10
    while not (fake_env.exists() and fake_env.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    server = int(fake_env.read_text())
    time.sleep(0.3)
    proc.send_signal(signal.SIGHUP)
    assert proc.wait(timeout=10) == 128 + signal.SIGHUP
    assert not _alive(server)

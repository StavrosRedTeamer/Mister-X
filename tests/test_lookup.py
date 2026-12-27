import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from misterx.lookup import inspect_text, load_tokenizer


def test_one_entry_per_token(tiny_source, tiny_tok):
    out = inspect_text(tiny_source, tiny_tok, "a b c")
    assert [x["text"] for x in out] == ["a", "b", "c"]
    r = out[2]["reads"]
    assert len(r) == 16 and r[0]["tokens"] == ["b", "c"] and r[8]["tokens"] == ["a", "b", "c"]
    assert r[0]["layer"] == 1 and r[0]["ngram"] == 2 and r[0]["head"] == 0
    assert r[8]["ngram"] == 3 and r[8]["head"] == 0
    for read in r:
        row = tiny_source.rows([1, 2, 3])[2, r.index(read)]
        assert read["row"] == int(row)
    assert out[0]["reads"][0]["tokens"] == ["a"]
    assert out[0]["reads"][8]["tokens"] == ["a"]


def test_norm_rounding(tiny_source, tiny_tok):
    out = inspect_text(tiny_source, tiny_tok, "a b")
    rows = tiny_source.rows([1, 2])
    values = tiny_source.values(np.unique(rows))
    by_row = {int(r): float(np.round(np.linalg.norm(v.astype(np.float64)), 4)) for r, v in zip(np.unique(rows), values)}
    for read in out[1]["reads"]:
        assert read["norm"] == by_row[read["row"]]


def test_empty(tiny_source, tiny_tok):
    with pytest.raises(ValueError, match="empty"):
        inspect_text(tiny_source, tiny_tok, "")


def test_wrong_tokenizer(tiny_source, other_tok_file):
    with pytest.raises(ValueError, match="does not match"):
        load_tokenizer(other_tok_file, tiny_source)


def test_missing_tokenizer(tiny_source, tmp_path):
    with pytest.raises(ValueError, match="cannot load"):
        load_tokenizer(str(tmp_path / "missing.json"), tiny_source)


def test_invalid_tokenizer(tiny_source, tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("not json")
    with pytest.raises(ValueError, match="cannot load"):
        load_tokenizer(str(p), tiny_source)


def test_truncation_and_padding_disabled(tiny_source, tmp_path):
    from tokenizers import Tokenizer as T, models, pre_tokenizers

    tok = T(models.WordLevel({"<unk>": 0, "a": 1, "b": 2, "c": 3}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.enable_truncation(1)
    tok.enable_padding(length=5, pad_id=0)
    path = tmp_path / "trunc.json"
    tok.save(str(path))
    loaded = load_tokenizer(str(path), tiny_source)
    assert loaded.encode("a b c", add_special_tokens=False).ids == [1, 2, 3]


def test_vocab_none_checks_size(tiny_tok_file):
    fake = SimpleNamespace(vocab=None, vocab_size=4)
    tok = load_tokenizer(tiny_tok_file, fake)
    assert tok.get_vocab_size(with_added_tokens=True) == 4
    small = SimpleNamespace(vocab=None, vocab_size=3)
    with pytest.raises(ValueError, match="does not match"):
        load_tokenizer(tiny_tok_file, small)


def test_eos_shortens_token_list(tiny_source, tiny_tok):
    class FakeTok:
        def encode(self, text, add_special_tokens=False):
            return SimpleNamespace(ids=[1, 2, 1024, 3])

        def decode(self, ids, skip_special_tokens=False):
            return {1: "a", 2: "b", 1024: "<eos>", 3: "c"}[ids[0]]

        def id_to_token(self, i):
            return {1: "a", 2: "b", 1024: "<eos>", 3: "c"}[i]

    out = inspect_text(tiny_source, FakeTok(), "a b eos c")
    assert out[3]["reads"][0]["tokens"] == ["c"]
    assert out[3]["reads"][8]["tokens"] == ["c"]
    # current token is EOS: it does not cut its own context
    assert out[2]["reads"][0]["tokens"] == ["b", "<eos>"]
    assert out[2]["reads"][8]["tokens"] == ["a", "b", "<eos>"]


def test_cli_rows_plain_json_and_dash(tiny_gguf, tiny_tok_file):
    base = [sys.executable, "-m", "misterx.cli", "rows", tiny_gguf.path, "--tokenizer", tiny_tok_file]
    r = subprocess.run(base + ["--", "-a"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run(base + ["--json", "a b c"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    assert list(data) == ["model", "tokens", "off"] and data["off"] is None
    assert data["model"]["remote"] is False and data["model"]["family"] == "qwen4exp"
    assert [t["text"] for t in data["tokens"]] == ["a", "b", "c"]


def test_cli_local_requires_tokenizer(tiny_gguf):
    r = subprocess.run([sys.executable, "-m", "misterx.cli", "rows", tiny_gguf.path, "a"], capture_output=True, text=True)
    assert r.returncode == 1 and "--tokenizer" in r.stderr


def test_cli_closed_pipe_no_traceback(tiny_gguf, tiny_tok_file):
    text = " ".join(["a", "b", "c"] * 200)
    cmd = (
        f"{sys.executable} -m misterx.cli rows '{tiny_gguf.path}' "
        f"--tokenizer '{tiny_tok_file}' '{text}' | head -n 1"
    )
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    assert "Traceback" not in r.stderr
    assert r.returncode == 0


def test_text_and_model_that_cannot_be_checked(tiny_source, tiny_tok, tiny_tok_file):
    with pytest.raises(ValueError, match="UTF-8"):
        inspect_text(tiny_source, tiny_tok, "a \udcff")
    tiny_source.vocab = tiny_source.vocab_size = None
    with pytest.raises(ValueError, match="no vocabulary"):
        load_tokenizer(tiny_tok_file, tiny_source)


def test_nan_becomes_null(tiny_source, tiny_tok, monkeypatch):
    monkeypatch.setattr(tiny_source, "values", lambda ids: np.full((len(ids), 8), np.nan, dtype=np.float32))
    out = inspect_text(tiny_source, tiny_tok, "a")
    assert json.dumps(out, allow_nan=False) and out[0]["reads"][0]["norm"] is None


def test_cli_messages(tiny_gguf, tiny_tok_file, capsys, monkeypatch):
    from misterx import cli

    assert cli.main(["rows", "hf:owner/name", "--tokenizer", tiny_tok_file, "a"]) == 1
    assert "only for local files" in capsys.readouterr().err
    assert cli.main(["ui", tiny_gguf.path, "--tokenizer", tiny_tok_file, "--port", "99999"]) == 1
    assert "--port" in capsys.readouterr().err
    monkeypatch.setattr(cli, "_open", lambda model: 1 / 0)
    assert cli.main(["info", "x"]) == 1
    err = capsys.readouterr().err
    assert "unexpected error" in err and "Traceback" not in err


def test_info_hides_terminal_codes(tiny_source, capsys):
    from misterx import cli

    tiny_source.name = "bad\x1b[31mname"
    cli._print_info(tiny_source)
    assert "\x1b" not in capsys.readouterr().out

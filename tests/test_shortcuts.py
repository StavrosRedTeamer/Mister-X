"""Shorter commands, and mistakes found before a copy of many GB is written."""
import io
import os
import sys

import pytest

import misterx.cli as cli


@pytest.fixture
def off(tiny_gguf, tiny_tok_file, tmp_path):
    def run(*extra, text="a b", copy="new.gguf", server=None):
        path = tmp_path / copy
        code = cli.main(["off", tiny_gguf.path, "--tokenizer", tiny_tok_file, "--copy", str(path), *(["--server", server] if server else []), text, *extra])
        return code, path

    return run


def test_long_sentence_makes_no_copy(off, fake_server, capsys):
    code, path = off(text="a " * 40, server=fake_server)
    assert code == 1 and "at most 32" in capsys.readouterr().err and not path.exists()


def test_missing_server_makes_no_copy(off, capsys, monkeypatch):
    code, path = off(server="/nowhere/llama-server")
    assert code == 1 and "cannot find the llama-server" in capsys.readouterr().err and not path.exists()
    monkeypatch.setenv("PATH", "")
    code, path = off()
    assert code == 1 and "pass it with --server" in capsys.readouterr().err and not path.exists()


def test_comma_makes_no_copy(off, fake_server, capsys):
    code, path = off(copy="a,b.gguf", server=fake_server)
    assert code == 1 and "comma" in capsys.readouterr().err and not path.exists()


def test_windows_makes_no_copy(off, fake_server, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "fcntl", None)
    code, path = off(server=fake_server)
    assert code == 1 and "Windows" in capsys.readouterr().err and not path.exists()


def test_server_from_the_path(tmp_path, fake_server, monkeypatch, capsys):
    os.symlink(fake_server, tmp_path / "llama-server")
    monkeypatch.setenv("PATH", str(tmp_path))
    args = cli._parser().parse_args(["off", "m.gguf", "--copy", "c.gguf", "text"])
    assert cli._server(args) == str(tmp_path / "llama-server")
    assert "using" in capsys.readouterr().err


def test_default_tokenizer_is_fixed_and_checked(tiny_gguf, tiny_tok_file, other_tok_file, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(cli, "remote_tokenizer", lambda *a: asked.append(a) or tiny_tok_file)
    assert cli.main(["rows", tiny_gguf.path, "a b"]) == 0
    assert asked == [cli.QWEN4]
    monkeypatch.setattr(cli, "remote_tokenizer", lambda *a: other_tok_file)
    assert cli.main(["rows", tiny_gguf.path, "a b"]) == 1
    assert "--tokenizer" in capsys.readouterr().err


def test_output_that_cannot_hold_every_language(detective, monkeypatch):
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    assert cli.main(["info", detective("東京.gguf")]) == 0
    print("東京")
    out.flush()
    assert b"\\u6771\\u4eac" in out.buffer.getvalue()


def test_busy_port_makes_no_copy(tiny_gguf, tiny_tok_file, tmp_path, fake_server, capsys):
    import socket

    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        copy = tmp_path / "new.gguf"
        args = ["ui", tiny_gguf.path, "--tokenizer", tiny_tok_file, "--copy", str(copy), "--server", fake_server, "--no-browser"]
        assert cli.main([*args, "--port", str(busy.getsockname()[1])]) == 1
    assert "port" in capsys.readouterr().err and not copy.exists()


def test_no_network_names_the_tokenizer_option(tiny_gguf, monkeypatch, capsys):
    from misterx.remote import RemoteError

    def offline(*a):
        raise RemoteError("cannot read https://huggingface.co")

    monkeypatch.setattr(cli, "remote_tokenizer", offline)
    assert cli.main(["rows", tiny_gguf.path, "a b"]) == 1
    assert "--tokenizer" in capsys.readouterr().err

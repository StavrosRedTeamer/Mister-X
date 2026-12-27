import json
import os
import re
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

import misterx.remote as remote
from misterx.addressing import XorLayout, compressed_map, deepseek_layouts, longcat_rows, xor_rows
from misterx.lookup import inspect_text, load_tokenizer
from misterx.table import Slot
from misterx.remote import RemoteError, _decode_e4m3, _decode_e8m0, open_remote, remote_tokenizer


QWEN_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]


def tokenizer_bytes(vocab):
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return tok


def bf16_bytes(arr):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return (a.view(np.uint32) >> 16).astype("<u2").tobytes()


def st_file(entries):
    header = {}
    chunks = []
    offset = 0
    for name, (dtype, shape, data) in entries.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        chunks.append(data)
        offset += len(data)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    return struct.pack("<Q", len(hb)) + hb + b"".join(chunks)


def data_start(pkg):
    return 8 + int.from_bytes(pkg[:8], "little")


def put_file(fake, repo, sha, file, data):
    fake.files[f"/{repo}/resolve/{sha}/{file}"] = data


def put_meta(fake, repo, sha, revs=()):
    body = json.dumps({"sha": sha}).encode()
    fake.files[f"/api/models/{repo}"] = body
    fake.files[f"/api/models/{repo}/revision/{sha}"] = body
    for rev in revs:
        fake.files[f"/api/models/{repo}/revision/{rev}"] = body


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        fake = self.server.fake
        path = unquote(urlsplit(self.path).path)
        rng = self.headers.get("Range")
        with fake.lock:
            fake.requests.append((path, rng))
            fake.active += 1
            fake.max_active = max(fake.max_active, fake.active)
        try:
            if fake.delay:
                time.sleep(fake.delay)
            if path in fake.force_429:
                self.send_response(429)
                self.send_header("Retry-After", "7")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if fake.fail_once.pop(path, None):
                if fake.drop:
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path in fake.force_status:
                self.send_response(fake.force_status[path])
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            data = fake.files.get(path)
            if data is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if rng and path not in fake.ignore_range:
                m = re.fullmatch(r"bytes=(\d+)-(\d+)", rng)
                if not m:
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                s, e = int(m.group(1)), min(int(m.group(2)), len(data) - 1)
                chunk = data[s : e + 1]
                if path in fake.bad_content_range:
                    cr = f"bytes {s}-{e + 1}/{len(data)}"
                else:
                    cr = f"bytes {s}-{e}/{len(data)}"
                trunc = fake.truncate.get(path)
                body = chunk if trunc is None else chunk[:trunc]
                self.send_response(206)
                self.send_header("Content-Range", cr)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                trunc = fake.truncate.get(path)
                body = data if trunc is None else data[:trunc]
                self.send_response(200)
                self.send_header("Content-Length", str(len(body) + 10 * (path in fake.announce_more)))
                self.end_headers()
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with fake.lock:
                fake.active -= 1


class FakeHF:
    def __init__(self):
        self.files = {}
        self.force_429 = set()
        self.force_status = {}
        self.fail_once = {}
        self.announce_more = set()
        self.drop = False
        self.ignore_range = set()
        self.bad_content_range = set()
        self.truncate = {}
        self.delay = 0.0
        self.requests = []
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0


@pytest.fixture
def fake_hf(tmp_path, monkeypatch):
    fake = FakeHF()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.fake = fake
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    fake.base_url = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(remote, "BASE_URL", fake.base_url)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    try:
        yield fake
    finally:
        server.shutdown()
        server.server_close()


def add_qwen_repo(fake, repo="tiny/qwen", sha="qsha"):
    tok = tokenizer_bytes({"<unk>": 0, "a": 1, "b": 2, "c": 3})
    prefix = "model.language_model.layers.1.ple.ple_embedding."
    rows_per_shard = 256
    row_dim = 8
    shard_arrays = []
    for shard in range(2):
        arr = np.array(
            [[((shard * 256 + r) * 8 + c) % 23 - 11 for c in range(row_dim)] for r in range(rows_per_shard)],
            dtype=np.float32,
        ) / 4.0
        shard_arrays.append(arr)
    offsets = []
    cur = 0
    for s in QWEN_PRIMES:
        offsets.append(cur)
        cur += s
    meta_entries = {
        prefix + "layer_multipliers": ("I64", [3], np.array([3, 5, 7], dtype="<i8").tobytes()),
        prefix + "ngram_heads_offsets": ("I64", [16], np.array(offsets, dtype="<i8").tobytes()),
        prefix + "ngram_heads_vocab_sizes": ("I64", [16], np.array(QWEN_PRIMES, dtype="<i8").tobytes()),
    }
    cfg = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "split_ngram_parts": 2,
            "eos_token_id": 4,
            "vocab_size": 4,
            "make_ngram_vocab_size_divisible_by": 512,
        },
    }
    wm = {prefix + "layer_multipliers": "meta.safetensors"}
    wm[prefix + "ngram_heads_offsets"] = "meta.safetensors"
    wm[prefix + "ngram_heads_vocab_sizes"] = "meta.safetensors"
    for i in range(2):
        name = prefix + f"ngram_embedding.shard_{i}.weight"
        file = f"shard{i}.safetensors"
        wm[name] = file
        put_file(
            fake,
            repo,
            sha,
            file,
            st_file({name: ("BF16", [rows_per_shard, row_dim], bf16_bytes(shard_arrays[i]))}),
        )
    put_meta(fake, repo, sha)
    put_file(fake, repo, sha, "config.json", json.dumps(cfg).encode())
    put_file(fake, repo, sha, "model.safetensors.index.json", json.dumps({"weight_map": wm}).encode())
    put_file(fake, repo, sha, "meta.safetensors", st_file(meta_entries))
    put_file(fake, repo, sha, "tokenizer-compat/tokenizer.json", tok.to_str().encode())
    return SimpleNamespace(
        repo=repo,
        sha=sha,
        cfg=cfg,
        tok=tok,
        tokenizer=tok,
        shards=shard_arrays,
        rows_per_shard=rows_per_shard,
        row_dim=row_dim,
        multipliers=[3, 5, 7],
        head_sizes=QWEN_PRIMES,
        head_offsets=offsets,
        data_starts={
            f"shard{i}.safetensors": data_start(fake.files[f"/{repo}/resolve/{sha}/shard{i}.safetensors"])
            for i in range(2)
        },
    )


def add_deepseek_repo(fake, repo="tiny/deepseek", sha="dsha"):
    tok = tokenizer_bytes({"<unk>": 0, "a": 1, "b": 2, "c": 3, "A": 4})
    m = compressed_map(tok)
    comp = max(m) + 1
    tc = {
        "model_type": "deepseek_v41_text",
        "vocab_size": 5,
        "engram_layer_ids": [1, 14],
        "engram_max_ngram_size": 4,
        "engram_vocab_size": 10,
        "engram_n_heads": 8,
        "engram_head_dim": 64,
        "engram_pad_token_id": 4,  # "A", which the reduction joins with "a" (1)
        "engram_compressed_vocab_size": comp,
    }
    layouts0 = deepseek_layouts(tc, pad=0)
    num_embs = [sum(layouts0[layer].head_sizes) for layer in (1, 14)]
    tc["engram_num_embeddings"] = num_embs
    row_dim = 64
    groups = row_dim // 32
    w1 = np.full((num_embs[0], row_dim), 0x38, dtype=np.uint8)
    w1[3, :32] = 0x38
    w1[3, 32:] = 0x40
    s1 = np.full((num_embs[0], groups), 127, dtype=np.uint8)
    s1[3] = [128, 126]
    w14 = np.full((num_embs[1], row_dim), 0x40, dtype=np.uint8)
    s14 = np.full((num_embs[1], groups), 128, dtype=np.uint8)
    wm = {
        "layers.1.engram.embed.weight": "model-00001.safetensors",
        "layers.1.engram.embed.scale": "model-00001.safetensors",
        "layers.14.engram.embed.weight": "model-00002.safetensors",
        "layers.14.engram.embed.scale": "model-00002.safetensors",
    }
    put_file(
        fake,
        repo,
        sha,
        "model-00001.safetensors",
        st_file(
            {
                "layers.1.engram.embed.weight": ("F8_E4M3", [num_embs[0], row_dim], w1.tobytes()),
                "layers.1.engram.embed.scale": ("F8_E8M0", [num_embs[0], groups], s1.tobytes()),
            }
        ),
    )
    put_file(
        fake,
        repo,
        sha,
        "model-00002.safetensors",
        st_file(
            {
                "layers.14.engram.embed.weight": ("F8_E4M3", [num_embs[1], row_dim], w14.tobytes()),
                "layers.14.engram.embed.scale": ("F8_E8M0", [num_embs[1], groups], s14.tobytes()),
            }
        ),
    )
    cfg = {"model_type": "deepseek_v41", "text_config": tc}
    put_meta(fake, repo, sha)
    put_file(fake, repo, sha, "config.json", json.dumps(cfg).encode())
    put_file(fake, repo, sha, "model.safetensors.index.json", json.dumps({"weight_map": wm}).encode())
    put_file(fake, repo, sha, "tokenizer.json", tok.to_str().encode())
    return SimpleNamespace(
        repo=repo,
        sha=sha,
        cfg=cfg,
        tc=tc,
        tok=tok,
        compressed=m,
        num_embs=num_embs,
        row_dim=row_dim,
    )


def add_longcat_repo(fake, repo="tiny/longcat", sha="lsha"):
    tok = tokenizer_bytes({"<unk>": 0, "a": 1, "b": 2, "c": 3})
    vocab = 16
    ratio = 2
    sizes = [ratio * vocab + 2 * i + 1 for i in range(12)]
    row_dim = 8
    arrays = []
    for i in range(12):
        arr = np.array(
            [[((i * 7 + r) * 8 + c) % 17 - 8 for c in range(row_dim)] for r in range(sizes[i])],
            dtype=np.float32,
        ) / 2.0
        arrays.append(arr)
    wm = {}
    entries0 = {}
    entries1 = {}
    for i in range(12):
        name = f"model.ngram_embeddings.embedders.{i}.weight"
        file = "model-00000.safetensors" if i < 6 else "model-00001.safetensors"
        wm[name] = file
        target = entries0 if i < 6 else entries1
        target[name] = ("BF16", [sizes[i], row_dim], bf16_bytes(arrays[i]))
    put_file(fake, repo, sha, "model-00000.safetensors", st_file(entries0))
    put_file(fake, repo, sha, "model-00001.safetensors", st_file(entries1))
    cfg = {
        "architectures": ["LongcatFlashNgramForCausalLM"],
        "vocab_size": vocab,
        "ngram_vocab_size_ratio": ratio,
        "eos_token_id": 2,
        "emb_neighbor_num": 4,
        "emb_split_num": 4,
    }
    offsets = []
    cur = 0
    for size in sizes:
        offsets.append(cur)
        cur += size
    put_meta(fake, repo, sha)
    put_file(fake, repo, sha, "config.json", json.dumps(cfg).encode())
    put_file(fake, repo, sha, "model.safetensors.index.json", json.dumps({"weight_map": wm}).encode())
    put_file(fake, repo, sha, "tokenizer.json", tok.to_str().encode())
    return SimpleNamespace(
        repo=repo,
        sha=sha,
        cfg=cfg,
        tok=tok,
        vocab=vocab,
        ratio=ratio,
        eos=2,
        sizes=sizes,
        offsets=offsets,
        arrays=arrays,
        row_dim=row_dim,
    )


def test_qwen_end_to_end(fake_hf):
    q = add_qwen_repo(fake_hf)
    src = open_remote(q.repo)
    assert src.family == "qwen4exp" and src.qtype == "BF16"
    assert src.n_rows == 512 and src.row_dim == 8 and len(src.slots) == 16
    assert src.can_turn_off is False and src.remote is True and src.revision == q.sha
    assert src.vocab is None and src.vocab_size == 4
    tok_file = remote_tokenizer(q.repo, src.revision)
    expected_cache = Path(os.environ["XDG_CACHE_HOME"]) / "misterx" / "tiny--qwen" / q.sha / "tokenizer.json"
    assert Path(tok_file) == expected_cache and expected_cache.exists()
    tok = load_tokenizer(tok_file, src)
    out = inspect_text(src, tok, "a b c")
    assert [x["text"] for x in out] == ["a", "b", "c"]
    layout = XorLayout(q.multipliers, q.head_sizes, 8, 4, 4)
    expected_rows = xor_rows([1, 2, 3], layout)
    for p, item in enumerate(out):
        assert [r["row"] for r in item["reads"]] == expected_rows[p].tolist()
    assert out[2]["reads"][0]["tokens"] == ["b", "c"]
    assert out[2]["reads"][8]["tokens"] == ["a", "b", "c"]


def test_qwen_rows_two_shards_shuffled_duplicates(fake_hf):
    q = add_qwen_repo(fake_hf)
    src = open_remote(q.repo)
    ids = [0, 300, 5, 300, 1]
    vals = src.values(ids)
    assert vals.shape == (5, 8) and vals.dtype == np.float32
    expected = np.stack(
        [
            q.shards[0][0],
            q.shards[1][300 - q.rows_per_shard],
            q.shards[0][5],
            q.shards[1][300 - q.rows_per_shard],
            q.shards[0][1],
        ]
    )
    assert np.array_equal(vals, expected)
    shard_paths = {f"/{q.repo}/resolve/{q.sha}/shard{i}.safetensors" for i in range(2)}
    data_reqs = [
        (p, r)
        for p, r in fake_hf.requests
        if p in shard_paths and r is not None and int(r.split("=")[1].split("-")[0]) >= q.data_starts[Path(p).name]
    ]
    assert len(data_reqs) == 2
    for p in shard_paths:
        header_ranges = [r for pp, r in fake_hf.requests if pp == p and r and r.startswith("bytes=0-")]
        assert len(header_ranges) == 1


def test_deepseek_scales_per_group(fake_hf):
    d = add_deepseek_repo(fake_hf)
    src = open_remote(d.repo)
    assert src.family == "deepseek_v41" and src.qtype == "F8_E4M3"
    assert src.row_dim == 64 and src.n_rows == sum(d.num_embs) and len(src.slots) == 48
    assert src.can_turn_off is False
    assert src.slots == [Slot(i, n, h) for i in (1, 14) for n in (2, 3, 4) for h in range(8)]
    m = d.compressed
    lay = deepseek_layouts(d.tc, pad=1)
    exp1 = xor_rows([m[1], m[2]], lay[1])
    exp2 = xor_rows([m[1], m[2]], lay[14]) + d.num_embs[0]
    assert np.array_equal(src.rows([1, 2]), np.concatenate([exp1, exp2], axis=1))
    # "A" (4) and "a" (1) share one reduced id: raw ids would point to other, plausible looking rows
    assert m[4] == m[1] != 4 and np.array_equal(src.rows([4, 2]), src.rows([1, 2]))
    gid1 = 3
    gid14 = d.num_embs[0] + 2
    vals = src.values([gid14, gid1])
    assert np.allclose(vals[0], 4.0)
    expected = np.array([2.0] * 32 + [1.0] * 32, dtype=np.float32)
    assert np.allclose(vals[1], expected)
    tok = load_tokenizer(remote_tokenizer(d.repo, src.revision), src)
    out = inspect_text(src, tok, "a b")
    assert len(out) == 2 and len(out[0]["reads"]) == 48


def test_longcat_end_to_end(fake_hf):
    lc = add_longcat_repo(fake_hf)
    src = open_remote(lc.repo)
    assert src.family == "longcat_ngram" and src.qtype == "BF16"
    assert src.row_dim == 8 and src.n_rows == sum(lc.sizes) and len(src.slots) == 12
    assert src.slots == [Slot(None, n, h) for n in (2, 3, 4) for h in range(4)]
    assert src.can_turn_off is False
    local = longcat_rows([1, 2, 3], lc.vocab, lc.ratio, lc.eos)
    expected = local + np.array(lc.offsets, dtype=np.int64)[None, :]
    assert np.array_equal(src.rows([1, 2, 3]), expected)
    gid0 = 2
    gid11 = lc.offsets[11] + 5
    vals = src.values([gid11, gid0])
    assert np.array_equal(vals[0], lc.arrays[11][5])
    assert np.array_equal(vals[1], lc.arrays[0][2])
    tok = load_tokenizer(remote_tokenizer(lc.repo, src.revision), src)
    out = inspect_text(src, tok, "a b c")
    assert [x["text"] for x in out] == ["a", "b", "c"]
    assert out[2]["reads"][0]["tokens"] == ["c"]
    assert out[1]["reads"][0]["tokens"] == ["a", "b"]


def test_e4m3_all_256_bytes():
    data = np.arange(256, dtype=np.uint8)
    got = _decode_e4m3(data)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15 and mant == 7:
            expected = np.nan
        elif exp == 0:
            expected = sign * (mant / 8.0) * (2.0 ** (1 - 7))
        else:
            expected = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        if np.isnan(expected):
            assert np.isnan(got[b])
        else:
            assert got[b] == pytest.approx(expected)


def test_e8m0_scale():
    out = _decode_e8m0(np.array([0, 126, 127, 128, 255], dtype=np.uint8))
    assert out[1] == pytest.approx(0.5) and out[2] == 1.0 and out[3] == 2.0
    assert np.isnan(out[4])


def test_429_with_retry_after(fake_hf):
    q = add_qwen_repo(fake_hf)
    fake_hf.force_429.add(f"/api/models/{q.repo}")
    with pytest.raises(RemoteError, match="429") as exc:
        open_remote(q.repo)
    assert "7" in str(exc.value)


def test_gated_and_not_found(fake_hf):
    q = add_qwen_repo(fake_hf)
    fake_hf.force_status[f"/api/models/{q.repo}"] = 403
    with pytest.raises(RemoteError, match="gated or private"):
        open_remote(q.repo)
    fake_hf.force_status[f"/api/models/{q.repo}"] = 404
    with pytest.raises(RemoteError, match="not found"):
        open_remote(q.repo)


def test_200_instead_of_206(fake_hf):
    q = add_qwen_repo(fake_hf)
    fake_hf.ignore_range.add(f"/{q.repo}/resolve/{q.sha}/meta.safetensors")
    with pytest.raises(RemoteError, match="200 instead of 206"):
        open_remote(q.repo)


def test_truncated_body(fake_hf):
    q = add_qwen_repo(fake_hf)
    src = open_remote(q.repo)
    src.values([0])
    fake_hf.truncate[f"/{q.repo}/resolve/{q.sha}/shard0.safetensors"] = 4
    with pytest.raises(RemoteError, match="shorter"):
        src.values([1])


def test_wrong_content_range(fake_hf):
    q = add_qwen_repo(fake_hf)
    fake_hf.bad_content_range.add(f"/{q.repo}/resolve/{q.sha}/meta.safetensors")
    with pytest.raises(RemoteError, match="Content-Range"):
        open_remote(q.repo)


def test_invalid_json(fake_hf):
    repo, sha = "tiny/badjson", "badsha"
    put_meta(fake_hf, repo, sha)
    put_file(fake_hf, repo, sha, "config.json", b"{not json")
    with pytest.raises(RemoteError, match="invalid JSON"):
        open_remote(repo)


def test_unknown_family(fake_hf):
    repo, sha = "tiny/llama", "lsha2"
    put_meta(fake_hf, repo, sha)
    cfg = {"model_type": "llama"}
    put_file(fake_hf, repo, sha, "config.json", json.dumps(cfg).encode())
    with pytest.raises(RemoteError, match="llama"):
        open_remote(repo)


def test_cli_info_remote_revision_and_json(fake_hf, capsys):
    q = add_qwen_repo(fake_hf)
    from misterx import cli

    rc = cli.main(["info", f"hf:{q.repo}"])
    out = capsys.readouterr().out
    assert rc == 0 and "Revision" in out and q.sha in out
    rc = cli.main(["info", f"hf:{q.repo}", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and data["remote"] is True and "Revision" not in data


def test_cli_rows_remote_json(fake_hf, capsys):
    q = add_qwen_repo(fake_hf)
    from misterx import cli

    rc = cli.main(["rows", f"hf:{q.repo}", "--json", "a b"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and data["model"]["remote"] is True and len(data["tokens"]) == 2


@pytest.mark.parametrize("bad", ["bad", "a b/c", "../x/y", "owner/na..me", "owner/."])
def test_invalid_repo_name(bad):
    with pytest.raises(RemoteError, match="invalid repository"):
        open_remote(bad)


@pytest.mark.parametrize("drop", [False, True])
def test_one_retry_after_a_server_failure(fake_hf, drop):
    q = add_qwen_repo(fake_hf)
    fake_hf.drop = drop
    fake_hf.fail_once[f"/{q.repo}/resolve/{q.sha}/config.json"] = True
    assert open_remote(q.repo).n_rows == 512


def test_no_network(monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))  # bound but not listening: connections are refused
        monkeypatch.setattr(remote, "BASE_URL", f"http://127.0.0.1:{s.getsockname()[1]}")
        with pytest.raises(RemoteError, match="network"):
            open_remote("tiny/qwen")


def test_at_most_eight_requests_at_once(fake_hf, monkeypatch):
    q = add_qwen_repo(fake_hf)
    src = open_remote(q.repo)
    monkeypatch.setattr(remote, "MERGE_GAP", 0)
    fake_hf.delay = 0.02
    get, lock, active, most = remote._get, threading.Lock(), 0, 0

    def counted(*args, **kwargs):  # counted here: the server is still busy for a moment after it has answered
        nonlocal active, most
        with lock:
            active += 1
            most = max(most, active)
        try:
            return get(*args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(remote, "_get", counted)
    ids = list(range(0, 80, 2))
    assert np.array_equal(src.values(ids), q.shards[0][ids])
    assert 1 < most <= 8


def test_header_longer_than_the_first_request(fake_hf, monkeypatch):
    monkeypatch.setattr(remote, "HEADER_GUESS", 20)
    q = add_qwen_repo(fake_hf)
    assert np.array_equal(open_remote(q.repo).values([300]), q.shards[1][[300 - q.rows_per_shard]])


def test_qwen_end_of_text_and_short_contexts(fake_hf):
    from test_addressing import by_hand

    tokens = [1, 2, 4, 3, 1, 2]  # 4 is the end-of-text token of this repository
    q = add_qwen_repo(fake_hf)
    assert open_remote(q.repo).rows(tokens).tolist() == by_hand(tokens, q.multipliers, q.head_sizes, 8, 4)


def test_tokenizer_cut_short_is_not_kept(fake_hf):
    q = add_qwen_repo(fake_hf)
    path = f"/{q.repo}/resolve/{q.sha}/tokenizer-compat/tokenizer.json"
    whole = fake_hf.files[path]
    fake_hf.files[path] = whole[: len(whole) // 2]
    with pytest.raises(RemoteError, match="cannot be read"):
        remote_tokenizer(q.repo, q.sha)
    fake_hf.files[path] = whole
    assert Path(remote_tokenizer(q.repo, q.sha)).read_bytes() == whole


def test_download_shorter_than_announced(fake_hf):
    q = add_qwen_repo(fake_hf)
    fake_hf.announce_more.add(f"/{q.repo}/resolve/{q.sha}/tokenizer-compat/tokenizer.json")
    with pytest.raises(RemoteError, match="shorter"):
        remote_tokenizer(q.repo, q.sha)


def test_text_length_is_limited(fake_hf):
    q = add_qwen_repo(fake_hf)
    src = open_remote(q.repo)
    with pytest.raises(ValueError, match="at most 100"):
        inspect_text(src, load_tokenizer(remote_tokenizer(q.repo, q.sha), src), "a " * 101)


BAD_CONFIG = [
    *[("qwen", k, v) for k in ("ngram_size", "heads_per_ngram", "vocab_size", "eos_token_id") for v in ("3", None, -1, [3])],
    *[("qwen", "ngram_size", 4), ("qwen", "heads_per_ngram", 4), ("qwen", "split_ngram_parts", 10**12), ("qwen", "split_ngram_parts", 3)],
    *[("qwen", "ple_layer_ids", v) for v in ([], [2, 3], [5], "2", None)],
    *[("deepseek", k, v) for k in ("vocab_size", "engram_n_heads", "engram_pad_token_id") for v in ("8", None, -1, 10**12)],
    *[("deepseek", "engram_compressed_vocab_size", 5), ("deepseek", "engram_num_embeddings", [1, 2]), ("deepseek", "engram_layer_ids", [])],
    *[("longcat", k, v) for k in ("emb_neighbor_num", "emb_split_num") for v in (3, None)],
    *[("longcat", k, v) for k in ("vocab_size", "ngram_vocab_size_ratio", "eos_token_id") for v in ("2", None, -1)],
]


@pytest.mark.parametrize("family, key, value", BAD_CONFIG)
def test_unexpected_configuration_is_refused(fake_hf, family, key, value):
    repo = {"qwen": add_qwen_repo, "deepseek": add_deepseek_repo, "longcat": add_longcat_repo}[family](fake_hf)
    repo.cfg.get("text_config", repo.cfg)[key] = value
    put_file(fake_hf, repo.repo, repo.sha, "config.json", json.dumps(repo.cfg).encode())
    with pytest.raises(RemoteError):
        open_remote(repo.repo)


@pytest.mark.parametrize("old, new", [(b'"BF16"', b'"F8_X"'), (b"[256,8]", b"[128,8]"), (b"[256,8]", b"[8,256]")])
def test_unexpected_tensor_is_refused(fake_hf, old, new):
    q = add_qwen_repo(fake_hf)
    path = f"/{q.repo}/resolve/{q.sha}/shard1.safetensors"
    assert old in fake_hf.files[path]
    fake_hf.files[path] = fake_hf.files[path].replace(old, new)
    with pytest.raises(RemoteError):
        open_remote(q.repo).values([300])


@pytest.mark.parametrize("name, values", [("ngram_heads_offsets", [1] * 16), ("ngram_heads_vocab_sizes", [10**6] * 16), ("layer_multipliers", [-3, 5, 7])])
def test_unexpected_layout_is_refused(fake_hf, name, values):
    q = add_qwen_repo(fake_hf)
    path = f"/{q.repo}/resolve/{q.sha}/meta.safetensors"
    raw = bytearray(fake_hf.files[path])
    start = data_start(raw)
    header = json.loads(raw[8:start])
    at = start + next(v for k, v in header.items() if k.endswith(name))["data_offsets"][0]
    new = np.array(values, dtype="<i8").tobytes()
    raw[at : at + len(new)] = new
    fake_hf.files[path] = bytes(raw)
    with pytest.raises(RemoteError):
        open_remote(q.repo)


def test_deeply_nested_json(fake_hf):
    put_meta(fake_hf, "tiny/deep", "deepsha")
    put_file(fake_hf, "tiny/deep", "deepsha", "config.json", b"[" * 200000)
    with pytest.raises(RemoteError, match="invalid JSON"):
        open_remote("tiny/deep")

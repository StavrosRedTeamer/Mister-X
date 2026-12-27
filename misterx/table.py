from __future__ import annotations

import os
import struct
from dataclasses import dataclass

import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFValueType
from gguf.quants import dequantize

from .addressing import XorLayout, xor_rows

TABLE_TENSOR = "per_layer_token_embd.weight"
SUPPORTED_ARCH = "qwen4exp"
MAX_STRING = 16 * 1024 * 1024  # longer texts and lists only appear in damaged files
TURN_OFF_TYPES = ("F32", "F16", "BF16", "Q8_0", "IQ4_NL")

_TRUNC = "truncated GGUF file: the file ends too early; it is incomplete or damaged"
_TRUNC_TENSOR = "truncated GGUF tensor data: the file ends before the table ends; the file is incomplete"

_SCALAR_ARRAY = {
    GGUFValueType.UINT8: np.dtype("<u1"),
    GGUFValueType.INT8: np.dtype("<i1"),
    GGUFValueType.UINT16: np.dtype("<u2"),
    GGUFValueType.INT16: np.dtype("<i2"),
    GGUFValueType.UINT32: np.dtype("<u4"),
    GGUFValueType.INT32: np.dtype("<i4"),
    GGUFValueType.FLOAT32: np.dtype("<f4"),
    GGUFValueType.BOOL: np.dtype("?"),
    GGUFValueType.UINT64: np.dtype("<u8"),
    GGUFValueType.INT64: np.dtype("<i8"),
    GGUFValueType.FLOAT64: np.dtype("<f8"),
}


class TableError(ValueError):
    pass


@dataclass(frozen=True)
class Slot:
    layer: int | None
    ngram: int
    head: int


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    qtype: int
    abs_offset: int


@dataclass(frozen=True)
class Header:
    metadata: dict
    tensors: list[TensorInfo]
    size: int


class _Reader:
    def __init__(self, f, size: int):
        self.f = f
        self.size = size
        self.pos = 0

    def remaining(self) -> int:
        return self.size - self.pos

    def read(self, n: int) -> bytes:
        if n < 0 or n > self.size - self.pos:
            raise TableError(_TRUNC)
        data = self.f.read(n)
        if len(data) != n:
            raise TableError(_TRUNC)
        self.pos += n
        return data

    def skip(self, n: int) -> None:
        if n < 0 or n > self.size - self.pos:
            raise TableError(_TRUNC)
        self.f.seek(n, os.SEEK_CUR)
        self.pos += n

    def unpack(self, fmt: str):
        st = struct.Struct(fmt)
        return st.unpack(self.read(st.size))[0]


def _read_string(r: _Reader) -> str:
    length = r.unpack("<Q")
    if length > r.remaining():
        raise TableError(_TRUNC)
    if length > MAX_STRING:
        raise TableError(f"damaged GGUF header: a text of {length} bytes")
    return r.read(length).decode("utf-8", errors="replace")


def _value_type(raw: int, what: str) -> GGUFValueType:
    try:
        return GGUFValueType(raw)
    except ValueError:
        raise TableError(f"corrupt GGUF {what}: unknown value type {raw}; the file is damaged") from None


def _read_array(r: _Reader, keep: bool):
    subtype = _value_type(r.unpack("<I"), "metadata")
    count = r.unpack("<Q")
    if subtype == GGUFValueType.STRING:
        if count > r.remaining() // 8:
            raise TableError(_TRUNC)
        if keep:
            return [_read_string(r) for _ in range(count)]
        for _ in range(count):
            length = r.unpack("<Q")
            if length > r.remaining():
                raise TableError(_TRUNC)
            r.skip(length)
        return None
    if subtype == GGUFValueType.ARRAY:
        raise TableError("unsupported GGUF metadata: nested arrays are not supported; use a standard GGUF file")
    dtype = _SCALAR_ARRAY.get(subtype)
    if dtype is None:
        raise TableError(f"corrupt GGUF metadata: unknown array element type {subtype}; the file is damaged")
    nbytes = count * dtype.itemsize
    if nbytes > r.remaining():
        raise TableError(_TRUNC)
    if not keep:
        r.skip(nbytes)
        return None
    if nbytes > MAX_STRING:
        raise TableError(f"damaged GGUF header: a list of {count} numbers")
    raw = r.read(nbytes)
    return np.frombuffer(raw, dtype=dtype).tolist()


def _read_value(r: _Reader, keep: bool):
    vtype = _value_type(r.unpack("<I"), "metadata")
    if vtype == GGUFValueType.STRING:
        return _read_string(r)
    if vtype == GGUFValueType.ARRAY:
        return _read_array(r, keep)
    dtype = _SCALAR_ARRAY.get(vtype)
    if dtype is None:
        raise TableError(f"corrupt GGUF metadata: unsupported value type {vtype.name}; the file is damaged")
    return np.frombuffer(r.read(dtype.itemsize), dtype)[0].item()


def _keep_key(key: str) -> bool:
    return (
        key.startswith("general.")
        or key.startswith(f"{SUPPORTED_ARCH}.")
        or ".ple." in key
        or key in ("tokenizer.ggml.tokens", "split.count")
    )


def _read_header(path) -> Header:
    try:
        f = open(path, "rb")
    except OSError as exc:
        raise TableError(f"cannot open {path}: {exc.strerror or exc}") from None
    with f:
        return _parse_header(f)


def _parse_header(f) -> Header:
    size = os.fstat(f.fileno()).st_size
    r = _Reader(f, size)
    if r.read(4) != b"GGUF":
        raise TableError("not a GGUF file: the file does not start with the GGUF magic; check that this is a GGUF model")
    version = r.unpack("<I")
    if version != 3:
        raise TableError(f"unsupported version {version}: Mister-X reads GGUF version 3 only")
    tensor_count = r.unpack("<Q")
    kv_count = r.unpack("<Q")
    if kv_count > r.remaining() // 13 or tensor_count > r.remaining() // 24:
        raise TableError(_TRUNC)
    metadata: dict = {}
    for _ in range(kv_count):
        key = _read_string(r)
        keep = _keep_key(key)
        value = _read_value(r, keep)
        if keep:
            metadata[key] = value
    raw_tensors = []
    for _ in range(tensor_count):
        name = _read_string(r)
        n_dims = r.unpack("<I")
        if n_dims > 8:
            raise TableError(f"corrupt GGUF header: tensor '{name}' has {n_dims} dimensions; the file is damaged")
        dims = tuple(r.unpack("<Q") for _ in range(n_dims))
        while len(dims) > 2 and dims[-1] == 1:  # llama-gguf-split --merge pads every shape to 4 dimensions
            dims = dims[:-1]
        raw_type = r.unpack("<I")
        offset = r.unpack("<Q")
        raw_tensors.append((name, dims, raw_type, offset))
    alignment = metadata.get("general.alignment", 32)
    if not isinstance(alignment, int) or alignment <= 0:
        raise TableError("invalid general.alignment in this GGUF file: it must be a positive integer")
    data_offset = (r.pos + alignment - 1) // alignment * alignment
    if data_offset > size:
        raise TableError(_TRUNC_TENSOR)
    tensors = []
    for name, dims, raw_type, offset in raw_tensors:
        abs_offset = data_offset + offset
        if abs_offset > size:
            raise TableError(_TRUNC_TENSOR)
        tensors.append(TensorInfo(name, dims, raw_type, abs_offset))
    return Header(metadata, tensors, size)


class Source:
    def __init__(
        self,
        *,
        name: str,
        family: str,
        n_rows: int,
        row_dim: int,
        qtype: str,
        slots: list[Slot],
        vocab: list[str] | None,
        can_turn_off: bool,
        layout: XorLayout | None = None,
        memmap: np.ndarray | None = None,
        qtype_enum: GGMLQuantizationType | None = None,
        bytes_per_row: int = 0,
        size_bytes: int = 0,
        eos: int | None = None,
        vocab_size: int | None = None,
        remote: bool = False,
        revision: str | None = None,
    ):
        self.name = name
        self.family = family
        self.n_rows = n_rows
        self.row_dim = row_dim
        self.qtype = qtype
        self.slots = slots
        self.vocab = vocab
        self.can_turn_off = can_turn_off
        self.size_bytes = size_bytes
        self.eos = eos
        self.vocab_size = vocab_size if vocab_size is not None else (len(vocab) if vocab is not None else None)
        self.remote = remote
        self.revision = revision
        self._layout = layout
        self._memmap = memmap
        self._qtype_enum = qtype_enum
        self._bytes_per_row = bytes_per_row

    def rows(self, tokens: list[int]) -> np.ndarray:
        if self._layout is None:
            raise NotImplementedError("this source has no n-gram addressing")
        return xor_rows(tokens, self._layout)

    def _validate_ids(self, ids) -> np.ndarray:
        arr = np.asarray(ids, dtype=np.int64)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        if arr.ndim != 1:
            raise ValueError("row ids must be a one-dimensional sequence")
        if arr.size and (arr.min() < 0 or arr.max() >= self.n_rows):
            raise ValueError(f"row id out of range: valid ids are 0 to {self.n_rows - 1}")
        return arr

    def raw(self, ids) -> np.ndarray:
        arr = self._validate_ids(ids)
        if self._memmap is None:
            raise NotImplementedError("this source has no local table")
        table = self._memmap.reshape(self.n_rows, self._bytes_per_row)
        return np.array(table[arr], dtype=np.uint8, copy=True)

    def values(self, ids) -> np.ndarray:
        arr = self._validate_ids(ids)
        if arr.size == 0:
            return np.empty((0, self.row_dim), dtype=np.float32)
        data = self.raw(arr)
        out = dequantize(data, self._qtype_enum)
        return np.asarray(out, dtype=np.float32)


def _require(meta: dict, key: str):
    full = f"{SUPPORTED_ARCH}.ple.{key}"
    if full not in meta:
        raise TableError(f"missing GGUF key '{full}': this is not a complete {SUPPORTED_ARCH} n-gram table; use the original model file")
    return meta[full]


def open_table(path) -> Source:
    try:
        return _open_table(path)
    except TableError:
        raise
    except (TypeError, ValueError, OverflowError, MemoryError, RecursionError) as e:
        raise TableError(f"damaged GGUF header: {e}") from None


def _open_table(path) -> Source:
    header = _read_header(path)
    meta = header.metadata
    arch = meta.get("general.architecture")
    table = next((t for t in header.tensors if t.name == TABLE_TENSOR), None)
    has_ple = any(".ple." in key for key in meta)
    if (table is None or arch is None) and meta.get("split.count", 0) > 1:
        raise TableError(
            "this model is split into several files, and Mister-X needs a single one with everything: "
            "join them with `llama-gguf-split --merge first-file.gguf joined.gguf`"
        )
    if table is None:
        if has_ple:
            raise TableError(
                "the n-gram table is in another file: this file has .ple. keys but no "
                "per_layer_token_embd.weight tensor; open the GGUF file that contains the table"
            )
        raise TableError(
            "no n-gram table in this model: it has no .ple. keys and no per_layer_token_embd.weight "
            "tensor; choose a model with an n-gram table"
        )
    if arch != SUPPORTED_ARCH:
        raise TableError(f"architecture '{arch}' is not supported: only {SUPPORTED_ARCH} n-gram tables are supported")
    if len(table.shape) != 2:
        raise TableError(f"unexpected shape for {TABLE_TENSOR}: expected 2 dimensions, found {len(table.shape)}; the file is not a valid table")
    row_dim, n_rows = int(table.shape[0]), int(table.shape[1])
    if row_dim <= 0 or n_rows <= 0:
        raise TableError(f"invalid shape for {TABLE_TENSOR}: rows and row width must be positive")
    try:
        qtype_enum = GGMLQuantizationType(table.qtype)
    except ValueError:
        raise TableError(
            f"unsupported tensor type {table.qtype}: use a GGUF table with F32, F16, BF16, Q8_0 or IQ4_NL"
        ) from None
    block_size, type_size = GGML_QUANT_SIZES[qtype_enum]
    if row_dim % block_size != 0:
        raise TableError(
            f"unsupported tensor type '{qtype_enum.name}' for row width {row_dim}: "
            f"the row width must be a multiple of {block_size}"
        )
    bytes_per_row = type_size * (row_dim // block_size)
    size_bytes = bytes_per_row * n_rows
    if table.abs_offset + size_bytes > header.size:
        raise TableError(_TRUNC_TENSOR)
    try:
        dequantize(np.zeros((1, bytes_per_row), dtype=np.uint8), qtype_enum)
    except NotImplementedError:
        raise TableError(
            f"unsupported tensor type '{qtype_enum.name}': this table type cannot be decoded; "
            "use F32, F16, BF16, Q8_0 or IQ4_NL"
        ) from None

    layers = _require(meta, "layers")
    if not isinstance(layers, list) or len(layers) != 1:
        raise TableError(f"only one {SUPPORTED_ARCH} ple layer is supported: this file lists {layers!r}")
    layer = int(layers[0])
    ngram_size = int(_require(meta, "ngram_size"))
    heads_per_ngram = int(_require(meta, "heads_per_ngram"))
    eos = int(_require(meta, "eos_token_id"))
    multipliers = [int(v) for v in _require(meta, "layer_multipliers")]
    head_sizes = [int(v) for v in _require(meta, "head_vocab_sizes")]
    offsets = [int(v) for v in _require(meta, "head_offsets")]

    if heads_per_ngram <= 0 or not head_sizes or len(head_sizes) != len(offsets):
        raise TableError("invalid qwen4exp ple layout: head_vocab_sizes, head_offsets and heads_per_ngram do not agree")
    if len(head_sizes) % heads_per_ngram != 0:
        raise TableError("invalid qwen4exp ple layout: head_vocab_sizes length is not a multiple of heads_per_ngram")
    ngram_groups = len(head_sizes) // heads_per_ngram
    if len(multipliers) - 1 != ngram_groups:
        raise TableError("invalid qwen4exp ple layout: layer_multipliers must have one more entry than the n-gram count")
    if ngram_size != ngram_groups + 1:
        raise TableError(f"invalid qwen4exp ple ngram_size {ngram_size}: it does not match the head layout")
    if min(multipliers) < 0 or max(multipliers) >= 2**64 or not 0 <= eos < 2**32:
        raise TableError("invalid qwen4exp ple layout: multipliers or end-of-text token out of range")
    if any(s <= 0 for s in head_sizes):
        raise TableError("invalid qwen4exp ple layout: every head size must be a positive prime")
    if offsets[0] != 0:
        raise TableError("invalid qwen4exp ple head offsets: they are not cumulative; head_offsets[0] must be 0")
    for i in range(1, len(offsets)):
        if offsets[i] != offsets[i - 1] + head_sizes[i - 1]:
            raise TableError(
                "invalid qwen4exp ple head offsets: they are not cumulative; "
                "each offset must equal the previous offset plus the previous head size"
            )
    if offsets[-1] + head_sizes[-1] > n_rows:
        raise TableError(
            f"invalid qwen4exp ple head offsets: the last head ends beyond the table rows ({n_rows}); "
            "the file is damaged or not a Qwen 4 n-gram table"
        )

    slots = [
        Slot(layer, 2 + i // heads_per_ngram, i % heads_per_ngram)
        for i in range(len(head_sizes))
    ]
    layout = XorLayout(multipliers, head_sizes, heads_per_ngram, eos, eos)
    vocab = meta.get("tokenizer.ggml.tokens")
    if not isinstance(vocab, list):
        vocab = None
    name = meta.get("general.name")
    if not isinstance(name, str) or not name:
        name = os.path.basename(os.fspath(path))
    path_str = os.fspath(path)
    mm = np.memmap(path_str, dtype=np.uint8, mode="r", offset=table.abs_offset, shape=(size_bytes,))
    return Source(
        name=name,
        family=arch,
        n_rows=n_rows,
        row_dim=row_dim,
        qtype=qtype_enum.name,
        slots=slots,
        vocab=vocab,
        can_turn_off=qtype_enum.name in TURN_OFF_TYPES,
        layout=layout,
        memmap=mm,
        qtype_enum=qtype_enum,
        bytes_per_row=bytes_per_row,
        size_bytes=size_bytes,
        eos=eos,
    )
